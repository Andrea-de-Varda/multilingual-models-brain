"""Run independent VAL-3A and VAL-3B agreement evaluations."""

import argparse
import csv
import logging
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from zipfile import BadZipFile

import numpy
import openpyxl
import scipy
from openpyxl.utils.exceptions import InvalidFileException

from study_i_common.io import digest, write_csv, write_json
from study_i_common.runs import Run, add_options, upstream, verify_original
from study_i_valence.snapshot import SNAPSHOT_FILES
from study_i_pos.alignment import LANGUAGES
from study_i_valence.analysis import METHODS
from study_i_valence.lexicon import SEVERE_RANGE

from . import evaluate, fixed_snapshot, metrics, references

OUTPUT = fixed_snapshot.VALENCE / "validation"
LOCAL = fixed_snapshot.VALENCE / ".local" / "validation"
LOGGER = logging.getLogger(__name__)
ERRORS = (OSError, ValueError, KeyError, BadZipFile, InvalidFileException, csv.Error)
BOUNDED = {
    "af": ("Afrikaans emotion-concept similarity study found; no reusable continuous lexical rating file verified.",
           "https://repository.nwu.ac.za/items/7d3ae10c-ac76-4dce-9abc-d6b78804ac0c"),
    "lt": ("Lithuanian colour-concept semantic differential found; no broad lexical reference verified.",
           "https://journals.vu.lt/psichologija/en/article/download/34682/33640"),
    "mr": ("Translated and predicted lexicons found; no independent lexical ratings verified.",
           "https://saifmohammad.com/WebPages/nrc-vad.html"),
    "no": ("NorSentLex is automatic polarity, NoReC is ratings of texts and NorVal concerns verb frames; "
           "no eligible Norwegian/Bokmål continuous word-rating file verified.",
           "https://www.mn.uio.no/ifi/english/research/groups/ltg/norwegian/index.html"),
    "ro": ("Romanian-English bilingual study used rated stimuli; no usable independently rated general-purpose "
           "item-level file verified. RoEmoLex covers emotion categories and polarity.",
           "https://doi.org/10.1177/1367006920987306"),
    "ta": ("Translated and predicted lexicons found; no independent lexical ratings verified.",
           "https://saifmohammad.com/WebPages/nrc-vad.html"),
    "vi": ("Personality-descriptor and word-familiarity resources found; no eligible general lexical file verified.",
           "https://saifmohammad.com/WebPages/nrc-vad.html"),
}
PRIMARY = {"stadthagen2017", "fan2014", "moors2013", "speed2024"}


def inventory_record(spec: references.Spec, reference: references.Reference | None, error: str | None) -> dict:
    """Keep resource provenance and actual parsing outcomes together."""
    header = {"dataset": spec.id, "language": spec.language, "citation": spec.citation,
              "publication": spec.publication, "download_url": spec.url, "repository": spec.repository,
              "format": Path(spec.filename).suffix.lstrip("."), "expected_sha256": spec.sha256,
              "documented_items": spec.documented_items, "row_count": None, "rated_keys": None,
              "ambiguous_native_keys": None, "duplicate_native_keys": None, "missing_scores": None,
              "scale_min": spec.scale[0], "scale_max": spec.scale[1], "higher_positive": spec.higher_positive,
              "instrument": spec.instrument, "participant_language": spec.raters,
              "terms": spec.terms, "notes": spec.notes, "resource_status": "resource_unavailable", "detail": error}
    if reference is not None:
        header.update(
            row_count=reference.row_count, rated_keys=len(reference.groups),
            ambiguous_native_keys=sum(reference.resolve(key)[0] == "ambiguous" for key in reference.groups),
            duplicate_native_keys=sum(len(group) > 1 for group in reference.groups.values()),
            missing_scores=reference.missing, resource_status="acquired_and_parsed",
        )
    return header


def sensitivity_row(label: dict, candidates: list[metrics.Pair], baseline: list[metrics.Pair],
                    threshold: Decimal | None, coverage: dict) -> dict:
    """Give sensitivity metrics on changing populations and errors on shared or changing keys."""
    reference = {p.key: p for p in baseline}
    current = {p.key: p for p in candidates}
    shared = sorted(current.keys() & reference.keys())
    added = sorted(current.keys() - reference.keys())
    removed = sorted(reference.keys() - current.keys())
    return label | {"threshold": evaluate.threshold_name(threshold)} | coverage | metrics.measure(candidates) | {
        "shared_keys_with_primary": len(shared), "added_keys_vs_primary": len(added),
        "removed_keys_vs_primary": len(removed),
        "shared_mae_primary": metrics.measure([reference[k] for k in shared])["mae"],
        "shared_mae_at_threshold": metrics.measure([current[k] for k in shared])["mae"],
        "added_keys_mae": metrics.measure([current[k] for k in added])["mae"],
        "removed_keys_mae_primary": metrics.measure([reference[k] for k in removed])["mae"],
    }


def evaluate_one(
    spec: references.Spec, reference: references.Reference, verified: fixed_snapshot.Verified,
    tables: dict[str, list[dict]], seed: int, resamples: int,
) -> None:
    """Add all comparisons to their tables, preserving dataset-specific results."""
    label = {"dataset": spec.id, "language": spec.language}
    language_words = verified.words[spec.language]
    nrc = verified.lexicons[spec.language]
    a_pairs, overlap = evaluate.resource_pairs(reference, nrc, SEVERE_RANGE)
    tables["resource_agreement"].append(label | overlap | metrics.measure(a_pairs, seed, resamples))
    tables["score_bins"].extend(label | {"stage": "VAL-3A", "method": "NRC", "view": "resource"} | row
                               for row in evaluate.score_bins(a_pairs))
    for threshold in evaluate.THRESHOLDS:
        candidates, counts = evaluate.resource_pairs(reference, nrc, threshold)
        tables["threshold_sensitivity"].append(sensitivity_row(
            label | {"stage": "VAL-3A", "method": "NRC", "view": "resource"}, candidates, a_pairs, threshold, counts,
        ))
    tables["native_coverage"].extend(label | record for record in evaluate.native_coverage(language_words, reference))

    tables["paired_items"].extend(label | {"stage": "VAL-3A", "method": "NRC", "view": "resource"} | asdict(p)
                                  for p in a_pairs)
    for key, ratings in reference.groups.items():
        tables["native_entries"].extend(label | {"normalized_key": key} | asdict(rating) for rating in ratings)
    for origin in ("unique", "repeated_equivalent", "nonsevere_conflict", "severe_conflict"):
        eligible = a_pairs if origin != "severe_conflict" else evaluate.resource_pairs(reference, nrc, None)[0]
        selected = [item for item in eligible if item.collision == origin]
        tables["subgroups"].append(
            label | {"stage": "VAL-3A", "method": "NRC", "view": "resource", "dimension": "collision",
                     "group": origin, "threshold": "none" if origin == "severe_conflict" else "0.5",
                     "paired_tokens": None, "descriptive_only": len(selected) < evaluate.OVERLAP_GATE}
            | metrics.measure(selected)
        )

    method_views = {}
    for method in METHODS:
        views, coverage = evaluate.study_pairs(language_words, reference, nrc, method, SEVERE_RANGE)
        method_views[method] = views
        method_label = label | {"method": method}
        for name, pairs in views.items():
            view_label = method_label | {"view": name}
            unique = metrics.unique_pairs(pairs)
            unit = metrics.measure(unique, seed, resamples)
            tables["study_agreement"].extend([
                view_label | {"unit": "unique_key"} | coverage | unit,
                view_label | {"unit": "token"} | coverage | metrics.measure(pairs),
            ])
            tables["paired_items"].extend(view_label | {"stage": "VAL-3B"} | asdict(p) for p in pairs)
            if name == "assigned_form":
                tables["criteria"].append(method_label | evaluate.criteria(
                    verified.coverage[spec.language, method], unit,
                ))
            if name != "indirect_lemma":
                tables["score_bins"].extend(view_label | {"stage": "VAL-3B"} | row for row in evaluate.score_bins(unique))

        tables["subgroups"].extend(label | {"stage": "VAL-3B", "threshold": "0.5"} | record
                                   for record in evaluate.subgroup_metrics(views, method)
                                   if record["group"] != "severe_conflict")
        for threshold in evaluate.THRESHOLDS:
            alternate, alt_counts = evaluate.study_pairs(language_words, reference, nrc, method, threshold)
            for name in ("assigned_form", "common_surface"):
                view_label = method_label | {"stage": "VAL-3B", "view": name}
                tables["threshold_sensitivity"].append(sensitivity_row(
                    view_label, metrics.unique_pairs(alternate[name]), metrics.unique_pairs(views[name]), threshold, alt_counts,
                ))
            if threshold is None:
                tables["subgroups"].extend(label | {"stage": "VAL-3B", "threshold": "none"} | record
                                           for record in evaluate.subgroup_metrics(alternate, method)
                                           if record["group"] == "severe_conflict")

    for name in ("assigned_form", "common_surface"):
        common, deltas = metrics.method_overlaps({m: method_views[m][name] for m in METHODS}, seed, resamples)
        tables["common_overlap"].extend(label | {"view": name} | row for row in common)
        tables["paired_differences"].extend(label | {"view": name} | row for row in deltas)
    lemma, surface, mixed = evaluate.paired_fallback_references(method_views["VAL-2"])
    tables["fallback_reference_pairs"].append(label | {"method": "VAL-2", "mixed_lemma_surface_keys": mixed,
        "lemma_reference_mae": metrics.measure(lemma)["mae"], "surface_reference_mae": metrics.measure(surface)["mae"]}
        | metrics.paired_delta(lemma, surface, seed, resamples))
    for name, paired in (("resource", a_pairs), ("assigned_form", method_views["VAL-2"]["assigned_form"]),
                         ("common_surface", method_views["VAL-2"]["common_surface"])):
        worst = sorted(paired, key=lambda p: (-abs(p.predicted - p.reference), p.key, p.word_id))
        seen = set()
        for item in worst:
            if item.key in seen:
                continue
            seen.add(item.key)
            tables["disagreements"].append(label | {"view": name, "absolute_error": abs(item.predicted - item.reference)}
                                           | asdict(item))
            if len(seen) == 10:
                break


def write_tables(folder: Path, local: Path, tables: dict[str, list[dict]]) -> None:
    """Write all aggregate tables publicly and protect detailed rows in the local tree."""
    private = {"paired_items", "native_entries", "disagreements"}
    for name, records in tables.items():
        # Union preserves first appearance and allows unavailable-resource inventory rows.
        columns = list(dict.fromkeys(key for row in records for key in row))
        if not columns:
            columns = ["dataset", "language"]
        write_csv((local if name in private else folder) / f"{name}.csv", records, columns)


def run(args: argparse.Namespace, output: Path = OUTPUT, local: Path = LOCAL, *,
        resource_dir: Path | None = None) -> int:
    """Acquire independently, verify the fixed experiment, and evaluate every usable dataset."""
    cache = resource_dir or local / "resources"
    tables = {name: [] for name in (
        "native_inventory", "resource_agreement", "study_agreement", "common_overlap", "paired_differences",
        "fallback_reference_pairs", "subgroups", "threshold_sensitivity", "native_coverage", "criteria", "score_bins", "paired_items",
        "native_entries", "disagreements",
    )}
    selected = PRIMARY if args.datasets == ["priority"] else set(references.SPECS) if args.datasets == ["all"] else set(args.datasets)
    loaded, resource_hashes, failures = {}, {}, {}
    for ref, spec in references.SPECS.items():
        if ref not in selected:
            continue
        try:
            path = references.acquire(spec, cache, args.reference.get(ref), args.offline)
            resource_hashes[ref] = digest(path)
            loaded[ref] = references.parse(spec, path)
        except ERRORS as error:
            failures[ref] = f"{type(error).__name__}: {error}"
            LOGGER.warning("%s: %s", ref, failures[ref])
        tables["native_inventory"].append(inventory_record(spec, loaded.get(ref), failures.get(ref)))
    declared = {references.SPECS[ref].language for ref in selected}
    for language in LANGUAGES:
        if language not in declared:
            note, source = BOUNDED.get(language, ("Reference dataset not selected for this run.", ""))
            tables["native_inventory"].append({
                "dataset": f"{language}_unavailable", "language": language,
                "resource_status": "resource_unavailable" if language in BOUNDED else "not_selected",
                "detail": note, "repository": source,
            })

    verified = fixed_snapshot.verify(args.nrc_archive, args.phase1_dir, args.phase2_dir, args.words, local,
                                    {references.SPECS[ref].language for ref in loaded})
    for ref, reference in loaded.items():
        LOGGER.info("Evaluating %s", ref)
        evaluate_one(references.SPECS[ref], reference, verified, tables, args.seed, args.resamples)
    for row in tables["native_inventory"]:
        if row["resource_status"] != "acquired_and_parsed":
            language = row["language"]
            for method in METHODS:
                tables["criteria"].append({"dataset": row["dataset"], "language": language, "method": method}
                                          | evaluate.criteria(verified.coverage[language, method], None))

    write_tables(output, local, tables)
    write_json(output / "validation_manifest.json", {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_datasets": sorted(selected), "evaluated_datasets": sorted(loaded), "failures": failures,
        "offline": args.offline, "phase2_integrity": verified.provenance, "native_sha256": resource_hashes,
        "supporting_files": {name: {"url": url, "sha256": digest(cache / name)}
                             for name, url in references.SUPPORT.items() if (cache / name).is_file()},
        "implementation_sha256": {file.name: digest(file) for file in sorted(Path(__file__).parent.glob("*.py"))},
        "runtime": {"python": platform.python_version(), "numpy": numpy.__version__,
                    "scipy": scipy.__version__, "openpyxl": openpyxl.__version__},
        "bootstrap": {"seed": args.seed, "resamples": args.resamples, "min_unique_keys": metrics.MIN_CI_KEYS},
        "criteria": {"content_coverage": evaluate.COVERAGE_GATE, "minimum_overlap": evaluate.OVERLAP_GATE,
                     "minimum_spearman": evaluate.SPEARMAN_GATE, "maximum_mae": evaluate.MAE_GATE},
        "thresholds": [evaluate.threshold_name(t) for t in evaluate.THRESHOLDS],
    })
    return int(not loaded)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Select references, fixed snapshots, and offline options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("all", "priority", *references.SPECS), default=["all"])
    parser.add_argument("--reference", action="append", default=[], metavar="DATASET=LOCAL_FILE")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--phase1-dir", type=Path)
    parser.add_argument("--phase2-dir", type=Path)
    parser.add_argument("--words", type=Path)
    parser.add_argument("--nrc-archive", type=Path, default=fixed_snapshot.VALENCE / ".local/NRC-VAD-Lexicon.zip")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=metrics.BOOTSTRAPS)
    add_options(parser)
    args = parser.parse_args(argv)
    if {"all", "priority"}.intersection(args.datasets) and len(args.datasets) != 1:
        parser.error("'all' or 'priority' must be used on its own")
    if args.resamples < 2000:
        parser.error("Use at least 2,000 bootstrap resamples")
    overrides = {}
    for value in args.reference:
        name, sep, path = value.partition("=")
        if not sep or not path or name not in references.SPECS or name in overrides:
            parser.error("--reference requires a known and unique DATASET=LOCAL_FILE")
        overrides[name] = Path(path)
    args.reference = overrides
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    selected = PRIMARY if args.datasets == ["priority"] else set(references.SPECS) if args.datasets == ["all"] else set(args.datasets)
    files = {"nrc_archive": args.nrc_archive, **{
        f"reference/{key}": args.reference.get(key, LOCAL / "resources" / references.SPECS[key].filename)
        for key in selected
    }}
    if args.phase1_dir:
        files.update({f"phase1/{name}": args.phase1_dir / name
                      for name in (*SNAPSHOT_FILES, "run_manifest.json")})
    if args.phase2_dir:
        files.update({f"phase2/{name}": args.phase2_dir / name
                      for name in ("valence_run_manifest.json", "valence_summary.csv")})
    if args.words:
        files["lexical_words"] = args.words
    execution = Run(args, "validation", "full" if args.datasets == ["all"] else "-".join(args.datasets),
                    direct_inputs=files)
    with execution.execute():
        args.phase1_dir = args.phase1_dir or upstream("pos", fixed_snapshot.PHASE1, *SNAPSHOT_FILES, "run_manifest.json", private=True)
        args.phase2_dir = args.phase2_dir or upstream("lexical", fixed_snapshot.VALENCE/"full",
                                                     "valence_run_manifest.json","valence_summary.csv")
        if args.words is None:
            lexical = upstream("lexical", fixed_snapshot.VALENCE/".local/full", private=True, optional=True)
            args.words = lexical/"lexical_valence.csv"
            if args.words.is_file():
                upstream("lexical", fixed_snapshot.VALENCE/".local/full", "lexical_valence.csv", private=True)
        if args.historical:
            verify_original(args.nrc_archive)
        status = run(args, execution.reports, execution.private, resource_dir=LOCAL/"resources")
        if status:
            raise RuntimeError(f"No native reference was evaluated; see {execution.reports}")
    return status


if __name__ == "__main__":
    sys.exit(main())
