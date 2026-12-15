"""Run Study I NRC VAD lexical annotation and export local scores and aggregate results."""

import argparse
import csv
import hashlib
import json
import logging
import platform
import re
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

from study_i_common.io import digest, write_csv, write_json
from study_i_common.runs import Run, add_options, upstream
from study_i_pos.alignment import LANGUAGES, PILOT

from . import analysis, lexicon, review, snapshot

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "annotations" / "study_i"
OUTPUT = PHASE1 / "valence"
ARCHIVE_NAME = "NRC-VAD-Lexicon.zip"
LOGGER = logging.getLogger(__name__)
RESOURCE_ERRORS = (OSError, ValueError, KeyError, BadZipFile, csv.Error)


def resource_manifest(path: Path, resource: lexicon.Resource) -> dict:
    """Record the acquisition provenance and actual archive or directory inventory."""
    sha256 = digest(path) if path.is_file() else None
    acquired = {}
    sidecar = path.with_suffix(".zip.acquisition.json")
    if path.is_file() and sidecar.is_file():
        try:
            observed = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            if observed.get("sha256") == sha256:
                acquired = observed
        except (ValueError, OSError):
            LOGGER.warning("Could not read the resource acquisition sidecar")
    return {
        "state": "available", "format": "zip" if path.is_file() else "extracted_directory",
        "archive_sha256": sha256, "matches_verified_archive": sha256 == lexicon.OFFICIAL_SHA256,
        "acquisition": acquired or None, "available_resource_languages": resource.available,
        "members_sha256": resource.hashes,
    }


def run(args: argparse.Namespace, output: Path = OUTPUT, *,
        private_dir: Path | None = None, resource_cache: Path | None = None) -> int:
    """Execute languages independently and write an aggregate and a private snapshot."""
    name = args.run_name
    public = output / name if private_dir is None else output
    private = private_dir if private_dir is not None else output / ".local" / name
    cache = resource_cache or output / ".local" / ARCHIVE_NAME
    input_failure = None
    try:
        phase1 = snapshot.load_snapshot(args.phase1_dir)
    except (OSError, ValueError, csv.Error) as error:
        input_failure = f"{type(error).__name__}: {error}"
        LOGGER.error("Phase 1 snapshot failed: %s", input_failure)
        phase1 = snapshot.Snapshot({}, dict.fromkeys(LANGUAGES, input_failure), {})

    reports, summaries, pos, agreements = {}, [], [], []
    words, samples, candidates, inventories = [], [], [], []
    with ExitStack() as stack:
        resource_state = {}
        resource = None
        if input_failure is None:
            try:
                path = lexicon.acquire(cache, args.resource, args.offline)
                resource = stack.enter_context(lexicon.open_resource(path))
                resource_state = resource_manifest(path, resource)
            except RESOURCE_ERRORS as error:
                resource_state = {"state": "unavailable", "error": f"{type(error).__name__}: {error}"}
                LOGGER.error("NRC resource failed: %s", resource_state["error"])
        for language in args.languages:
            report = {"resource_language": lexicon.LANGUAGE_NAMES[language], "execution_status": "executed",
                      "validation_status": "unvalidated", "phase1": None, "error": None}
            language_input = phase1.languages.get(language)
            language_lexicon = None
            if language_input is None:
                report.update(execution_status="input_validation_failed", validation_status="not_evaluated",
                              error=phase1.errors[language])
            else:
                report["phase1"] = {"execution_status": language_input.phase1_execution,
                                    "research_status": language_input.phase1_research, **language_input.counts}
                if resource is None:
                    report.update(execution_status="resource_unavailable", validation_status="not_evaluated",
                                  error=resource_state["error"])
                else:
                    try:
                        language_lexicon = resource.translation(language)
                        inventories.append({"language": language} | language_lexicon.inventory)
                    except RESOURCE_ERRORS as error:
                        report.update(execution_status="resource_unavailable", validation_status="not_evaluated",
                                      error=f"{type(error).__name__}: {error}")
            reports[language] = report
            results = analysis.annotate(language_input.words if language_input else [], language_lexicon)
            available = language_lexicon is not None
            if language_input is not None:
                words.extend(analysis.word_exports(results, language_input))
            if available:
                cases, entries = review.review_rows(language, results, language_input, args.seed)
                samples.extend(cases)
                candidates.extend(entries)
            coverages = {}
            for method in analysis.METHODS:
                metrics = analysis.summarize(method, results, available)
                if language_input is None:
                    metrics = dict.fromkeys(metrics) | {"coverage_status": "not_evaluated"}
                key = {"language": language, "method": method}
                summaries.append(key | metrics | {
                    "execution_status": report["execution_status"], "validation_status": report["validation_status"],
                })
                coverages[method] = metrics["coverage_status"]
                for record in analysis.pos_coverage(method, results, available):
                    if language_input is None:
                        record.update(tokens=None, eligible_tokens=None)
                    pos.append(key | record)
            disagreements = analysis.compare_methods(results, available)
            agreements.append({"language": language} | disagreements)
            report["coverage_status"] = coverages
            if language == "vi" and available:
                same = disagreements["normalized_form_differences"] == disagreements["lookup_outcome_differences"] == 0
                report["vietnamese_identity_check"] = "passed" if same else "failed"
                if not same:
                    LOGGER.warning("Vietnamese normalized surface and lemma results differ")
            LOGGER.info("%s: %s / %s%s", language, report["execution_status"],
                        report["coverage_status"]["VAL-2"], f" ({report['error']})" if report["error"] else "")

    total: Counter = Counter()
    for data in phase1.languages.values():
        total.update(data.counts)
    fingerprints = {p.name: digest(p) for p in (Path(__file__), Path(analysis.__file__),
                    Path(lexicon.__file__), Path(review.__file__), Path(snapshot.__file__))}
    fingerprints["study_i_pos/alignment.py"] = digest(ROOT / "study_i_pos" / "alignment.py")
    fingerprints["study_i_pos/__main__.py"] = digest(ROOT / "study_i_pos" / "__main__.py")
    fingerprint = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()

    write_csv(private / "lexical_valence.csv", words, list(analysis.WORD_EXPORT_FIELDS))
    write_csv(private / "qualitative_review.csv", samples, list(review.REVIEW_FIELDS))
    write_csv(private / "collision_candidates.csv", candidates, list(review.CANDIDATE_FIELDS))
    write_csv(public / "valence_summary.csv", summaries, list(summaries[0]))
    write_csv(public / "pos_coverage.csv", pos, list(pos[0]))
    write_csv(public / "surface_lemma_agreement.csv", agreements, list(agreements[0]))
    inventory_fields = ["language", "entries", "missing_translations", "normalized_keys", "raw_min", "raw_max",
                        "repeated_equivalent_keys", "nonsevere_conflict_keys", "severe_conflict_keys",
                        "normalization_collision_keys", "translation_collision_keys", "duplicate_source_rows",
                        "resource_language", "member", "sha256"]
    write_csv(public / "resource_inventory.csv", inventories, inventory_fields)
    write_json(public / "valence_run_manifest.json", {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_name": name, "selected_languages": args.languages,
        "runtime": {"python": platform.python_version(), "unicode": lexicon.unicodedata.unidata_version,
                    "dependencies": "Python standard library plus the repository's Phase 1 helpers"},
        "phase1_input_sha256": phase1.hashes,
        "phase1_audit": {"available_languages": sorted(phase1.languages), "totals": dict(total),
                         "failures": phase1.errors},
        "implementation_sha256": fingerprint, "implementation_files_sha256": fingerprints,
        "resource": {
            "name": "NRC Valence, Arousal, and Dominance Lexicon", "version": "1",
            "english_release": "July 2018", "translations": "August 2022",
            "download_url": lexicon.DOWNLOAD_URL, "homepage": lexicon.HOME_PAGE, "citation": lexicon.CITATION,
            "terms": "Non-commercial research/education, citation and notice preservation, no redistribution",
            "verified_archive_sha256": lexicon.OFFICIAL_SHA256, "offline": args.offline,
        } | resource_state,
        "parameters": {
            "normalization": lexicon.NORMALIZATION, "severe_normalized_range_above": float(lexicon.SEVERE_RANGE),
            "aggregation": "mean across distinct (English source form, raw valence) pairs",
            "fallback": "only when normalized surface is absent",
            "score_transform": "2 * raw_valence - 1", "content_target": analysis.CONTENT_TARGET,
            "review_seed": args.seed,
        },
        "languages": reports,
    })
    return int(any(report["execution_status"] != "executed" or report.get("vietnamese_identity_check") == "failed"
                   for report in reports.values()))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the subset and local NRC resource options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", choices=(*LANGUAGES, "pilot", "all"), default=["pilot"])
    parser.add_argument("--phase1-dir", type=Path)
    parser.add_argument("--resource", type=Path, help="Local NRC ZIP or extracted package root.")
    parser.add_argument("--offline", action="store_true", help="Use only locally available NRC resources.")
    parser.add_argument("--run-name", help="Snapshot name, defaulting to pilot, full or a named language subset.")
    parser.add_argument("--seed", type=int, default=review.REVIEW_SEED)
    add_options(parser)
    args = parser.parse_args(argv)
    if {"pilot", "all"}.intersection(args.languages) and len(args.languages) > 1:
        parser.error("Use pilot or all on its own")
    if args.languages == ["pilot"]:
        args.languages = PILOT
    elif args.languages == ["all"]:
        args.languages = LANGUAGES
    else:
        args.languages = tuple(dict.fromkeys(args.languages))
    if args.run_name is None:
        if set(args.languages) == set(PILOT):
            args.run_name = "pilot"
        elif set(args.languages) == set(LANGUAGES):
            args.run_name = "full"
        else:
            args.run_name = "subset-" + "-".join(args.languages)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("--run-name must use letters, numbers, underscores or hyphens")
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    scope = "full" if set(args.languages) == set(LANGUAGES) else "pilot" if set(args.languages) == set(PILOT) else args.run_name
    resource = args.resource or OUTPUT / ".local" / ARCHIVE_NAME
    files = {"nrc_archive": resource}
    if resource.is_dir():
        package = resource / lexicon.PACKAGE if (resource / lexicon.PACKAGE).is_dir() else resource
        files = {"nrc_notice": package / "README.txt"}
        files.update({f"nrc/{language}": package / lexicon.TRANSLATIONS /
                      f"{lexicon.LANGUAGE_NAMES[language]}{lexicon.SUFFIX}" for language in args.languages})
    if args.phase1_dir:
        files.update({f"phase1/{name}": args.phase1_dir / name
                      for name in (*snapshot.SNAPSHOT_FILES, "run_manifest.json")})
    execution = Run(args, "lexical", scope, direct_inputs=files)
    with execution.execute():
        args.phase1_dir = args.phase1_dir or upstream("pos", PHASE1, *snapshot.SNAPSHOT_FILES, "run_manifest.json", private=True)
        status = run(args, execution.reports, private_dir=execution.private, resource_cache=OUTPUT/".local"/ARCHIVE_NAME)
        if status:
            raise RuntimeError(f"Lexical annotation reported failures; see {execution.reports}")
    return status


if __name__ == "__main__":
    sys.exit(main())
