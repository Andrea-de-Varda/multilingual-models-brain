"""Audit and aggregate TR-01 without reading fMRI target values."""

import argparse
import json
import math
import platform
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from study_i_common.io import digest, write_csv, write_json
from study_i_common.runs import Run, add_options
from study_i_pos.alignment import CONTENT, LANGUAGES, LEXICAL, PILOT, UPOS

from . import diagnostics as audit
from .features import REPRESENTATIONS, aggregate, fraction, mean, sentence_audit
from .grid import BLOCK, N_TRS, STEP, TRAIL, alignment_audit
from .inputs import LOCAL, METHODS, PUBLIC, ROOT, Frozen, load


def export(path: Path, rows: list[dict]) -> None:
    """Write all columns, using JSON for local ID arrays and blanks for missing values."""
    identifiers = list(dict.fromkeys(key for row in rows for key in row))
    columns = identifiers or ["status"]
    write_csv(path, [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple, dict)) else value
                      for key, value in row.items()} for row in rows], columns)


def conservation(tables: dict, detail: dict, frozen: Frozen, languages: tuple[str, ...]) -> dict:
    """Check all grids, exact IDs, source, UD, score and event conservation."""
    keys = [(language, tr) for language in languages for tr in range(N_TRS)]
    for name, rows in tables.items():
        if [(r["language"], r["tr_index"]) for r in rows] != keys:
            raise ValueError(f"{name} has duplicated, missing or unordered TR keys")
    selected_sources = sum(len(frozen.sources[lang]) for lang in languages)
    selected_words = sum(len(frozen.words[lang]) for lang in languages)
    selected_sentences = [s for s in frozen.sentences if s.language in languages]
    invalid_source = sum(r["tr_index"] < 0 for r in detail["source_to_tr"])
    invalid_word = sum(r["tr_index"] < 0 for r in detail["word_to_tr"])
    sources = sum(r["source_count"] for r in tables["source_features"])
    words = sum(r["ud_word_count"] for r in tables["pos_features"])
    if sources + invalid_source != selected_sources or words + invalid_word != selected_words:
        raise ValueError("Source or linguistic word count is not conserved")
    assigned_words = [r for r in detail["word_to_tr"] if r["tr_index"] >= 0]
    original_upos = Counter(r["upos"] for r in assigned_words)
    if any(sum(row[f"{tag}_count"] for row in tables["pos_features"]) != original_upos[tag] for tag in UPOS):
        raise ValueError("One or more UPOS category counts are not conserved")
    for rows, key in ((detail["source_to_tr"], "source_row_id"), (detail["word_to_tr"], "word_id")):
        if len({(r["language"], r[key]) for r in rows}) != len(rows):
            raise ValueError(f"Duplicate frozen {key} in contribution table")
    for row in tables["pos_features"]:
        proportions = [val for key, val in row.items() if key.endswith("_proportion") and key[0].isupper()]
        if row["lexical_count"] and not math.isclose(math.fsum(proportions), 1.0, abs_tol=1e-12):
            raise ValueError("Lexical UPOS proportions do not sum to one")
        if row["lexical_count"] == 0 and any(value is not None for value in proportions):
            raise ValueError("Empty lexical denominator has a defined proportion")
    x = tables["lexical_features"]
    v2_assigned = sum(row["val2_lex_scored"] for row in x)
    observed_direct = sum(row["val2_score"] is not None for row in assigned_words)
    if v2_assigned != observed_direct or len({(r["language"], word) for r in x for word in r["val2_lex_scored_word_ids"]}) != v2_assigned:
        raise ValueError("VAL-2 lexical token count is not conserved")
    selected_scores = [r["val2_score"] for r in assigned_words if r["val2_score"] is not None]
    if not math.isclose(math.fsum(row["val2_lex_sum"] or 0 for row in x), math.fsum(selected_scores), abs_tol=1e-12):
        raise ValueError("VAL-2 score sum is not conserved")
    lexical_counts = {}
    for domain, tags in (("lex", LEXICAL), ("content", CONTENT)):
        subset = [r for r in assigned_words if r["upos"] in tags]
        statuses = Counter(r["val2_status"] for r in subset)
        expected = {"eligible": len(subset), "scored": sum(r["val2_score"] is not None for r in subset),
                    "unmatched": statuses["unmatched"], "severe_conflict": statuses["ambiguous_collision"]}
        expected["other_unavailable"] = expected["eligible"] - expected["scored"] - expected["unmatched"] - expected["severe_conflict"]
        if any(sum(row[f"val2_{domain}_{key}"] for row in x) != count for key, count in expected.items()):
            raise ValueError(f"VAL-2 {domain} status counts are not conserved")
        lexical_counts[domain] = expected
    events = tables["sentence_end"]
    if len({(row["language"], sid) for row in events for sid in row["val4_sentence_ids"]}) != len(selected_sentences):
        raise ValueError("Primary event representation changed sentence IDs")
    intended = len(selected_sentences)
    event_counts = {}
    for method in METHODS:
        total, valid, missed = (sum(r[f"{method}_{name}"] for r in events)
                                for name in ("event_count", "valid_count", "unavailable_count"))
        raw = [frozen.scores[method].get((s.language, str(s.sentence_id))) for s in selected_sentences]
        original = [record.value for record in raw if record is not None and record.value is not None]
        if total != intended or valid + missed != total or valid != len(original):
            raise ValueError(f"Sentence events are not conserved for {method}")
        if not math.isclose(math.fsum(r[f"{method}_sum"] or 0 for r in events), math.fsum(original), abs_tol=1e-12):
            raise ValueError(f"Event score sum differs for {method}")
        event_counts[method] = {"events": total, "valid": valid, "unavailable": missed}
    if any(r["uses_future_sentence_content"] for r in detail["sentence_to_tr"] if r["representation"] != "duration_overlap"):
        raise ValueError("Completed-sentence representation uses future events")
    if any(not 0 <= row["source_timestamp_coverage"] <= 1 for row in tables["source_features"]):
        raise ValueError("Source interval union exceeds TR duration")
    return {"tr_records_per_representation": len(keys), "sources_assigned": sources,
            "sources_unassigned": invalid_source, "words_assigned": words, "words_unassigned": invalid_word,
            "val2_scored_assigned": v2_assigned, "val2_content_scored_assigned": sum(r["val2_content_scored"] for r in x),
            "val2_status_counts": lexical_counts, "upos_assigned_counts": {tag: original_upos[tag] for tag in UPOS},
            "val2_scored_unassigned": sum(r["val2_score"] is not None and r["tr_index"] < 0 for r in detail["word_to_tr"]),
            "sentence_events": event_counts, "trs_with_sentence_end": sum(r["val4_event_count"] > 0 for r in events),
            "trs_without_sentence_end": sum(r["val4_no_event"] for r in events), "additional_shift_tr": 0}


def language_coverage(tables: dict, languages: tuple[str, ...]) -> list[dict]:
    """Condense primary denominators and usable TR counts for the research report."""
    output = []
    for language in (*languages, "ALL"):
        group = {name: [r for r in rows if language == "ALL" or r["language"] == language] for name, rows in tables.items()}
        lexical = group["lexical_features"]
        row = {"language": language, "n_trs": len(lexical),
               "source_event_trs": sum(not r["source_no_end_event"] for r in group["source_features"]),
               "source_timing_occupied_trs": sum(r["source_span_union_s"] > 0 for r in group["source_features"]),
               "mean_source_timestamp_coverage": mean(r["source_timestamp_coverage"] for r in group["source_features"]),
               "word_event_trs": sum(r["ud_word_count"] > 0 for r in group["pos_features"]),
               "lexical_pos_trs": sum(r["lexical_count"] > 0 for r in group["pos_features"]),
               "sentence_end_event_trs": sum(r["val4_event_count"] > 0 for r in group["sentence_end"])}
        for domain in ("lex", "content"):
            pre = f"val2_{domain}"
            row |= {f"{pre}_{key}": sum(r[f"{pre}_{key}"] for r in lexical) for key in
                    ("eligible", "scored", "unmatched", "severe_conflict", "other_unavailable", "no_eligible_words")}
            row[f"{pre}_usable_trs"] = sum(not r[f"{pre}_missing_mean"] for r in lexical)
            row[f"{pre}_eligible_but_no_score_trs"] = sum(r[f"{pre}_missing_mean"] and not r[f"{pre}_no_eligible_words"] for r in lexical)
            row[f"{pre}_token_coverage"] = fraction(row[f"{pre}_scored"], row[f"{pre}_eligible"])
        for rep in REPRESENTATIONS:
            for method in METHODS:
                row[f"{rep}_{method}_usable_trs"] = sum(not item[f"{method}_missing_mean"] for item in group[rep])
        output.append(row)
    return output


def block_trajectories(tables: dict, languages: tuple[str, ...]) -> list[dict]:
    """Export aggregated 26-second trajectories with a contextual five-sentence minimum."""
    rows = []
    for language in languages:
        group = {name: [r for r in records if r["language"] == language] for name, records in tables.items()}
        for block, first in enumerate(range(0, N_TRS, BLOCK // STEP)):
            chunk = {name: records[first:first + BLOCK // STEP] for name, records in group.items()}
            row = {"language": language, "block": block, "start_s": block * BLOCK, "end_s": (block + 1) * BLOCK,
                   "source_rate": mean(r["source_rate"] for r in chunk["source_features"]),
                   "ud_word_rate": mean(r["ud_word_rate"] for r in chunk["pos_features"])}
            for tag in ("NOUN", "VERB", "AUX", "ADJ", "PRON"):
                row[f"{tag}_proportion"] = fraction(sum(r[f"{tag}_count"] for r in chunk["pos_features"]),
                                                     sum(r["lexical_count"] for r in chunk["pos_features"]))
            for domain in ("lex", "content"):
                pre = f"val2_{domain}"
                row[f"{pre}_coverage"] = fraction(sum(r[f"{pre}_scored"] for r in chunk["lexical_features"]),
                                                   sum(r[f"{pre}_eligible"] for r in chunk["lexical_features"]))
            for rep in REPRESENTATIONS:
                for method in METHODS:
                    items = chunk[rep]
                    unique = len({identifier for r in items for identifier in r[f"{method}_valid_sentence_ids"]})
                    row[f"{rep}_{method}_valid_sentence_count"] = unique
                    row[f"{rep}_{method}_mean"] = (mean(r[f"{method}_mean"] for r in items
                                                       if r[f"{method}_mean"] is not None) if unique >= 5 else None)
            rows.append(row)
    return rows


def readiness() -> dict:
    """Inventory original encoding prerequisites by path metadata only."""
    def available(path: Path) -> dict:
        return {"path": path.relative_to(ROOT).as_posix(), "present": path.is_file(),
                "bytes": path.stat().st_size if path.is_file() else None}

    dependencies = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "himalaya", "torch", "transformers", "tqdm"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    files = ("Alice_Story_TimeSeries.csv", "Alice_Story_TimeSeries_native.csv", "Alice_Story_TimeSeries_MD.csv",
             "dict_fROI", "dict_fROI_rh", "dict_fROI_native", "dict_fROI_md", "dict_fMRI", "dict_fMRI_rh", "dict_fMRI_md")
    return {"inspection": "file existence, byte sizes and upstream documentation; no fMRI arrays loaded",
            "documented_design": {"raw_volumes_per_row": 142, "processed_trs_per_series": 130, "languages": 12,
                                  "participants_per_language": 2, "already_shifted_trs": 3,
                                  "primary_shape": "dict_fROI[language][participant][fROI] gives a length-130 vector"},
            "fmri_assets": [available(ROOT / "data" / name) for name in files],
            "demo_word_embedding_cache": [available(ROOT / "demo/cache" / f"distilmbert_{code}") for code in LANGUAGES],
            "repository_wide_embeddings": (ROOT / "embeddings").is_dir(),
            "implementations": {"within": "fit_encoding.py:monolingual_encoding; demo/demo_utils.py:within_encoding",
                                "across": ("fit_encoding.py:multilingual_encoding and multilingual_encoding_multitrain;"
                                           " demo/demo_utils.py:across_encoding"),
                                "reduced_demo": "demo/run_demo.py defaults to DistilmBERT WITHIN layers and paper ACROSS layer"},
            "installed_versions": dependencies}


def run(languages: tuple[str, ...], public: Path, local: Path) -> None:
    """Run verified temporal construction, diagnostics and local/public exports."""
    frozen = load()
    tables, detail, segments = aggregate(frozen, languages)
    verification = conservation(tables, detail, frozen, languages)
    offsets = [float(r["end"]) for r in detail["source_to_tr"] if r["tr_index"] >= 0]
    timing = alignment_audit(ROOT / "fit_encoding.py", offsets)
    summary, sentence_details = sentence_audit(segments, languages)
    features = audit.registry(tables)
    public_features = {name: {r["feature"] for r in features if r["table"] == name and not r["local_only"]}
                       for name in tables}
    names = {name: f"tr_contextual_{name}.csv" if name in REPRESENTATIONS or "_exclude_over_" in name else f"tr_{name}.csv"
             for name in tables}
    for name, rows in tables.items():
        export(local / names[name], rows)
        if name == "inventory":
            export(public / names[name], rows)
        elif "_exclude_over_" not in name:
            allowed = public_features[name] | {"language", "tr_index"}
            export(public / names[name], [{key: value for key, value in row.items() if key in allowed} for row in rows])
    for name, rows in detail.items():
        export(local / f"{name}.csv", rows)
    export(local / "sentence_duration_details.csv", sentence_details)
    export(public / "sentence_duration_summary.csv", summary)
    export(public / "feature_registry.csv", features)
    export(public / "language_quality.csv", [frozen.language_quality[language] for language in languages])
    export(public / "language_temporal_coverage.csv", language_coverage(tables, languages))
    export(public / "missingness_patterns.csv", audit.missing_patterns(tables, languages))
    cov, private_dist, public_dist = audit.feature_audit(tables, features, languages)
    export(public / "feature_coverage.csv", cov)
    export(public / "feature_distributions.csv", public_dist)
    export(local / "feature_distributions.csv", private_dist)
    correlations, rates = audit.redundancy(tables, languages)
    export(local / "feature_redundancy.csv", correlations)
    export(public / "feature_redundancy.csv", [r if r["pairwise_n"] >= 10 else r | {"pearson": None, "spearman": None}
                                               for r in correlations])
    export(public / "source_ud_rate_relationship.csv", rates)
    export(public / "fold_boundary_audit.csv", audit.fold_audit(detail["sentence_to_tr"], languages))
    short, comp = audit.strategy_audit(tables, languages)
    export(public / "long_sentence_sensitivity.csv", short)
    export(public / "contextual_strategy_comparison.csv", comp)
    export(public / "block_trajectories.csv", block_trajectories(tables, languages))
    write_json(public / "feature_dependencies.json", audit.FEATURE_RELATIONSHIPS)
    write_json(public / "sensitivity_configurations.json", {
        "primary_languages": list(languages),
        "pos_external_threshold_sensitivity": {
            "excluded_languages": ["mr", "ta"],
            "retained_in_this_run": [lang for lang in languages if frozen.language_quality[lang]["pos_sensitivity_included"]],
            "reason": "Marathi and Tamil fell below both end-to-end UPOS 0.85 and macro F1 0.75 on external UD.",
            "applied_to_primary_tables": False,
        },
        "contextual_long_span_sensitivity": {"exclude_if_duration_above_s": 30, "applied_to_primary_tables": False},
        "duration_flag_thresholds_s": [15, 30], "trailing_window_s": TRAIL,
    })
    write_json(public / "encoding_readiness.json", readiness())
    write_json(public / "alignment_audit.json", timing)
    write_json(public / "run_manifest.json", {
        "languages": list(languages), "inputs": frozen.provenance, "conservation": verification,
        "temporal_grid": {"tr_duration_s": STEP, "trs_per_language": N_TRS, "boundary": "(start,end]",
                          "block_duration_s": BLOCK, "trailing_window_s": TRAIL, "long_sensitivity_threshold_s": 30,
                          "primary_contextual": "sentence_end", "fmri_shift_added_tr": 0},
        "privacy": {"public_context_block_min_distinct_sentences": 5, "public_correlation_min_pairs": 10,
                    "individual_scores_and_exact_contributions": "ignored local directory"},
        "runtime": {"python": platform.python_version()} | {lib: version(lib) for lib in ("numpy", "pandas", "scipy")},
        "upstream_timing_sha256": {name: digest(ROOT / name) for name in ("fit_encoding.py", "demo/demo_utils.py")},
        "implementation_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "public_csv_sha256": {p.name: digest(p) for p in sorted(public.glob("*.csv"))},
        "local_feature_sha256": {p.name: digest(p) for p in sorted(local.glob("*.csv"))},
    })
    print(json.dumps(verification, indent=2), flush=True)


def main() -> None:
    """Run the four-language pilot or twelve-language study snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run ro, fr, es and vi in a separate directory.")
    add_options(parser)
    args = parser.parse_args()
    execution = Run(args, "temporal", "pilot" if args.pilot else "full")
    with execution.execute():
        run(PILOT if args.pilot else tuple(LANGUAGES), execution.reports, execution.private)


if __name__ == "__main__":
    main()
