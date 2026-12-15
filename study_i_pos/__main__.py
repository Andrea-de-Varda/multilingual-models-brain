"""Run native Study I POS annotation and export reproducible CSV tables."""

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
from dataclasses import asdict, fields
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Any

from study_i_common.io import atomic_text, digest, write_csv, write_json
from study_i_common.runs import Run, add_options, verify_original

from . import alignment
from .alignment import (
    LANGUAGES, METHOD, PILOT, SCAN_END, LinguisticWord, ParserToken, ParserWord,
    SourceRow, Transcript, ValidationIssue, WordLink, align_tokens, load_transcript,
    reconstruct, source_alignment, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "annotations" / "study_i"
STANZA_VERSION = "1.11.0"
RESOURCE_VERSION = "1.11.0"
PROCESSORS = ("tokenize", "mwt", "pos", "lemma")
COVERAGE_TARGET = 0.95
LOGGER = logging.getLogger(__name__)


def runtime_versions() -> dict[str, str | None]:
    """Identify packages relevant to the Stanza run without importing them."""
    result = {"python": platform.python_version()}
    for package in ("stanza", "torch", "numpy", "emoji", "protobuf", "requests", "networkx", "tqdm"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def resource_index(model_dir: Path, offline: bool) -> dict:
    """Read or download the pinned Stanza model registry."""
    from stanza.resources.common import download_resources_json

    path = model_dir / "resources.json"
    if not path.exists() and not offline:
        download_resources_json(str(model_dir), resources_version=RESOURCE_VERSION)
    return json.loads(path.read_text(encoding="utf-8"))


def model_configuration(resources: dict, model_language: str) -> tuple[dict[str, str], list[dict]]:
    """Resolve language-specific default processors and their checkpoint dependencies."""
    from stanza.resources.common import add_dependencies, flatten_processor_list, maintain_processor_list

    language_entry = resources[model_language]
    defaults = language_entry["default_processors"]
    processors = {key: defaults[key] for key in PROCESSORS if key in defaults}
    if not {"tokenize", "pos", "lemma"}.issubset(processors):
        raise ValueError(f"{model_language} lacks a default tokenizer, POS tagger or lemma processor")
    specification = maintain_processor_list(resources, model_language, None, processors.copy())
    if {key: models[0].package for key, models in specification} != processors:
        raise ValueError(f"{model_language}: Stanza resolved unexpected processors or packages")
    checkpoints = []
    # Stanza flattens dependencies through a set. Canonicalize their order across processes.
    resolved = sorted(flatten_processor_list(add_dependencies(resources, model_language, specification)))
    for key, package in resolved:
        if (key, package) == ("lemma", "identity"):
            continue
        entry = language_entry[key][package]
        checkpoints.append({
            "processor": key, "package": package, "md5": entry["md5"],
            "alternate_md5": entry.get("alternate_md5"),
        })
    return processors, checkpoints


def run_stanza(text: str, model_dir: Path, model: dict, offline: bool, resources: dict) -> list[ParserToken]:
    """Load verified checkpoints and parse the full scanned passage as contextual text."""
    import stanza
    import torch
    from stanza.resources.common import download_models

    language = model["model_language"]
    checkpoints = model["checkpoints"]
    if not offline:
        download_models(
            [(entry["processor"], entry["package"]) for entry in checkpoints],
            resources, language, model_dir=str(model_dir), resources_version=RESOURCE_VERSION,
        )
    for entry in checkpoints:
        path = model_dir / language / entry["processor"] / f"{entry['package']}.pt"
        if digest(path, "md5") not in {entry["md5"], entry["alternate_md5"]}:
            raise ValueError(f"Stanza checkpoint checksum mismatch: {path}")
    torch.manual_seed(model["seed"])
    torch.set_num_threads(model["threads"])
    pipeline = stanza.Pipeline(
        lang=language, dir=str(model_dir), package=None, processors=model["processors"].copy(),
        device=model["device"], download_method=None, resources_version=RESOURCE_VERSION,
        tokenize_pretokenized=False, tokenize_no_ssplit=False,
    )
    document = pipeline(text)
    return [
        ParserToken(
            sentence_id, token.text, token.start_char, token.end_char,
            [ParserWord(word.text, word.lemma, word.upos) for word in token.words],
        )
        for sentence_id, sentence in enumerate(document.sentences) for token in sentence.tokens
    ]


def annotate(
    language: str, text: str, transcript: Transcript, args: argparse.Namespace,
    runtime: dict, implementation: str, report: dict,
) -> tuple[list[LinguisticWord], list[WordLink]]:
    """Reuse a compatible inference result or execute and cache Stanza once."""
    if runtime["stanza"] != STANZA_VERSION:
        raise RuntimeError(f"Expected stanza=={STANZA_VERSION}, found {runtime['stanza']!r}")
    model_language = "nb" if language == "no" else language
    args.model_dir.mkdir(parents=True, exist_ok=True)
    resources = resource_index(args.model_dir, args.offline)
    processors, checkpoints = model_configuration(resources, model_language)
    model = {
        "model_language": model_language, "method": METHOD, "resources_version": RESOURCE_VERSION,
        "checkpoints": checkpoints, "processors": processors, "model_url": resources["url"],
        "resources_sha256": digest(args.model_dir / "resources.json"),
        "device": args.device, "threads": args.threads, "seed": args.seed,
        "tokenize_pretokenized": False, "tokenize_no_ssplit": False, "scan_end": SCAN_END,
    }
    report["model"] = model
    configuration = {
        "model": model, "runtime": runtime, "implementation_sha256": implementation,
        "source_sha256": transcript.checksum, "text_sha256": report["text_sha256"],
    }
    key = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode("utf-8")).hexdigest()
    cache = getattr(args, "cache_dir", args.output_dir / ".cache") / "inference" / language / f"{key}.json"
    report["inference_key"] = key
    if cache.exists() and not args.force:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            words = [LinguisticWord(**word) for word in data["words"]]
            links = [WordLink(**link) for link in data["links"]]
            report["execution_status"] = "cache_hit"
            return words, links
        except (ValueError, KeyError, TypeError):
            LOGGER.warning("%s: unreadable inference cache, rerunning", language)
    tokens = run_stanza(text, args.model_dir, model, args.offline, resources)
    report["execution_status"] = "executed"
    package_label = "|".join(f"{key}={value}" for key, value in processors.items())
    words, links = align_tokens(language, text, transcript.rows, tokens, package_label)
    write_json(cache, {
        "configuration": configuration, "words": [asdict(word) for word in words],
        "links": [asdict(link) for link in links],
    })
    return words, links


def process_language(
    language: str, requested: bool, args: argparse.Namespace, runtime: dict, implementation: str,
) -> tuple[Transcript, list[LinguisticWord] | None, list[WordLink], dict, dict]:
    """Run one language and retain validation and execution failures independently."""
    started = perf_counter()
    report = {
        "input": f"{language}.csv", "source_sha256": None, "text_sha256": None,
        "execution_status": "not_attempted", "research_status": "not_attempted", "error": None,
    }
    transcript = Transcript("", [], [])
    words, links = None, []
    try:
        transcript = load_transcript(args.input_dir / report["input"], language)
        report["source_sha256"] = transcript.checksum
        text = reconstruct(transcript.rows)
        report["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if any(issue.severity == "error" for issue in transcript.issues):
            report["research_status"] = "data_validation_failed"
        elif requested and not args.audit_only:
            if text:
                words, links = annotate(language, text, transcript, args, runtime, implementation, report)
            else:
                report["research_status"] = "empty_window"
    except Exception as error:
        if report["source_sha256"] is None:
            report["research_status"] = "data_validation_failed"
            transcript.issues.append(ValidationIssue(language, "unreadable_csv", "error", None, None, str(error)))
        elif report["execution_status"] == "executed":
            report["research_status"] = "alignment_failed"
        else:
            report["execution_status"] = "execution_failed"
            report["research_status"] = "execution_failed"
        report["error"] = f"{type(error).__name__}: {error}"
        LOGGER.exception("%s: %s", language, report["research_status"])

    summary = summarize(language, transcript.rows, words, links)
    if words is not None:
        coverage = summary["source_row_coverage"]
        if not summary["any_link_row_coverage"]:
            report["research_status"] = "alignment_failed"
        elif coverage < COVERAGE_TARGET:
            report["research_status"] = "coverage_failed"
        else:
            report["research_status"] = "unvalidated"
    report["elapsed_seconds"] = round(perf_counter() - started, 3)
    report["sentence_count"] = len({word.sentence_id for word in words}) if words is not None else None
    LOGGER.info("%s: %s / %s (source coverage = %s)", language, report["execution_status"],
                report["research_status"], summary["source_row_coverage"])
    summary.update(execution_status=report["execution_status"], research_status=report["research_status"])
    return transcript, words, links, summary, report


def parse_args() -> argparse.Namespace:
    """Read the Phase 1 command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", choices=(*LANGUAGES, "all"), default=PILOT)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "transcribed")
    parser.add_argument("--output-dir", type=Path, help="Alias for selecting a run directory.")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true", help="Export validation without importing Stanza.")
    parser.add_argument("--offline", action="store_true", help="Do not make model download requests.")
    parser.add_argument("--force", action="store_true", help="Ignore existing inference cache entries.")
    add_options(parser)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    if "all" in args.languages and len(args.languages) > 1:
        parser.error("Use --languages all on its own")
    if args.model_dir is None:
        args.model_dir = OUTPUT / ".cache" / "models" / RESOURCE_VERSION
    return args


def main() -> int:
    """Export all source audits and the selected languages' annotation results."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ordered = (*PILOT, *(code for code in LANGUAGES if code not in PILOT))
    selected = ordered if args.languages == ["all"] else tuple(dict.fromkeys(args.languages))
    scope = "audit" if args.audit_only else "full" if set(selected) == set(LANGUAGES) else "pilot" if set(selected) == set(PILOT) else "-".join(selected)
    transcripts = {f"transcript/{language}": args.input_dir / f"{language}.csv" for language in LANGUAGES}
    run = Run(args, "pos", scope, output=args.output_dir, direct_inputs=transcripts)
    with run.execute():
        if args.historical:
            for language in LANGUAGES:
                verify_original(args.input_dir / f"{language}.csv")
        args.output_dir, args.cache_dir = run.private, run.private / "cache"
        status = annotate(args, selected)
        for name in ("pos_summary.csv","validation_issues.csv","run_manifest.json"):
            shutil.copyfile(run.private/name,run.reports/name)
        if status:
            raise RuntimeError(f"POS annotation reported failures; see {run.reports}")
    return status


def annotate(args: argparse.Namespace, selected: tuple[str, ...]) -> int:
    """Write the selected annotation into the caller's output directory."""
    runtime = runtime_versions()
    implementation = hashlib.sha256(
        (digest(Path(__file__)) + digest(Path(alignment.__file__))).encode("ascii")
    ).hexdigest()
    source_rows, issues, words, links, summaries, reports = [], [], [], [], [], {}
    for language in dict.fromkeys((*selected, *LANGUAGES)):
        transcript, annotated, linked, summary, report = process_language(
            language, language in selected, args, runtime, implementation,
        )
        states = source_alignment(transcript.rows, annotated, linked) if annotated is not None else {}
        for row in transcript.rows:
            state = states.get(row.source_row_id, "unprocessed") if row.in_scanned_window else None
            source_rows.append(asdict(row) | {"alignment_status": state})
        issues.extend(asdict(issue) for issue in transcript.issues)
        words.extend(asdict(word) for word in annotated or [])
        links.extend(asdict(link) for link in linked)
        summaries.append(summary)
        reports[language] = report

    out = args.output_dir
    write_csv(out / "source_rows.csv", source_rows, [field.name for field in fields(SourceRow)] + ["alignment_status"])
    write_csv(out / "validation_issues.csv", issues, [field.name for field in fields(ValidationIssue)])
    write_csv(out / "linguistic_words.csv", words, [field.name for field in fields(LinguisticWord)])
    write_csv(out / "word_source_links.csv", links, [field.name for field in fields(WordLink)])
    write_csv(out / "pos_summary.csv", summaries, list(summaries[0]))
    write_json(out / "run_manifest.json", {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime": runtime, "implementation_sha256": implementation,
        "selected_languages": [] if args.audit_only else selected,
        "scan_end": SCAN_END, "coverage_target": COVERAGE_TARGET,
        "offline": args.offline, "device": args.device, "threads": args.threads, "seed": args.seed,
        "languages": reports,
    })
    failures = {"execution_failed", "alignment_failed", "data_validation_failed", "coverage_failed"}
    return int(any(report["research_status"] in failures for report in reports.values()))


if __name__ == "__main__":
    sys.exit(main())
