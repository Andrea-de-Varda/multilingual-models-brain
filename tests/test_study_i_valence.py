"""Synthetic unit fixtures and an opt-in test of the official local NRC archive."""

import csv
import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from study_i_pos.__main__ import digest, write_csv, write_json
from study_i_pos.alignment import METHOD, UPOS

from study_i_valence.__main__ import ARCHIVE_NAME, OUTPUT, parse_args, run
from study_i_valence.analysis import annotate, compare_methods, pos_coverage, summarize, word_exports
from study_i_valence.lexicon import (
    LANGUAGE_NAMES, OFFICIAL_SHA256, acquire, normalize, normalize_score, open_resource, parse_translation,
)
from study_i_valence.snapshot import LINK_FIELDS, SOURCE_FIELDS, SUMMARY_FIELDS, WORD_FIELDS, load_snapshot


def translation(*rows: tuple[str, str, str], language: str = "Romanian") -> bytes:
    """Make synthetic UTF-8 test data in the observed NRC per-language TSV format."""
    header = f"English Word\tValence\tArousal\tDominance\t{language} Word\n"
    return (header + "".join(f"{source}\t{score}\t0.5\t0.5\t{target}\n"
                             for source, score, target in rows)).encode()


def word(surface: str, lemma: str, upos: str = "NOUN", idx: int = 0, language: str = "ro") -> dict[str, str]:
    """Make a synthetic word compatible with the Phase 1 join contract."""
    return dict.fromkeys(WORD_FIELDS, "") | {
        "language": language, "surface": surface, "lemma": lemma, "upos": upos, "word_id": str(idx),
        "token_id": "0", "sentence_id": "0", "token_surface": "different parent form",
        "is_mwt": "False", "mapping_status": "mapped", "start": "1.1", "end": "1.9",
        "annotation_method": METHOD,
    }


def write_fixture(path: Path, languages: tuple[str, ...] = ("ro",)) -> None:
    """Write a small valid Phase 1 snapshot with synthetic isolated language groups."""
    words = [word("bune", "bun", language=language) for language in languages]
    sources = [{"language": language, "source_row_id": "5", "in_scanned_window": "True"} for language in languages]
    links = [{"language": language, "word_id": "0", "source_row_id": "5", "relationship": "one_to_one"}
             for language in languages]
    reports = {"execution_status": "cache_hit", "research_status": "unvalidated"}
    summaries = [
        {"language": language, "original_rows": 1, "eligible_rows": 1, "linguistic_words": 1,
         "lexical_words": 1, "content_words": 1} | reports | {f"{tag}_count": int(tag == "NOUN") for tag in UPOS}
        for language in languages
    ]
    for filename, rows, fields in (
        ("linguistic_words.csv", words, WORD_FIELDS), ("source_rows.csv", sources, SOURCE_FIELDS),
        ("word_source_links.csv", links, LINK_FIELDS), ("pos_summary.csv", summaries, SUMMARY_FIELDS),
    ):
        write_csv(path / filename, rows, list(fields))
    write_json(path / "run_manifest.json", {"selected_languages": list(languages),
                                          "languages": dict.fromkeys(languages, reports)})


class LexiconTests(unittest.TestCase):
    def test_parse_exact_schema_and_multiword_entries(self):
        data = translation(("queen", "0.61", "  Hoàng   hậu "), language="Vietnamese")
        lex = parse_translation(data, "Vietnamese")
        self.assertIn("hoàng hậu", lex.groups)
        self.assertEqual(lex.groups["hoàng hậu"].entries[0].target, "  Hoàng   hậu ")
        self.assertEqual(lex.inventory["entries"], 1)
        with self.assertRaisesRegex(ValueError, "header"):
            parse_translation(data, "Romanian")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_translation(translation() + b"bad\t0.7\n", "Romanian")

    def test_normalization_preserves_marks_and_punctuation(self):
        self.assertEqual(normalize("  CETĂȚI\tCAFE\u0301 "), "cetăți café")
        self.assertNotEqual(normalize("fata"), normalize("față"))
        self.assertNotEqual(normalize("l’ami"), normalize("l'ami"))
        self.assertEqual(normalize("نیم\u200cفاصله"), "نیم\u200cفاصله")

    def test_duplicate_rows_carry_no_extra_weight(self):
        lex = parse_translation(translation(
            ("kind", "0.7", "bun"), ("kind", "0.7", "bun"), ("good", "0.9", "bun"),
        ), "Romanian")
        group = lex.groups["bun"]
        self.assertEqual((len(group.entries), group.distinct, group.raw_mean), (3, 2, Decimal("0.8")))
        self.assertTrue(group.translation_collision)
        self.assertFalse(group.normalization_collision)
        self.assertEqual(group.collision, "nonsevere_conflict")

    def test_normalization_and_equivalent_score_collisions(self):
        lex = parse_translation(translation(
            ("kind", "0.7", "Bún"), ("pleasant", "0.7", "bu\u0301n"),
        ), "Romanian")
        group = lex.groups["bún"]
        self.assertTrue(group.normalization_collision)
        self.assertFalse(group.translation_collision)
        self.assertEqual(group.collision, "repeated_equivalent")

    def test_strict_severe_conflict_boundary(self):
        lex = parse_translation(translation(
            ("one", "0.10", "x"), ("two", "0.35", "x"), ("three", "0.351", "y"), ("four", "0.10", "y"),
        ), "Romanian")
        self.assertEqual(lex.groups["x"].normalized_range, Decimal("0.50"))
        self.assertEqual(lex.groups["x"].raw_mean, Decimal("0.225"))
        self.assertEqual(lex.groups["y"].collision, "severe_conflict")
        self.assertIsNone(lex.groups["y"].raw_mean)

    def test_normalized_values_and_invalid_lexical_scores(self):
        self.assertEqual([normalize_score(Decimal(x)) for x in ("0", "0.5", "1")], [-1, 0, 1])
        for score in ("NaN", "Infinity", "-0.01", "1.01", "other"):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "invalid valence"):
                parse_translation(translation(("x", score, "y")), "Romanian")


class LookupTests(unittest.TestCase):
    def setUp(self):
        self.lexicon = parse_translation(translation(
            ("good", "0.9", "bun"), ("bad", "0.2", "bune"), ("neutral", "0.5", "nimic"),
            ("sense one", "0.8", "mare"), ("sense two", "0.2", "mare"),
        ), "Romanian")

    def test_surface_match_and_distinct_lemma_diagnostic(self):
        result = annotate([word("bune", "bun")], self.lexicon)[0]
        self.assertEqual(result.matches["VAL-1"].value, Decimal("-0.6"))
        self.assertEqual(result.matches["VAL-2"].value, Decimal("-0.6"))
        self.assertEqual(result.matches["VAL-2B"].value, Decimal("0.8"))
        diagnostic = compare_methods([result], True)
        self.assertEqual((diagnostic["opposite_sign"], diagnostic["mean_absolute_difference"]), (1, 1.4))

    def test_fallback_only_for_absent_surface(self):
        first, second = annotate([word("altfel", "bun"), word("mare", "bun")], self.lexicon)
        self.assertEqual(first.matches["VAL-1"].status, "unmatched")
        self.assertEqual(first.matches["VAL-2"].status, "lemma_match")
        self.assertEqual(second.matches["VAL-2"].status, "ambiguous_collision")
        self.assertIsNone(second.matches["VAL-2"].value)
        self.assertEqual(second.matches["VAL-2B"].status, "lemma_match")

    def test_neutral_missing_and_excluded_words_are_distinct(self):
        results = annotate([word("nimic", ""), word("absent", ""), word("bun", "bun", "PUNCT"),
                            word("bun", "bun", "X"), word("bun", "bun", "SYM")], self.lexicon)
        self.assertEqual(results[0].matches["VAL-2"].value, 0)
        self.assertIsNone(results[1].matches["VAL-2"].value)
        self.assertEqual([item.matches["VAL-2"].status for item in results[2:]], ["excluded_word"] * 3)

    def test_vietnamese_identity_lemma_including_internal_spaces(self):
        lex = parse_translation(translation(("queen", "0.62", "hoàng hậu"), language="Vietnamese"), "Vietnamese")
        results = annotate([word("Hoàng hậu", "Hoàng hậu"), word("Alice nhận", "Alice nhận")], lex)
        measures = compare_methods(results, True)
        self.assertEqual(measures["normalized_form_differences"], 0)
        self.assertEqual(measures["lookup_outcome_differences"], 0)
        self.assertEqual(summarize("VAL-2", results, True)["lemma_fallback_matches"], 0)

    def test_coverage_counts_types_by_any_success_and_keeps_propn_and_aux(self):
        results = annotate([word("buni", "bun"), word("buni", ""), word("bun", "bun", "PROPN"),
                            word("bun", "bun", "AUX"), word("bun", "bun", "PUNCT")], self.lexicon)
        metrics = summarize("VAL-2", results, True)
        self.assertEqual((metrics["eligible_words"], metrics["scored_tokens"], metrics["surface_types"]), (4, 3, 2))
        self.assertEqual(metrics["token_coverage"], 0.75)
        self.assertEqual(metrics["surface_type_coverage"], 1)
        self.assertEqual(metrics["lemma_types"], 1)
        self.assertEqual(metrics["missing_lemma_tokens"], 1)
        self.assertEqual(metrics["content_coverage"], 2 / 3)
        self.assertEqual(metrics["content_without_propn_coverage"], 0.5)
        categories = {r["upos"]: r for r in pos_coverage("VAL-2", results, True)}
        self.assertEqual(categories["AUX"]["scored_tokens"], 1)
        self.assertIsNone(categories["PUNCT"]["coverage"])

    def test_unavailable_resource_has_no_observed_coverage(self):
        results = annotate([word("bun", "bun")], None)
        self.assertEqual(results[0].matches["VAL-2"].status, "unavailable_resource")
        self.assertIsNone(summarize("VAL-2", results, False)["token_coverage"])


class SnapshotTests(unittest.TestCase):
    def read_rows(self, path: Path) -> list[dict]:
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_stable_output_associations_and_incomplete_language_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            write_fixture(source)
            loaded = load_snapshot(source)
            self.assertIn("fr", loaded.errors)
            data = loaded.languages["ro"]
            original = data.words[0]
            row = word_exports(annotate(data.words, None), data)[0]
            self.assertEqual((row["language"], row["word_id"], row["sentence_id"], row["token_id"]),
                             ("ro", "0", original["sentence_id"], original["token_id"]))
            self.assertEqual(json.loads(row["source_row_ids"]), [5])
            self.assertEqual((row["start"], row["end"]), ("1.1", "1.9"))

    def test_duplicate_word_and_dangling_link_reject_only_affected_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            write_fixture(source, ("ro", "fr", "es"))
            words = self.read_rows(source / "linguistic_words.csv")
            write_csv(source / "linguistic_words.csv", [*words, words[0]], list(WORD_FIELDS))
            links = self.read_rows(source / "word_source_links.csv")
            links[1]["source_row_id"] = "999"
            write_csv(source / "word_source_links.csv", links, list(LINK_FIELDS))
            loaded = load_snapshot(source)
            self.assertEqual(set(loaded.languages), {"es"})
            self.assertIn("duplicate word_id", loaded.errors["ro"])
            self.assertIn("dangling", loaded.errors["fr"])

    def test_offline_missing_resource_report_and_no_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fixture(root / "phase1")
            args = parse_args(["--languages", "ro", "--phase1-dir", str(root / "phase1"), "--offline"])
            with patch("study_i_valence.lexicon.urlopen") as network:
                self.assertEqual(run(args, root / "analysis"), 1)
                network.assert_not_called()
            name = root / "analysis" / args.run_name / "valence_run_manifest.json"
            self.assertEqual(json.loads(name.read_text())["languages"]["ro"]["execution_status"], "resource_unavailable")
            word_detail = root / "analysis" / ".local" / args.run_name / "lexical_valence.csv"
            self.assertEqual(self.read_rows(word_detail)[0]["fallback_status"], "unavailable_resource")

    def test_manual_resource_validation_and_other_language_runs_when_one_file_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fixture(root / "phase1", ("ro", "fr"))
            resource = root / "official-layout"
            (resource / "OneFilePerLanguage").mkdir(parents=True)
            (resource / "README.txt").write_text(
                "Version: 1\nAutomatic translations from English to 108 languages was last updated: August 2022\n",
                encoding="utf-8",
            )
            (resource / "OneFilePerLanguage/Romanian-NRC-VAD-Lexicon.txt").write_bytes(
                translation(("good", "0.9", "bun"))
            )
            args = parse_args(["--languages", "ro", "fr", "--phase1-dir", str(root / "phase1"),
                               "--resource", str(resource), "--offline"])
            self.assertEqual(run(args, root / "analysis"), 1)
            manifest = json.loads((root / "analysis" / args.run_name / "valence_run_manifest.json").read_text())
            self.assertEqual(manifest["languages"]["ro"]["execution_status"], "executed")
            self.assertEqual(manifest["languages"]["fr"]["execution_status"], "resource_unavailable")
            self.assertEqual(acquire(root / "unused.zip", resource, True), resource)
            with self.assertRaisesRegex(FileNotFoundError, "Supplied"):
                acquire(root / "unused.zip", root / "absent", True)


class IntegrationTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("STUDY_I_VALENCE_INTEGRATION") == "1", "requires local NRC v1 archive")
    def test_official_archive_and_vietnamese_annotation(self):
        archive = Path(os.environ.get("STUDY_I_VALENCE_RESOURCE", OUTPUT / ".local" / ARCHIVE_NAME))
        self.assertEqual(digest(archive), OFFICIAL_SHA256)
        with open_resource(archive) as resource:
            self.assertTrue(set(LANGUAGE_NAMES.values()) <= set(resource.available))
            self.assertEqual(len(resource.available), 108)
            vietnamese = resource.translation("vi")
        self.assertEqual(vietnamese.inventory["entries"], 19_971)
        result = annotate([word("hoàng hậu", "hoàng hậu", language="vi")], vietnamese)[0]
        self.assertIsNotNone(result.matches["VAL-1"].value)
        self.assertEqual(result.matches["VAL-1"].value, result.matches["VAL-2B"].value)
