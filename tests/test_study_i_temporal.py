"""Synthetic timing and conservation checks for TR-01."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from study_i_pos.__main__ import digest
from study_i_valence.contextual.data import Sentence
from study_i_temporal.__main__ import conservation
from study_i_temporal.diagnostics import paired
from study_i_temporal.features import (
    Segment, aggregate, duration_values, event_values, interval, lexical_features, pos_features,
    selection, sentence_audit, sentence_contribution, source_features,
)
from study_i_temporal.grid import alignment_audit, event_bin, event_bins, span_blocks, union_duration
from study_i_temporal.inputs import METHODS, ROOT, Frozen, Score, load_lexical, verify_word_timing


def word(word_id: str, tag: str, start: str = "0", end: str = "2", *, split: bool = False,
         merged: bool = False) -> dict:
    """Make an assigned synthetic UD record with only the fields used by aggregation."""
    return {"word_id": word_id, "upos": tag, "start": start, "end": end, "source_row_ids": ["0"],
            "sentence_id": "0", "split": split, "merged": merged, "approximate_timing": str(split or merged),
            "mapping_status": "mapped", "is_mwt": str(split)}


def sentence(language: str, identifier: int, start: float, end: float) -> Sentence:
    """Make a synthetic sentence independent of real transcriptions."""
    return Sentence(language, identifier, "sample", 0, 6, (0,), start, end, 2, 1, "mapped", False,
                    True, False, False, "source_row_boundaries")


class GridTests(unittest.TestCase):
    def test_exact_upstream_boundary_behavior(self) -> None:
        audit = alignment_audit(ROOT / "fit_encoding.py", [0.01, 2., 4., 26., 28., 258., 260.])
        self.assertEqual(audit["full_boundary_examples"][26], 12)
        self.assertIsNone(audit["split_boundary_examples"][26])
        self.assertEqual(audit["split_boundary_examples"][258], 129)
        self.assertEqual(audit["source_offsets_verified"], 7)
        self.assertEqual(audit["additional_shift_tr"], 0)

    def test_closed_right_edges_and_invalid_offsets(self) -> None:
        np.testing.assert_array_equal(event_bins([0, 2, 4, 258, 260]), [-1, 0, 1, 128, 129])
        np.testing.assert_array_equal(event_bins([-1, 260.1, np.nan, np.inf, -np.inf]), [-1] * 5)
        self.assertEqual(event_bin(None), -1)
        self.assertEqual(event_bin(2.00001), 1)
        self.assertEqual(interval({"start": "3", "end": "2"})[2], "invalid_interval")
        self.assertEqual(interval({"start": "-1", "end": "2"})[2], "invalid_interval")
        self.assertEqual(interval({"start": "0", "end": "261"})[2], "invalid_interval")
        self.assertEqual(interval({"start": "", "end": "2"})[2], "missing_time")

    def test_interval_union_prevents_inflated_coverage(self) -> None:
        spans = [(0, 1.5), (.5, 2), (2, 3)]
        self.assertEqual(union_duration(spans, 0, 2), 2)
        values = source_features([{"start": "0", "end": "1.5", "raw_text": "a b"},
                                  {"start": "0.5", "end": "2", "raw_text": "c"}], spans, 0, 2)
        self.assertEqual(values["source_rate"], 1)
        self.assertEqual(values["source_duration_sum_s"], 3)
        self.assertEqual(values["source_timestamp_coverage"], 1)
        self.assertEqual(values["source_overlap_excess_s"], 1)
        self.assertEqual(values["source_chars_total"], 4)
        self.assertEqual(values["source_nonspace_chars_total"], 3)


class PosAndLexicalTests(unittest.TestCase):
    def test_pos_count_and_proportion_conservation(self) -> None:
        rows = [word(str(i), tag, split=i == 0, merged=i == 1)
                for i, tag in enumerate(["AUX", "VERB", "PROPN", "PUNCT", "SYM", "X", ""])]
        result = pos_features(rows)
        self.assertEqual(result["ud_word_count"], 7)
        self.assertEqual(result["lexical_count"], 3)
        self.assertEqual(result["content_count"], 2)
        self.assertEqual(result["unknown_upos_count"], 2)
        self.assertEqual(result["AUX_proportion"], 1 / 3)
        self.assertEqual(result["function_proportion"], 1 / 3)
        self.assertEqual(result["approximate_timing_count"], 2)
        self.assertIsNone(pos_features([word("0", "PUNCT")])["AUX_proportion"])

    def test_split_and_merged_timing(self) -> None:
        sources = {"0": {"start": "0.5", "end": "2"}, "1": {"start": "2.2", "end": "4"}}
        split = word("0", "AUX", ".5", "2", split=True)
        merged = word("1", "NOUN", ".5", "4", merged=True)
        verify_word_timing(split, sources, [{"source_row_id": "0", "relationship": "one_row_to_many_words"}])
        links = [{"source_row_id": i, "relationship": "many_rows_to_one_word"} for i in ("0", "1")]
        verify_word_timing(merged, sources, links)
        self.assertEqual(event_bin(float(split["end"])), 0)
        self.assertEqual(event_bin(float(merged["end"])), 1)
        with self.assertRaises(ValueError):
            verify_word_timing(merged | {"end": "3"}, sources, links)

    def test_lexical_genuine_neutral_and_missing(self) -> None:
        rows = [word("0", "VERB"), word("1", "NOUN"), word("2", "AUX"), word("3", "X")]
        scores = {("ro", "0"): Score(.5, "surface_match"), ("ro", "1"): Score(-.5, "lemma_match"),
                  ("ro", "2"): Score(None, "ambiguous_collision")}
        result = lexical_features("ro", rows, scores)
        self.assertEqual(result["val2_lex_mean"], 0)
        self.assertEqual(result["val2_lex_mean_absolute"], .5)
        self.assertEqual(result["val2_lex_scored_word_ids"], ["0", "1"])
        self.assertEqual(result["val2_lex_severe_conflict"], 1)
        self.assertEqual(result["val2_content_coverage"], 1)
        absent = lexical_features("fr", rows, scores)
        self.assertIsNone(absent["val2_lex_mean"])
        self.assertIsNone(absent["val2_lex_sum"])
        self.assertEqual(absent["val2_lex_other_unavailable"], 3)
        self.assertFalse(absent["val2_lex_no_eligible_words"])
        empty = lexical_features("ro", [], scores)
        self.assertIsNone(empty["val2_lex_mean"])
        self.assertIsNone(empty["val2_lex_coverage"])
        self.assertEqual(empty["val2_lex_sum"], 0)

    def test_frozen_hash_rejects_changes_without_rewriting(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lexical.csv"
            path.write_bytes(b"fixture")
            before = path.read_bytes()
            checksum = digest(path)
            with self.assertRaises(ValueError):
                load_lexical(path, "unrelated_hash", {})
            self.assertEqual(digest(path), checksum)
            self.assertEqual(path.read_bytes(), before)


class ContextTests(unittest.TestCase):
    def test_multiple_events_and_missing_score_events(self) -> None:
        a = Segment("ro", 0, 0, 1.5, 2, False)
        b = Segment("ro", 1, 1, 2, 2, False)
        self.assertEqual(selection([a, b], 0, "sentence_end"), [a, b])
        result = event_values([(a, Score(-.2, "ok")), (b, Score(.2, "ok"))], 2, False)
        self.assertEqual((result["event_count"], result["mean"], result["sum"]), (2, 0, 0))
        missing = event_values([(b, Score(None, "translation_unavailable"))], 2, False)
        self.assertIsNone(missing["sum"])
        self.assertEqual(missing["coverage"], 0)
        self.assertEqual(event_values([], 2, False)["sum"], 0)
        self.assertIsNone(event_values([], 2, False)["mean"])

    def test_duration_raw_and_union_weighting(self) -> None:
        a = Segment("ro", 0, 0, 1.5, 1, False)
        b = Segment("ro", 1, 1, 2, 1, False)
        c = Segment("ro", 2, 1, 2, 2, False)
        row = duration_values([(a, Score(1, "ok")), (b, Score(-1, "ok")),
                               (c, Score(None, "unavailable"))], 0, 2)
        self.assertAlmostEqual(row["mean"], .2)
        self.assertAlmostEqual(row["exposure_score"], .25)
        self.assertEqual(row["overlap_sum_s"], 3.5)
        self.assertEqual(row["missing_overlap_sum_s"], 1)
        self.assertEqual(row["occupied_union_s"], 2)
        self.assertEqual(row["coverage"], 1)
        only_missing = duration_values([(c, Score(None, "unavailable"))], 0, 2)
        self.assertIsNone(only_missing["exposure_score"])
        self.assertEqual(only_missing["missing_only_union_s"], 1)

    def test_trailing_boundaries_age_and_future_flags(self) -> None:
        a = Segment("ro", 0, 17, 18, 2, False)
        b = Segment("ro", 1, 24, 26, 2, False)
        c = Segment("ro", 2, 27, 28, 2, False)
        d = Segment("ro", 3, 27, 28.1, 2, False)
        picked = selection([a, b, c, d], 13, "trailing_window")
        self.assertEqual(picked, [b, c])  # (18, 28]
        result = event_values([(b, Score(1., "ok")), (c, Score(None, "unavailable"))], 28, True)
        self.assertEqual(result["latest_valid_age_s"], 2)
        scores = {method: {} for method in METHODS}
        base = sentence_contribution(b, 13, "trailing_window", scores)
        self.assertTrue(base["source_earlier_block"])
        self.assertFalse(base["uses_future_sentence_content"])
        self.assertTrue(sentence_contribution(d, 13, "duration_overlap", scores)["uses_future_sentence_content"])

    def test_fold_and_long_span_sensitivity(self) -> None:
        a = Segment("ro", 0, 0, 30, 2, False)
        b = Segment("ro", 1, 25, 56, 6, True)
        self.assertEqual(span_blocks(25, 52), (0, 1))
        self.assertEqual(b.source_blocks, (0, 1, 2))
        summary, _ = sentence_audit([a, b], ("ro",))
        self.assertEqual(summary[0]["crosses_blocks"], 2)
        self.assertEqual(summary[0]["over_30_s"], 1)
        self.assertEqual(summary[0]["potential_final_fragments"], 1)
        self.assertEqual(paired(np.array([1., np.nan, 3.]), np.array([3., 1., 9.]))[0], 2)

    def test_full_fixture_keys_word_and_score_conservation(self) -> None:
        source = {"source_row_id": "0", "start": "0", "end": "2", "raw_text": "sample"}
        langs = ("ro", "fr")
        frozen = Frozen(dict.fromkeys(langs, [source]), dict.fromkeys(langs, [word("0", "NOUN")]),
                        [sentence("ro", 0, 0, 2), sentence("fr", 0, 0, 31)],
                        {("ro", "0"): Score(0, "surface_match")},
                        {method: {("ro", "0"): Score(0., "ok"), ("fr", "0"): Score(None, "failure")} for method in METHODS},
                        {language: {"language": language} for language in langs}, {})
        tables, detail, _ = aggregate(frozen, langs)
        report = conservation(tables, detail, frozen, langs)
        self.assertEqual(report["tr_records_per_representation"], 260)
        self.assertEqual(report["sources_assigned"], 2)
        self.assertEqual(report["words_assigned"], 2)
        self.assertEqual(report["val2_scored_assigned"], 1)
        self.assertEqual(report["sentence_events"]["val5"], {"events": 2, "valid": 1, "unavailable": 1})
        self.assertEqual(sum(r["val4_event_count"] for r in tables["sentence_end_exclude_over_30_s"]), 1)
        self.assertEqual(tables["sentence_end"][0]["val4_mean"], 0.)
        self.assertIsNone(tables["sentence_end"][145]["val4_mean"])
