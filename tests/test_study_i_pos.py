"""Model-free alignment tests and an opt-in CPU test with cached French checkpoints."""

import os
import tempfile
import unittest
from pathlib import Path

from study_i_pos.__main__ import OUTPUT, RESOURCE_VERSION, model_configuration, resource_index, run_stanza
from study_i_pos.alignment import (
    ParserToken, ParserWord, SourceRow, align_tokens, load_transcript, reconstruct,
    source_alignment, summarize,
)


def source_rows(*surfaces: str) -> list[SourceRow]:
    """Make timed rows for small alignment fixtures."""
    return [SourceRow("ro", i, surface, i + 0.1, i + 0.8, True) for i, surface in enumerate(surfaces)]


def token(surface: str, start: int | None, end: int | None, upos: str = "NOUN") -> ParserToken:
    """Make a token whose single word has the same surface."""
    return ParserToken(0, surface, start, end, [ParserWord(surface, surface.lower(), upos)])


class TranscriptTests(unittest.TestCase):
    def load(self, csv_text: str):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ro.csv"
            path.write_text(csv_text, encoding="utf-8")
            return load_transcript(path, "ro")

    def test_cutoff_keeps_source_id_and_order(self):
        transcript = self.load("text,start,end\nUn,0,1\nExclus,259,260.01\nExact,259,260\n")
        self.assertEqual([row.source_row_id for row in transcript.rows], [0, 1, 2])
        self.assertEqual([row.in_scanned_window for row in transcript.rows], [True, False, True])
        self.assertEqual(reconstruct(transcript.rows), "Un Exact")
        self.assertEqual([row.char_start for row in transcript.rows], [0, None, 3])
        self.assertEqual({issue.issue for issue in transcript.issues}, {"outside_window", "overlap", "timestamp_order"})
        self.assertEqual({issue.severity for issue in transcript.issues}, {"info", "warning"})

    def test_required_columns_and_empty_data(self):
        self.assertEqual(self.load("text,start\nword,2\n").issues[0].issue, "missing_columns")
        empty = self.load("text,start,end\n")
        self.assertEqual(reconstruct(empty.rows), "")
        self.assertEqual(empty.issues, [])

    def test_missing_empty_and_invalid_timestamps_are_reported(self):
        transcript = self.load("text,start,end\n,NaN,Inf\n   ,-1,1\nReversed,4,3\nGap,xx,2\n")
        issue_rows = {(issue.source_row_id, issue.issue) for issue in transcript.issues}
        self.assertTrue({
            (0, "missing_text"), (0, "invalid_timestamp"), (1, "empty_text"), (1, "negative_timestamp"),
            (2, "reversed_interval"), (3, "invalid_timestamp"), (3, "timestamp_order"),
        }.issubset(issue_rows))
        self.assertIsNone(transcript.rows[0].in_scanned_window)
        self.assertEqual(len(transcript.checksum), 64)

    def test_blank_record_keeps_its_id(self):
        transcript = self.load("text,start,end\nUn,0,1\n\nDoi,1,2\n")
        self.assertEqual([row.source_row_id for row in transcript.rows], [0, 1, 2])
        self.assertIn("malformed_record", {issue.issue for issue in transcript.issues})

    def test_overlap_with_nested_intervals_but_not_touching_intervals(self):
        transcript = self.load("text,start,end\nA,0,5\nB,1,2\nC,2,3\nD,5,6\n")
        pairs = {(issue.related_source_row_id, issue.source_row_id)
                 for issue in transcript.issues if issue.issue == "overlap"}
        self.assertEqual(pairs, {(0, 1), (0, 2)})


class AlignmentTests(unittest.TestCase):
    def align(self, rows: list[SourceRow], tokens: list[ParserToken]):
        return align_tokens("ro", reconstruct(rows), rows, tokens, "fixture")

    def test_reconstruction_preserves_punctuation_case_and_unicode(self):
        rows = source_rows(" «Café,»", "Tăiați-i!", "a\u0301", "🕰")
        text = reconstruct(rows)
        self.assertEqual(text, " «Café,» Tăiați-i! a\u0301 🕰")
        for row in rows:
            self.assertEqual(text[row.char_start:row.char_end], row.raw_text)

    def test_one_to_one_uses_offsets_even_when_tokens_are_out_of_order(self):
        rows = source_rows("Șapte", "unu")
        words, links = self.align(rows, [token("unu", 6, 9), token("Șapte", 0, 5)])
        self.assertEqual([link.source_row_id for link in links], [1, 0])
        self.assertEqual([link.relationship for link in links], ["one_to_one"] * 2)
        self.assertEqual((words[0].start, words[0].end), (1.1, 1.8))
        self.assertIs(words[0].approximate_timing, False)

    def test_punctuation_and_split_words_share_the_source_interval(self):
        rows = source_rows("față!")
        words, links = self.align(rows, [token("față", 0, 4), token("!", 4, 5, "PUNCT")])
        self.assertEqual([link.relationship for link in links], ["one_row_to_many_words"] * 2)
        self.assertEqual([(word.start, word.end) for word in words], [(0.1, 0.8)] * 2)
        self.assertTrue(all(word.approximate_timing for word in words))
        self.assertEqual(source_alignment(rows, words, links), {0: "mapped"})

    def test_merged_word_uses_full_range_even_for_unexpected_timing_order(self):
        rows = source_rows("hoàng", "hậu")
        rows[0].start, rows[0].end = 3.0, 5.0
        words, links = self.align(rows, [token("hoàng hậu", 0, 9)])
        self.assertEqual([link.relationship for link in links], ["many_rows_to_one_word"] * 2)
        self.assertEqual((words[0].start, words[0].end), (1.1, 5.0))
        self.assertIs(words[0].approximate_timing, True)

    def test_mwt_expansions_keep_parent_offsets_and_separate_ids(self):
        rows = source_rows("du")
        mwt = ParserToken(0, "du", 0, 2, [ParserWord("de", "de", "ADP"), ParserWord("le", "le", "DET")])
        words, links = self.align(rows, [mwt])
        self.assertEqual([word.surface for word in words], ["de", "le"])
        self.assertEqual([word.word_id for word in words], [0, 1])
        self.assertEqual([link.source_row_id for link in links], [0, 0])
        self.assertTrue(all(word.is_mwt and (word.char_start, word.char_end) == (0, 2) for word in words))

    def test_merged_word_and_punctuation_can_share_one_row(self):
        rows = source_rows("hoàng", "hậu,")
        words, links = self.align(rows, [token("hoàng hậu", 0, 9), token(",", 9, 10, "PUNCT")])
        self.assertEqual([link.relationship for link in links], [
            "many_rows_to_one_word", "many_to_many", "one_row_to_many_words",
        ])
        self.assertEqual(source_alignment(rows, words, links), {0: "mapped", 1: "mapped"})

    def test_ambiguous_unmapped_and_partial_cases_are_explicit(self):
        rows = source_rows("abc", "def", "ghi!")
        words, links = self.align(rows, [
            token("abc", 0, 3), token("bc", 1, 3), token("DEF", 4, 7),
            token(" ", 7, 8), token("outside", 99, 106), token("unknown", None, None), token("ghi", 8, 11),
        ])
        self.assertEqual([word.mapping_status for word in words],
                         ["ambiguous"] * 3 + ["unmapped"] * 3 + ["mapped"])
        self.assertEqual([link.relationship for link in links], ["ambiguous_candidate"] * 3 + ["one_to_one"])
        self.assertTrue(all(word.start is None for word in words[:-1]))
        self.assertEqual(source_alignment(rows, words, links), {0: "unmapped", 1: "unmapped", 2: "partial"})


class SummaryTests(unittest.TestCase):
    def test_lexical_denominator_preserves_aux_and_excludes_punctuation_symbol_and_unknown(self):
        tags = ["NOUN", "VERB", "AUX", "NUM", "PUNCT", "SYM", "X", "missing"]
        rows = source_rows(*"a b c d ! $ x z".split())
        text = reconstruct(rows)
        words, links = align_tokens("ro", text, rows, [
            token(row.raw_text, row.char_start, row.char_end, tag) for row, tag in zip(rows, tags, strict=True)
        ], "fixture")
        words[-1].upos = None
        summary = summarize("ro", rows, words, links)
        self.assertEqual(summary["source_row_coverage"], 1.0)
        self.assertEqual(summary["lexical_words"], 4)
        self.assertEqual(summary["content_word_proportion"], 0.5)
        self.assertEqual(summary["VERB_proportion"], 0.25)
        self.assertEqual(summary["AUX_proportion"], 0.25)
        self.assertEqual(summary["PUNCT_proportion"], 0.125)
        self.assertEqual(summary["SYM_proportion"], 0.125)
        self.assertEqual(summary["unknown_or_unresolved"], 2)

    def test_empty_inference_and_unavailable_inference_are_distinct(self):
        empty = summarize("ro", [], [], [])
        self.assertIsNone(empty["source_row_coverage"])
        self.assertIsNone(empty["NOUN_proportion"])
        self.assertEqual(empty["NOUN_count"], 0)
        self.assertEqual(summarize("ro", source_rows("a"), [], [])["unmapped_rows"], 1)
        missing = summarize("ro", source_rows("a"), None, [])
        self.assertEqual(missing["eligible_rows"], 1)
        self.assertIsNone(missing["unmapped_rows"])
        self.assertIsNone(missing["linguistic_words"])


class StanzaIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("STUDY_I_POS_INTEGRATION") == "1", "requires cached French Stanza weights")
    def test_french_native_tokenization_and_mwt(self):
        model_dir = Path(os.environ.get("STUDY_I_POS_MODEL_DIR", OUTPUT / ".cache" / "models" / RESOURCE_VERSION))
        resources = resource_index(model_dir, offline=True)
        processors, checkpoints = model_configuration(resources, "fr")
        packages = [(entry["processor"], entry["package"]) for entry in checkpoints]
        self.assertEqual(packages, sorted(packages))
        model = {
            "model_language": "fr", "processors": processors, "checkpoints": checkpoints,
            "device": "cpu", "threads": 2, "seed": 42,
        }
        rows = source_rows("Il", "boit", "du", "lait.")
        text = reconstruct(rows)
        tokens = run_stanza(text, model_dir, model, offline=True, resources=resources)
        words, links = align_tokens("fr", text, rows, tokens, "integration")
        self.assertEqual(source_alignment(rows, words, links), dict.fromkeys(range(4), "mapped"))
        self.assertEqual([word.surface for word in words if word.is_mwt], ["de", "le"])
        self.assertEqual([word.upos for word in words if word.surface == "."], ["PUNCT"])
