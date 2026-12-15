"""Synthetic VAL-3 validation tests and an opt-in real publisher supplement check."""

import os
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from study_i_valence.lexicon import parse_translation
from study_i_valence.validation import evaluate, fixed_snapshot, metrics, references
from study_i_valence.validation.__main__ import LOCAL


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.spec = replace(references.SPECS["stadthagen2017"], expected_rows=4)

    def test_scales_and_direction(self):
        self.assertEqual(references.on_bipolar(5, 1, 9, True), 0)
        self.assertEqual(references.on_bipolar(5, 1, 5, True), 1)
        self.assertEqual(references.on_bipolar(1, 1, 7, False), 1)
        with self.assertRaises(ValueError):
            references.on_bipolar(10, 1, 9, True)

    def test_csv_shape_ambiguity_and_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.csv"
            path.write_bytes("Word,ValenceMean,ValenceSD\nÁgil,7,0.5\náGIL,6,0.8\nfin,5,1\nNA,,\n".encode("cp1252"))
            native = references.parse(self.spec, path)
        self.assertEqual(native.row_count, 4)
        self.assertEqual(native.missing, 1)
        self.assertEqual(native.resolve("ágil"), ("ambiguous", None))
        self.assertEqual(native.resolve("fin")[1].value, 0)
        self.assertEqual(native.resolve("agil"), ("absent", None))

    def test_senses_and_pos_are_not_overwritten(self):
        rating = references.Rating("t", 5, 0, "NOUN", "sense 1")
        for other in (replace(rating, sense="sense 2"), replace(rating, pos="VERB"), replace(rating, raw=6)):
            self.assertEqual(references.Reference({"t": [rating, other]}, 2, 0).resolve("t")[0], "ambiguous")
        self.assertEqual(references.Reference({"t": [rating, rating]}, 2, 0).resolve("t")[1], rating)

    def test_invalid_score_rejected_and_missing_distinct(self):
        self.assertIsNone(references.numeric("NA"))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            references.numeric("inf")
        with self.assertRaisesRegex(ValueError, "row 2"):
            references.from_rows(self.spec, [("x", "10", "0")], ("Word", "ValenceMean", "ValenceSD"))

    def test_offline_failure_never_downloads(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(references, "urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                references.acquire(self.spec, Path(directory), None, True)
            network.assert_not_called()


class MetricsTests(unittest.TestCase):
    def test_token_weighting_and_unique_key_predictions(self):
        data = [metrics.Pair("a", 1, 1, "a"), metrics.Pair("a", 1, 1, "a"),
                metrics.Pair("a", 0, 1, "lemma"), metrics.Pair("b", 1, 0, "b")]
        self.assertEqual(metrics.measure(data)["mae"], 0.5)
        distinct = metrics.measure(metrics.unique_pairs(data))
        self.assertEqual((distinct["pairs"], distinct["multiple_predictions_keys"], distinct["mae"]), (2, 1, 0.75))

    def test_constant_neutral_error_and_insufficient_overlap(self):
        result = metrics.measure([metrics.Pair("a", 0, -0.5), metrics.Pair("b", 0, 0.5), metrics.Pair("c", 0, 0)])
        self.assertIsNone(result["spearman"])
        self.assertIsNone(result["pearson"])
        self.assertAlmostEqual(result["neutral_mae"], 1 / 3)
        self.assertEqual(result["rmse"], result["neutral_rmse"])
        decision = evaluate.criteria(0.7, result)
        self.assertIn("insufficient_overlap", decision["statuses"])
        self.assertIsNone(decision["spearman_pass"])

    def test_bootstrap_seed_is_reproducible_with_valid_intervals(self):
        data = [metrics.Pair(str(i), i / 10, (i - 1) / 10) for i in range(10)]
        one = metrics.measure(data, 7, 2000)
        self.assertEqual(one, metrics.measure(data, 7, 2000))
        self.assertEqual(one["bootstrap_resamples"], 2000)
        self.assertAlmostEqual(one["spearman_ci_low"], 1)
        self.assertAlmostEqual(one["mae_ci_high"], 0.1)

    def test_methods_compared_only_on_common_reference_keys(self):
        data = {"VAL-1": [metrics.Pair("a", 0, 1), metrics.Pair("b", 0, 0)],
                "VAL-2": [metrics.Pair("a", 1, 1), metrics.Pair("b", 1, 0), metrics.Pair("c", 1, -1)],
                "VAL-2B": [metrics.Pair("a", 1, 1), metrics.Pair("c", 1, -1)]}
        common, deltas = metrics.method_overlaps(data, 42, 0)
        three = [r for r in common if r["method_set"] == "VAL-1 / VAL-2 / VAL-2B"]
        self.assertEqual([r["pairs"] for r in three], [1, 1, 1])
        self.assertEqual(deltas[0]["right_minus_left_mae"], 0)


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.nrc = parse_translation(
            b"English Word\tValence\tArousal\tDominance\tRomanian Word\n"
            b"a\t0.6\t0.5\t0.5\tsurface\nb\t0.8\t0.5\t0.5\tlemma\n"
            b"c\t0.4\t0.5\t0.5\tsevere\nd\t0.7\t0.5\t0.5\tsevere\n", "Romanian"
        )
        self.native = references.Reference({
            "surface": [references.Rating("surface", 2, -0.5)],
            "lemma": [references.Rating("lemma", 5, 0.8)],
            "severe": [references.Rating("severe", 2, -0.5)],
        }, 3, 0)

    def test_collision_sensitivity_retains_mean_and_changes_coverage(self):
        primary, counts = evaluate.resource_pairs(self.native, self.nrc, Decimal("0.50"))
        widened, _ = evaluate.resource_pairs(self.native, self.nrc, Decimal("0.75"))
        self.assertEqual((counts["overlapping_keys"], counts["nrc_abstained_keys"], len(primary)), (3, 1, 2))
        self.assertAlmostEqual(next(p.predicted for p in widened if p.key == "severe"), 0.1)
        self.assertEqual(widened, evaluate.resource_pairs(self.native, self.nrc, None)[0])

    def test_surface_and_lemma_references_are_distinct(self):
        row = {"word_id": "1", "upos": "VERB", "normalized_surface": "surface", "normalized_lemma": "lemma",
               "fallback_matched_form": "lemma", "fallback_lookup_method": "lemma"}
        views, _ = evaluate.study_pairs([row], self.native, self.nrc, "VAL-2", Decimal("0.50"))
        self.assertEqual(views["assigned_form"][0].reference, 0.8)
        self.assertEqual(views["common_surface"][0].reference, -0.5)
        self.assertEqual(views["indirect_lemma"], [])
        row["normalized_surface"] = "absent"
        views, _ = evaluate.study_pairs([row], self.native, self.nrc, "VAL-2", Decimal("0.50"))
        self.assertEqual(views["common_surface"], [])
        self.assertEqual(views["indirect_lemma"][0].reference, 0.8)

    def test_differing_snapshot_scores_and_duplicate_ids_rejected(self):
        original = {"language": "es", "word_id": "1", "fallback_normalized_valence": "0.5"}
        fixed_snapshot.verify_rows([original], [original])
        with self.assertRaisesRegex(ValueError, "differs for word"):
            fixed_snapshot.verify_rows([original | {"fallback_normalized_valence": "0.6"}], [original])
        with self.assertRaisesRegex(ValueError, "uniqueness"):
            fixed_snapshot.verify_rows([original, original], [original])
        with self.assertRaisesRegex(ValueError, "annotation configuration"):
            fixed_snapshot.validate_parameters({"parameters": {"severe_normalized_range_above": 0.75}})

    def test_paired_fallback_requires_the_same_tokens_and_one_native_lemma(self):
        lemma = [metrics.Pair("l", 0.6, 0.8, "l", "1", via="lemma"),
                 metrics.Pair("other", 0, 0, "other", "2", via="lemma")]
        direct = [metrics.Pair("surface", 0.6, -0.5, "l", "1", via="lemma")]
        a, b, mixed = evaluate.paired_fallback_references({"assigned_form": lemma, "common_surface": direct})
        self.assertEqual((len(a), len(b), mixed), (1, 1, 0))
        self.assertAlmostEqual(metrics.paired_delta(a, b, 42, 0)["right_minus_left_mae"], 0.9)
        direct.append(metrics.Pair("surface", 0, -0.5, "other", "2", via="lemma"))
        self.assertEqual(evaluate.paired_fallback_references({"assigned_form": lemma, "common_surface": direct}), ([], [], 1))


class IntegrationTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("STUDY_I_VAL3_INTEGRATION") == "1", "requires local reference data")
    def test_publisher_file(self):
        spec = references.SPECS["fan2014"]
        path = references.acquire(spec, LOCAL / "resources", None, True)
        native = references.parse(spec, path)
        self.assertEqual(native.row_count, 1031)
        self.assertGreater(native.resolve("joie")[1].value, native.resolve("douleur")[1].value)
