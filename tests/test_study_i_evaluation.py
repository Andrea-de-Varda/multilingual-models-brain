"""Synthetic evaluation checks and opt-in frozen-resource integration."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from study_i_evaluation import external, pos, statistics, translation
from study_i_evaluation.frozen import Frozen, MODEL_DIR, contextual_assets, frozen_partition
from study_i_evaluation.robustness import direction_ok, similarity
from study_i_pos.__main__ import digest
from study_i_valence.contextual.models import cache_key


def word(idx: int, form: str, tag: str, extra: str = "_") -> str:
    """Construct a synthetic valid UD word row."""
    head, label = (0, "root") if idx == 1 else (1, "dep")
    return f"{idx}\t{form}\t{form.lower()}\t{tag}\t_\t_\t{head}\t{label}\t_\t{extra}\n"


class ConlluTests(unittest.TestCase):
    def test_spacing_mwt_and_document_breaks(self) -> None:
        raw = ("# newdoc id = x\n# sent_id = a\n# text = Du thé!\n"
               "1-2\tDu\t_\t_\t_\t_\t_\t_\t_\t_\n"
               + word(1, "De", "ADP") + word(2, "le", "DET") + word(3, "thé", "NOUN", "SpaceAfter=No")
               + word(4, "!", "PUNCT")
               + "\n# newpar id = y\n# sent_id = b\n" + word(1, "Oui", "INTJ")
               + "\n# newdoc id = z\n" + word(1, "Salut", "INTJ") + "\n")
        rows = pos.parse(raw)
        self.assertEqual([row.text for row in rows], ["Du thé!", "Oui", "Salut"])
        self.assertFalse(rows[0].surface_fallback)
        self.assertEqual(pos.documents(rows), ["Du thé!\n\nOui", "Salut"])
        self.assertEqual(pos.space_escape(r"\s\t\n\p"), " \t\n|")
        scores, _, _ = pos.evaluate(raw, raw)
        self.assertEqual(scores["word_gold_total"], 6)
        self.assertEqual(scores["token_gold_total"], 5)
        self.assertEqual(scores["word_f1"], 1)

    def test_end_to_end_and_conditional_denominators(self) -> None:
        gold = word(1, "maybe", "ADV") + word(2, "rain", "NOUN") + "\n"
        predicted = word(1, "may", "AUX") + word(2, "be", "VERB") + word(3, "rain", "NOUN") + "\n"
        summary, tags, errors = pos.evaluate(gold, predicted)
        self.assertAlmostEqual(summary["upos_f1"], .4)
        self.assertEqual(summary["upos_aligned_accuracy"], 1)
        self.assertEqual(summary["unaligned_predictions"], 2)
        self.assertEqual(summary["unaligned_gold"], 1)
        self.assertAlmostEqual(summary["macro_f1_gold_supported"], .5)
        self.assertEqual({row["upos"] for row in tags}, {"ADV", "NOUN", "AUX", "VERB"})
        self.assertEqual(len(errors), 3)

    def test_enhanced_empty_nodes_and_compact_text_comments(self) -> None:
        token = word(1, "a b", "VERB")
        tail = "1.1\tpro\tpro\tPRON\t_\t_\t_\t_\t1:nsubj\t_\n\n"
        gold = "# text =a b\n" + token + tail
        self.assertFalse(pos.parse(gold)[0].surface_fallback)
        summary, _, _ = pos.evaluate(gold, token + "\n")
        self.assertEqual(summary["word_gold_total"], 1)
        self.assertEqual(summary["upos_f1"], 1)


class ExternalTests(unittest.TestCase):
    def test_continuous_ratings_binary_rejected(self) -> None:
        header = "ID\tTweet\tAffect Dimension\tIntensity Score\n"
        self.assertEqual(external.gold_rows(header + "a\tSome words\tvalence\t0.337\n")[0]["human_bws"], .337)
        for value in ("nan", "Positive", "2"):
            with self.assertRaises(ValueError):
                external.gold_rows(header + f"a\tSome words\tvalence\t{value}\n")
        y = np.array([[0, .5, 1]])
        signed = np.array([[-1, 0, 1]])
        self.assertEqual(external.external_score(y, signed, True)["endpoint_mae"][0], 0)
        self.assertNotIn("endpoint_mae", external.external_score(y, signed + 4, False))

    def test_overlap_identity_exact_placeholder_and_near(self) -> None:
        reference = [{"id": "1234", "text": "a different text", "split": "train", "language": "en"},
                     {"text": "What a lovely sunny day today!", "split": "val", "language": "en"},
                     {"text": "@user see that delightful blossom in the park http", "split": "train", "language": "en"}]
        gold = [{"id": "1234", "text": "changed wording"},
                {"id": "b", "text": "  WHAT a lovely sunny day today!"},
                {"id": "c", "text": "@person see that delightful blossom in the park https://example.net"},
                {"id": "d", "text": "What a lovely sunny day today!!"},
                {"id": "e", "text": "Frogs nearby croak."}]
        result = external.overlap(gold, reference)
        self.assertEqual([r["status"] for r in result], ["id_match", "normalized_text_match",
                         "placeholder_text_match", "near_duplicate_unconfirmed", "no_observed_overlap"])
        self.assertEqual([r["exclude"] for r in result], [True, True, True, False, False])


class TranslationAndMetricsTests(unittest.TestCase):
    def test_direction_cache_and_warnings(self) -> None:
        self.assertEqual(translation.direction("en", "ro"), ("eng_Latn", "ron_Latn"))
        self.assertEqual(translation.direction("no", "en"), ("nob_Latn", "eng_Latn"))
        for pair in (("be", "en"), ("en", "en")):
            with self.assertRaises(ValueError):
                translation.direction(*pair)
        a = translation.settings("en", "ro", {"revision": "stub"}, 16)
        b = translation.settings("ro", "en", {"revision": "stub"}, 16)
        self.assertNotEqual(cache_key(a, "en", "test"), cache_key(b, "en", "test"))
        self.assertEqual(translation.decode_result("Test", "en", "", 0, False)["status"], "empty")
        self.assertEqual(translation.decode_result("Test", "en", "word", 256, True)["status"], "generation_limit")
        row = translation.decode_result("Same", "fa", "Same", 3, False)
        self.assertEqual(row["status"], "ok")
        self.assertIn("unchanged", row["flags"])
        self.assertIn("target_script_mismatch", row["flags"])
        self.assertEqual(translation.collapse_flags(["a", "b"], [{"status": "ok", "translation": "X"}] * 2), [True, True])

    def test_clustered_bootstrap_and_pairwise_denominators(self) -> None:
        ids = np.array([0, 0, 1, 2, 2])
        a = next(statistics.cluster_samples(ids, draws=15))
        b = next(statistics.cluster_samples(ids, draws=15))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(all((row == 0).sum() == (row == 1).sum() for row in a))
        values = {"a": np.array([2., 3., 4.]), "b": np.array([1., np.nan, 3.])}
        english = dict.fromkeys(values, np.array([1., 2., 3.]))
        cohorts = statistics.cohorts(values, english, english["a"])
        self.assertEqual(cohorts["common"]["a"].sum(), 2)
        self.assertEqual(cohorts["available"]["a"].sum(), 3)
        mae = statistics.summarize(np.array([0, 1, 2]), [english["a"], values["a"], english["a"]],
                                    lambda y, x, e: statistics.inherited(y, x, e, 2, True), draws=20)
        self.assertEqual(mae["mae"], 1)
        self.assertEqual(mae["delta_mae"], 1)
        self.assertAlmostEqual(mae["constant_mae"], 2 / 3)
        self.assertEqual(mae["delta_spearman"], 0)

    def test_prediction_consistency_and_authored_expectations(self) -> None:
        summary = statistics.consistency(np.array([[2., 3., 4.]]), np.array([[1., 2., 3.]]))
        self.assertEqual(summary["mean_signed_shift"][0], 1)
        self.assertEqual(summary["variance_ratio"][0], 1)
        self.assertIsNone(direction_ok("descriptive", -2, "VAL-7D"))
        self.assertFalse(direction_ok("lower", 1, "VAL-4"))
        self.assertEqual(similarity("A B", "a  b"), (1., 1.))

    def test_frozen_partition_snapshot_never_regenerated(self) -> None:
        content = "benchmark_id,group_id,partition,fold\n0,0,development,0\n1,0,development,0\n2,2,test,\n"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "split.csv"
            path.write_text(content, encoding="utf-8")
            before = path.read_bytes()
            sha = digest(path)
            self.assertEqual(frozen_partition(path, sha, 2, 1)[2]["partition"], "test")
            self.assertEqual(path.read_bytes(), before)
            path.write_text(content.replace("2,2,test", "2,0,test"), encoding="utf-8")
            with self.assertRaises(ValueError):
                frozen_partition(path, sha, 2, 1)
            with self.assertRaises(ValueError):
                frozen_partition(path, digest(path), 2, 1)


@unittest.skipUnless(os.getenv("STUDY_I_EXTERNAL_EVALUATION_INTEGRATION") == "1", "requires pinned local assets")
class RealEvaluationResources(unittest.TestCase):
    def test_frozen_original_predictions_and_bidirectional_translation(self) -> None:
        import torch

        torch.set_num_threads(2)
        frozen = Frozen()
        self.assertEqual(len(frozen.test_ids), 200)
        provenance = contextual_assets(frozen, "nllb", "cpu", True)
        self.assertEqual(provenance["revision"], frozen.context["models"]["nllb"]["revision"])
        model = translation.Translator(MODEL_DIR / "nllb", "cpu")
        forward = model.translate("en", "ro", ["I am happy."])[0]
        self.assertEqual(forward["status"], "ok")
        backward = model.translate("ro", "en", [forward["translation"]])[0]
        self.assertEqual(backward["status"], "ok")
        self.assertNotEqual(forward["translation"], "I am happy.")
