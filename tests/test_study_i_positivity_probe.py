"""Synthetic VAL-7 regression tests and an opt-in pinned-encoder smoke test."""

from copy import deepcopy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from study_i_common.configs import POSITIVITY
from study_i_valence.contextual.data import Sentence
from study_i_valence.positivity_probe import embeddings, inputs, regression, split
from study_i_valence.positivity_probe.__main__ import DEVELOPMENT_MAE_ATOL, freeze_selection, verify_encoder, verify_selection


class ReviewSelectionTests(unittest.TestCase):
    def setUp(self):
        self.frozen = json.loads((POSITIVITY / "selected_configurations.json").read_bytes())

    def test_historical_small_mae_difference_is_recorded(self):
        observed = deepcopy(self.frozen)
        observed["selected"][-1]["mean_validation_mae"] += DEVELOPMENT_MAE_ATOL / 2
        outcome = verify_selection(observed, self.frozen, historical=True)
        self.assertAlmostEqual(outcome["mean_validation_mae"]["VAL-7E"]["difference"], DEVELOPMENT_MAE_ATOL / 2)

    def test_new_execution_accepts_finite_mae_with_same_settings(self):
        observed = deepcopy(self.frozen)
        observed["selected"][-1]["mean_validation_mae"] += .001
        outcome = verify_selection(observed, self.frozen, historical=False)
        self.assertIsNone(outcome["historical_absolute_tolerance"])
        with self.assertRaisesRegex(ValueError, "historical development MAE"):
            verify_selection(observed, self.frozen, historical=True)

    def test_scientific_choices_and_model_identity_are_exact(self):
        for field, altered in (("layer", 12), ("alpha", 10)):
            for historical in (True, False):
                with self.subTest(field=field, historical=historical):
                    observed = deepcopy(self.frozen)
                    observed["selected"][-1][field] = altered
                    with self.assertRaisesRegex(ValueError, "scientific settings"):
                        verify_selection(observed, self.frozen, historical=historical)
        checkpoint = embeddings.MODELS["VAL-7D"]
        provenance = {"model": checkpoint.model, "revision": checkpoint.revision,
                      "artifact_sha256": {"model.safetensors": checkpoint.weight_sha256}}
        verify_encoder(provenance, checkpoint)
        with self.assertRaisesRegex(ValueError, "encoder identity"):
            verify_encoder(provenance | {"revision": "changed"}, checkpoint)


class FrozenSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = ["A particularly unusual training sentence!"] * 2 + [
            "A particularly unusual training sentence." ,
            "A particularly unusual training sentences.",
            "Rabbits wait quietly among the flowers.", "An airplane took off yesterday.",
            "Motion was visible in the darkness.", "What did you bring for dinner?",
            "Her suitcase had a broken wheel.", "Several musicians tuned their instruments.",
            "I rode downhill in heavy rain.", "They never saw such an astonishing sight.",
            "The meeting actually starts at dawn.", "Unrelated vocabulary helps this example.",
            "Stop trying to move the shelf.", "We need fresh apples today.",
        ]

    def test_grouped_split_and_development_folds(self) -> None:
        rows, pairs = split.generate(self.texts)
        self.assertEqual((rows, pairs), split.generate(self.texts))
        self.assertEqual(len({rows[i]["group_id"] for i in range(4)}), 1)
        self.assertTrue(any(not row["normalized_exact"] for row in pairs))
        self.assertEqual({row["fold"] for row in rows if row["partition"] == "development"}, set(range(5)))
        for pair in pairs:
            left, right = rows[pair["left_id"]], rows[pair["right_id"]]
            self.assertEqual((left["partition"], left["fold"]), (right["partition"], right["fold"]))
        self.assertTrue(all(row["fold"] is None for row in rows if row["partition"] == "test"))

    def test_frozen_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(split.freeze(root, self.texts, "original"), split.freeze(root, self.texts, "original"))
            with self.assertRaises(ValueError):
                split.freeze(root, self.texts, "changed")
            path = root / "benchmark_split.csv"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                split.freeze(root, self.texts, "original")

    def test_config_cannot_be_changed_after_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selected.json"
            first = freeze_selection(path, {"layer": 4})
            self.assertEqual(first, freeze_selection(path, {"layer": 4}))
            with self.assertRaises(ValueError):
                freeze_selection(path, {"layer": 8})
            self.assertEqual(first, freeze_selection(path, {"layer": 4}))


class RegressionTests(unittest.TestCase):
    def test_training_only_tfidf_and_negation(self) -> None:
        train = ["I am not happy today", "I am happy", "It is not cold"]
        pipe = regression.estimator("VAL-7B", 1).fit(train, [2, 6, 4])
        tfidf = pipe.named_steps["tfidfvectorizer"]
        before = tfidf.idf_.copy()
        pipe.predict(["a heldouttoken is not happy"])
        self.assertNotIn("heldouttoken", tfidf.vocabulary_)
        self.assertIn("not happy", tfidf.vocabulary_)
        self.assertIn("i", tfidf.vocabulary_)
        np.testing.assert_array_equal(before, tfidf.idf_)
        self.assertAlmostEqual(before[tfidf.vocabulary_["not"]], 1 + np.log(4 / 3))

    def test_mean_and_affine_calibration(self) -> None:
        dummy = regression.estimator("VAL-7A").fit(np.zeros((3, 1)), [1, 2, 6])
        np.testing.assert_array_equal(dummy.predict([[1], [3]]), [3, 3])
        affine = regression.estimator("VAL-7C").fit([[-1], [0], [1]], [1, 3, 5])
        np.testing.assert_allclose(affine.predict([[.5], [2]]), [4, 7])
        self.assertEqual(affine.intercept_, 3)
        self.assertEqual(inputs.proxy({"status": "ok", "p_positive": ".5", "p_negative": ".25",
                                       "p_neutral": ".25", "sentiment_proxy": ".25"}), .25)

    def test_clip_constant_and_undefined(self) -> None:
        np.testing.assert_array_equal(regression.clip(np.array([0, 3, 8])), [1, 3, 7])
        actual = np.array([3, 4, 5])
        self.assertIsNone(regression.metrics(actual, np.array([4, 4, 4]))["spearman"])
        self.assertIsNone(regression.metrics(np.ones(3), actual)["r2"])
        # A's correlation is suppressed even for pooled OOF means that differ by fold.
        self.assertIsNone(regression.metrics(actual, actual, constant_method=True)["pearson"])

    def test_common_denominator_and_group_resampling(self) -> None:
        y = np.array([3., 4., 5., 6., 7.])
        groups = np.array([0, 0, 1, 2, 3])
        pred = dict.fromkeys(regression.METHODS, y.copy())
        pred["VAL-7E"] = np.array([3., 4., 5., 6., np.nan])
        draws = regression.group_draws(groups, draws=20)
        for a, b in zip(draws, regression.group_draws(groups, draws=20), strict=True):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(int((a == 0).sum()), int((a == 1).sum()))
        with patch.object(regression, "group_draws", return_value=draws[:0] + [np.arange(4)] * 10):
            scores, pairs, shared = regression.held_out(y, pred, groups)
        self.assertEqual(shared.tolist(), [True, True, True, True, False])
        self.assertTrue(all(row["n"] == 4 for row in scores + pairs))


class EmbeddingAndJoinTests(unittest.TestCase):
    def test_masked_mean_and_layer_indexing(self) -> None:
        import torch

        h = torch.tensor([[[100., 100.], [1., 2.], [3., 4.], [100., 0.]]])
        result = embeddings.masked_mean(h, torch.tensor([[1, 1, 1, 0]]), torch.tensor([[1, 0, 0, 0]]))
        torch.testing.assert_close(result, torch.tensor([[2., 3.]]))
        self.assertEqual(embeddings.layer_indices(12), (4, 8, 12))
        features = {"VAL-7D": np.stack([np.full((2, 1), i) for i in (4, 8, 12)], axis=1)}
        np.testing.assert_array_equal(regression.feature(features, "VAL-7D", 8), [[8], [8]])
        with self.assertRaises(ValueError):
            embeddings.layer_indices(11)

    def test_cache_key_invalidation(self) -> None:
        config = {"revision": "old", "artifact_sha256": {"tokenizer": "1"}, "layers": [4, 8, 12],
                  "pooling": "mean", "implementation_sha256": "abc"}
        first = embeddings.cache_key(["a", "b"], config)
        self.assertEqual(first, embeddings.cache_key(["a", "b"], dict(reversed(list(config.items())))))
        for rows, settings in [(["b", "a"], config), (["a ", "b"], config),
                               (["a", "b"], config | {"revision": "new"}),
                               (["a", "b"], config | {"artifact_sha256": {"tokenizer": "2"}}),
                               (["a", "b"], config | {"layers": [4, 8]}),
                               (["a", "b"], config | {"implementation_sha256": "def"})]:
            self.assertNotEqual(first, embeddings.cache_key(rows, settings))

    def test_offline_snapshot_and_weight_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch("huggingface_hub.snapshot_download") as download:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                embeddings.snapshot(root, embeddings.MODELS["VAL-7D"], True)
            directory = root / "synthetic"
            directory.mkdir()
            import hashlib

            checkpoint = embeddings.Checkpoint("example/synthetic", "rev", "MIT", hashlib.sha256(b"stub").hexdigest(),
                                               "vocab.txt")
            for name in checkpoint.files:
                (directory / name).write_bytes(b"stub")
            self.assertEqual(embeddings.snapshot(root, checkpoint, True)[0], directory)
            (directory / "model.safetensors").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                embeddings.snapshot(root, checkpoint, True)
            download.assert_not_called()

    def test_stable_sentence_join(self) -> None:
        sentences = [Sentence(lang, 1, text, 0, len(text), (1,), 1.0, 2.0, 1, 1, "mapped", True,
                              False, True, False, "source_row_boundaries")
                     for lang, text in [("ro", "Salut"), ("fr", "Bonjour")]]
        old = [{"language": s.language, "sentence_id": str(s.sentence_id), "text": s.text, "start": "1.0",
                "end": "2.0", "char_start": "0", "char_end": str(s.char_end), "potential_truncation": "True"}
               for s in reversed(sentences)]
        self.assertEqual(inputs.sentence_keys(sentences, old), [("ro", "1"), ("fr", "1")])
        with self.assertRaises(ValueError):
            inputs.sentence_keys(sentences, old + old[:1])
        old[0]["text"] += "!"
        with self.assertRaises(ValueError):
            inputs.sentence_keys(sentences, old)

    @unittest.skipUnless(os.getenv("STUDY_I_POSITIVITY_INTEGRATION") == "1", "requires pinned local model snapshots")
    def test_real_encoders_are_frozen_and_replay_offline(self) -> None:
        import torch

        torch.set_num_threads(2)
        texts = ["We are happy.", "Ea nu este fericită.", "ocean " * 600, ""]
        for method, checkpoint in embeddings.MODELS.items():
            with self.subTest(method=method):
                fresh = embeddings.extract(texts, checkpoint, inputs.LOCAL, offline=True, batch=2, force=True)
                cached = embeddings.extract(texts, checkpoint, inputs.LOCAL, offline=True, batch=2)
                self.assertEqual(fresh.vectors.shape, (4, 3, 768))
                np.testing.assert_array_equal(fresh.vectors, cached.vectors)
                self.assertEqual(list(fresh.status), ["ok", "ok", "overlength", "no_content_tokens"])
                self.assertEqual(fresh.provenance["parameter_sha256_before"], fresh.provenance["parameter_sha256_after"])
                self.assertFalse(np.array_equal(fresh.vectors[0, 0], fresh.vectors[0, 1]))
