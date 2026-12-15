"""Synthetic encoding invariants and opt-in reproduction on trusted local data."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from demo import demo_utils as demo
from study_i_brain import reports
from study_i_brain.design import BLOCKS, design, inner_splits, outer_split, response_indices
from study_i_brain.engine import cache_key, fold_records, measures, validate_predictions
from study_i_brain.inputs import (
    LANGUAGES, LAYERS, Inputs, Responses, load, raw_alignment, token_alignment, validate_embeddings, validate_responses,
)
from study_i_brain.solvers import ALPHAS, estimator_defaults, faithful_fit, feature_scaling, ridge_grid
from study_i_pos.__main__ import digest


def fixture() -> Inputs:
    """Make independent, nonconstant response and embedding streams."""
    rng = np.random.default_rng(42)
    responses, original, missing = {}, {}, {}
    for language in ("ro", "fr", "es"):
        x = rng.normal(size=(130, 6))
        y = np.stack([x[:, 0] + rng.normal(size=130), x[:, 1] + rng.normal(size=130)])
        responses[language] = Responses((9, 3), y)
        original[language] = {4: x.copy()}
        x[7] = np.nan
        missing[language] = {4: x}
    return Inputs(responses, original, missing, {})


class InventoryTests(unittest.TestCase):
    def test_response_order_and_validation(self) -> None:
        y = np.arange(130, dtype=float)
        data = {"Romanian": {9: {"all": y}, 3: {"all": y[::-1]}}, "Other": {}}
        self.assertEqual(validate_responses(data, ("ro",))["ro"].participant_ids, (9, 3))
        with self.assertRaises(ValueError):
            validate_responses(data, ("fr",))
        for values in (y[:-1], np.ones(130), np.r_[y[:-1], np.nan]):
            with self.assertRaises(ValueError):
                validate_responses({"Romanian": {9: {"all": y}, 3: {"all": values}}}, ("ro",))

    def test_embedding_shapes_and_row_token_alignment(self) -> None:
        valid = {layer: np.zeros((3, 5), np.float32) for layer in LAYERS}
        validate_embeddings(valid, 3, 5)
        with self.assertRaises(ValueError):
            validate_embeddings(valid | {4: np.full((3, 5), np.nan)}, 3, 5)
        with self.assertRaises(ValueError):
            validate_embeddings({0: valid[0]}, 3, 5)
        self.assertEqual(token_alignment(["mot…", "exemple"], "fr"), ["mot...", "exemple"])
        with self.assertRaises(ValueError):
            token_alignment(["a b", ""], "ro")  # Equal total lengths fail the per-row check.

    def test_alignment_and_empty_rows(self) -> None:
        x = np.arange(24, dtype=np.float32).reshape(6, 4)
        bins = np.array([0, 0, 1, 25, 129, 129])
        raw = raw_alignment(x, bins)
        self.assertTrue(np.isnan(raw[2]).all())
        np.testing.assert_array_equal(raw[0], x[:2].mean(axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            np.testing.assert_array_equal(demo.imputate_na(raw), demo.embed_words(x, bins))
        with self.assertRaises(ValueError):
            raw_alignment(x, np.array([-1, 0, 1, 25, 129, 129]))

    def test_tolerance_is_strict_and_tr_keys_are_unique(self) -> None:
        self.assertTrue(reports.compare_tolerance(.004, 0)["within_tolerance"])
        self.assertFalse(reports.compare_tolerance(.005, 0)["within_tolerance"])
        rows = [{"language": "ro", "shift": 0, "participant_slot": p, "tr_index": tr,
                 "outer_fold": tr // 13, "fit_id": str(tr // 13), "predicted_standardized": 1., "predicted_raw": 2.}
                for p in (0, 1) for tr in range(130)]
        validate_predictions(rows, ("ro",), (0,), "ACROSS")
        repeated = rows[:-1] + [rows[-2]]
        with self.assertRaises(ValueError):
            validate_predictions(repeated, ("ro",), (0,), "ACROSS")
        rows[-1]["predicted_raw"] += 1
        with self.assertRaises(ValueError):
            validate_predictions(rows, ("ro",), (0,), "ACROSS")

    def test_input_hash_binding_preserves_local_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trusted.fixture"
            path.write_bytes(b"frozen")
            before = path.read_bytes()
            one = cache_key({"input": digest(path), "layer": 4})
            two = cache_key({"input": digest(path), "layer": 6})
            self.assertNotEqual(one, two)
            self.assertEqual(before, path.read_bytes())


class SplitAndFitTests(unittest.TestCase):
    def test_outer_blocks_and_original_control_procedures(self) -> None:
        for k in range(10):
            a, b = outer_split(k)
            self.assertEqual((len(a), len(b)), (117, 13))
            np.testing.assert_array_equal(b, np.arange(13 * k, 13 * (k + 1)))
            self.assertFalse(np.intersect1d(a, b).size)
        a, b = outer_split(1)
        np.testing.assert_array_equal(response_indices(b, 26, True), b)
        self.assertNotEqual(response_indices(a, 26, True).tolist(), response_indices(a, 26, False).tolist())
        self.assertFalse(np.intersect1d(response_indices(b, 26, False), b).size)

    def test_within_participant_and_across_language_isolation(self) -> None:
        inputs = fixture()
        languages = tuple(inputs.responses)
        first = design(inputs, "WITHIN", "ro", languages, 4, 2, (0,), True)
        np.testing.assert_array_equal(first.y_train[:, 0], inputs.responses["ro"].values[0, first.train_trs])
        np.testing.assert_array_equal(first.test_target_raw[:, 0], inputs.responses["ro"].values[1, first.test_trs])
        self.assertEqual(first.targets[0], (0, 0, 1))
        across = design(inputs, "ACROSS", "ro", languages, 4, 2, (0,), True)
        self.assertEqual(across.train_languages, ("fr", "es"))
        self.assertEqual(len(across.x_train), 2 * 2 * 117)
        self.assertFalse(np.any(across.groups == 2))
        np.testing.assert_array_equal(across.x_train[:234], across.x_train[234:])
        self.assertEqual(across.targets, ((0, 0, 0), (0, 0, 1)))
        for fit, valid in inner_splits(across.groups):
            self.assertFalse(np.intersect1d(across.groups[fit], across.groups[valid]).size)
            self.assertFalse(np.intersect1d(fit % 234, valid % 234).size)  # paired participants' stimulus rows
        self.assertEqual([len(valid) for _, valid in inner_splits(first.groups)], [26, 26, 26, 26, 13])

    def test_training_only_imputation_and_scaling(self) -> None:
        x = np.array([[1., 5.], [3, np.nan], [5., 7.]])
        test = np.array([[np.nan, 60.], [200., np.nan]])
        a, b, provenance = feature_scaling(x, test)
        _, c, new = feature_scaling(x, test * -2)
        np.testing.assert_allclose(a.mean(axis=0), [0, 0])
        self.assertEqual(b[0, 0], 0.)
        self.assertEqual(b[1, 1], 0.)
        self.assertGreater(b[1, 0], 100)
        self.assertEqual(c[0, 0], 0.)
        self.assertEqual(provenance, new)

    def test_strict_alpha_and_prediction_ignore_heldout_targets(self) -> None:
        data = fixture()
        languages = tuple(data.responses)
        a, _ = fold_records(data, "BRAIN-01B", "ACROSS", "ro", languages, 4, (0,), 0, "numpy")
        ro = data.responses["ro"]
        data.responses["ro"] = Responses(ro.participant_ids, ro.values * 10 + 91)
        b, _ = fold_records(data, "BRAIN-01B", "ACROSS", "ro", languages, 4, (0,), 0, "numpy")
        self.assertEqual(len(a), 26)
        for old, new in zip(a, b, strict=True):
            self.assertEqual(old["selected_alpha"], new["selected_alpha"])
            self.assertEqual(old["predicted_raw"], new["predicted_raw"])
            self.assertNotEqual(old["original_observed_response"], new["original_observed_response"])

    def test_numeric_ridge_matches_direct_solution(self) -> None:
        rng = np.random.default_rng(2718)
        for rows, dims in ((12, 4), (5, 11)):
            x, y, test = rng.normal(size=(rows, dims)), rng.normal(size=(rows, 2)), rng.normal(size=(3, dims))
            grid = ridge_grid(x, y, test)
            for index in (0, 4, 9):
                expected = Ridge(alpha=ALPHAS[index], fit_intercept=False, solver="cholesky").fit(x, y).predict(test)
                np.testing.assert_allclose(grid[index], expected, atol=1e-10, rtol=0)

    def test_batched_himalaya_matches_two_unmodified_demo_fits(self) -> None:
        demo.set_backend("numpy")
        rng = np.random.default_rng(137)
        for rows, dims in ((24, 6), (19, 27)):
            a, b = rng.normal(size=(rows, dims)), rng.normal(size=(4, dims))
            y = rng.normal(size=(rows, 2))
            combined = faithful_fit(a, y, b, "numpy")
            sx = StandardScaler()
            x, te = sx.fit_transform(a), sx.transform(b)
            for column in range(2):
                expected = demo._fit_predict(x, StandardScaler().fit_transform(y[:, column, None])[:, 0], te)
                np.testing.assert_allclose(combined.prediction[:, column], expected, atol=1e-9, rtol=0)
        self.assertEqual(estimator_defaults()["KernelRidgeCV"]["cv"], 5)
        self.assertEqual(estimator_defaults()["RidgeCV"]["solver"], "svd")

    def test_raw_recovery_and_concatenated_pearson(self) -> None:
        data = fixture()
        results, fits = fold_records(data, "BRAIN-01B", "WITHIN", "ro", tuple(data.responses), 4, (0,), 0, "numpy")
        matched = {r["fit_id"]: r for r in fits}
        for row in results:
            fit = matched[row["fit_id"]]
            self.assertAlmostEqual(row["predicted_raw"], row["predicted_standardized"] * fit["target_training_scale"]
                                   + fit["target_training_mean"])
        a, b = [0, 1, 2, 3], [0, 1, 10, 11]
        rows = [{"observed_standardized": x, "predicted_standardized": y, "scoring_target_raw": x,
                 "predicted_raw": 2 * y + 1} for x, y in zip(a, b, strict=True)]
        self.assertAlmostEqual(measures(rows)["pearson"], np.corrcoef(a, b)[0, 1])
        self.assertLess(measures(rows)["pearson"], 1.)  # Both disjoint two-TR block correlations are 1.


@unittest.skipUnless(os.getenv("STUDY_I_BRAIN_INTEGRATION") == "1", "requires trusted local embeddings and response artifacts")
class RealReducedEncoding(unittest.TestCase):
    def test_within_and_across_configs_keep_every_oof_tr(self) -> None:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=2):
            data = load()
            languages = ("ro", "fr")
            for experiment, condition in (("BRAIN-01A", "WITHIN"), ("BRAIN-01B", "ACROSS")):
                rows = []
                for lang in languages:
                    for fold in range(10):
                        pred, _ = fold_records(data, experiment, condition, lang, languages, 4, (0,), fold, "numpy")
                        rows.extend(pred)
                validate_predictions(rows, languages, (0,), condition)
            self.assertEqual(data.inventory["participant_tr_observations"], 3120)
            self.assertEqual(data.inventory["empty_language_trs"], 35)
            self.assertEqual(tuple(data.responses), LANGUAGES)
