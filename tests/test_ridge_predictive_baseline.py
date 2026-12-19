import csv
import json
import math
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.cluster_predictive_baselines import _features, run_cluster_baselines
from src.ridge_predictive_baseline import (
    RidgeBaselineError,
    _matrix,
    _pooled_metrics,
    run_ridge_baseline,
)
from src.walk_forward import generate_folds, load_inputs
from tests import test_cluster_predictive_baselines as cluster_tests


class RidgePredictiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = cluster_tests.ClusterPredictiveTests(methodName="runTest")
        cls.fixture.validation_end = 900
        cls.fixture.fold_count = 5
        cls.fixture.setUp()
        f = cls.fixture
        run_cluster_baselines(
            f.manifest, f.baseline, f.output, f.canonical,
            f.boundaries, f.training, f.validation,
        )
        inputs, _, _ = load_inputs(f.canonical, f.boundaries, f.training, f.validation)
        cls.folds = list(generate_folds(
            inputs.candles, inputs.training, inputs.validation,
            inputs.train_end, inputs.validation_end, (1, 6, 24), 5,
        ))
        cls.windows = {w.window_id: w for w in inputs.training + inputs.validation}

    @classmethod
    def tearDownClass(cls):
        cls.fixture.tearDown()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name) / "ridge"

    def tearDown(self):
        self.temporary.cleanup()

    def run_pipeline(self, cluster=None, baseline=None):
        f = self.fixture
        return run_ridge_baseline(
            f.manifest, baseline or f.baseline, cluster or f.output, self.output,
            f.canonical, f.boundaries, f.training, f.validation,
        )

    def test_training_scope_configuration_cohort_metrics_and_reproducibility(self):
        scalers, fits, model_predictions = [], [], []
        original_scale, original_fit, original_predict = StandardScaler.fit, Ridge.fit, Ridge.predict

        def capture_scale(model, matrix, *args, **kwargs):
            scalers.append(matrix.copy())
            return original_scale(model, matrix, *args, **kwargs)

        def capture_fit(model, matrix, labels, *args, **kwargs):
            fits.append((model.get_params(), matrix.copy(), labels.copy()))
            return original_fit(model, matrix, labels, *args, **kwargs)

        def capture_predict(model, matrix, *args, **kwargs):
            prediction = original_predict(model, matrix, *args, **kwargs)
            model_predictions.extend(prediction.tolist())
            return prediction

        with patch.object(StandardScaler, "fit", capture_scale), \
             patch.object(Ridge, "fit", capture_fit), patch.object(Ridge, "predict", capture_predict):
            result = self.run_pipeline()
        self.assertEqual(len(fits), 15)
        self.assertEqual(result["metadata"]["models_fitted"], 15)
        self.assertEqual({(fold.fold_id, fold.horizon) for fold in self.folds},
                         {(f"fold_{i:02}", h) for i in range(1, 6) for h in (1, 6, 24)})
        with (self.output / "ridge_predictions.csv").open(newline="", encoding="utf-8") as file:
            predictions = list(csv.DictReader(file))
        self.assertEqual([float(row["ridge_return_prediction"]) for row in predictions],
                         model_predictions)
        accepted = json.loads((self.fixture.baseline / "baseline_metrics.json").read_text(
            encoding="utf-8"
        ))["folds"]
        cursor = 0
        for fold, scaler_data, (params, fit_data, labels), metric, base_metric in zip(
            self.folds, scalers, fits, result["folds"], accepted
        ):
            expected, _ = _features(
                self.fixture.canonical, [self.windows[s.window_id] for s in fold.training]
            )
            train = np.stack([expected[s.window_id] for s in fold.training])
            np.testing.assert_array_equal(scaler_data, train)
            np.testing.assert_allclose(fit_data, StandardScaler().fit_transform(train))
            np.testing.assert_array_equal(labels, [s.target_return for s in fold.training])
            self.assertEqual((params["alpha"], params["fit_intercept"], params["solver"]),
                             (1.0, True, "svd"))
            self.assertEqual(train.dtype, np.float64)
            group = predictions[cursor:cursor + len(fold.evaluation)]
            cursor += len(group)
            self.assertEqual([r["window_id"] for r in group],
                             [s.window_id for s in fold.evaluation])
            self.assertEqual([float(r["actual_return"]) for r in group],
                             [s.target_return for s in fold.evaluation])
            errors = [float(r["ridge_return_prediction"]) - float(r["actual_return"])
                      for r in group]
            observed = metric["return_metrics"]["ridge"]
            self.assertAlmostEqual(observed["mae"], sum(map(abs, errors)) / len(errors))
            self.assertAlmostEqual(observed["rmse"], math.sqrt(sum(x*x for x in errors) / len(errors)))
            nonzero = [(float(r["actual_return"]), float(r["ridge_return_prediction"]))
                       for r in group if float(r["actual_return"]) != 0]
            self.assertEqual(observed["directional_accuracy"],
                             sum(a * p > 0 for a, p in nonzero) / len(nonzero) if nonzero else None)
            self.assertTrue(all(s.target_row < fold.cutoff for s in fold.training))
            for name in ("historical_mean", "zero_return"):
                self.assertEqual(metric["return_metrics"][name],
                                 base_metric["return_metrics"][name])
        self.assertEqual(cursor, len(predictions))
        saved = json.loads((self.output / "ridge_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, result)
        report = (self.output / "ridge_report.md").read_text(encoding="utf-8")
        for horizon, group in [(None, result["pooled"]["overall"])] + [
            (row["horizon"], row) for row in result["pooled"]["by_horizon"]
        ]:
            samples = [row for row in predictions
                       if horizon is None or int(row["horizon"]) == horizon]
            for name, column in (
                ("ridge", "ridge_return_prediction"),
                ("historical_mean", "historical_mean_return_prediction"),
                ("zero_return", "zero_return_prediction"),
            ):
                actual = [float(row["actual_return"]) for row in samples]
                predicted = [float(row[column]) for row in samples]
                errors = [p - a for a, p in zip(actual, predicted)]
                eligible = [(a, p) for a, p in zip(actual, predicted) if a != 0]
                observed = group["return_metrics"][name]
                self.assertAlmostEqual(observed["mae"], math.fsum(map(abs, errors)) / len(errors))
                self.assertAlmostEqual(observed["rmse"],
                                       math.sqrt(math.fsum(e * e for e in errors) / len(errors)))
                self.assertEqual(observed["directional_sample_count"], len(eligible))
                self.assertEqual(observed["directional_accuracy"],
                                 sum(a * p > 0 for a, p in eligible) / len(eligible)
                                 if eligible else None)
            metrics = group["return_metrics"]
            values = [metrics[name][key]
                      for key in ("mae", "rmse", "directional_accuracy")
                      for name in ("ridge", "historical_mean", "zero_return")]
            formatted = ["n/a" if value is None else f"{value:.6f}" for value in values]
            label = "Overall" if horizon is None else str(horizon)
            self.assertIn(f"| {label} | {len(samples)} | "
                          f"{metrics['ridge']['directional_sample_count']} | "
                          + " | ".join(formatted) + " |", report)
        original = {p.name: p.read_bytes() for p in self.output.iterdir()}
        self.run_pipeline()
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.output.iterdir()})

    def test_pooling_weights_errors_and_excludes_zero_realised_returns(self):
        def row(actual, ridge, mean, zero=0):
            return {
                "horizon": 1, "actual_return": actual,
                "ridge_return_prediction": ridge,
                "historical_mean_return_prediction": mean,
                "zero_return_prediction": zero,
            }

        samples = [row(1, 2, 0), row(0, 0, 1), row(-1, 0, -2), row(-1, -4, 0)]
        metrics = _pooled_metrics(samples)["overall"]["return_metrics"]
        self.assertEqual(metrics["ridge"]["mae"], 5 / 4)
        self.assertEqual(metrics["ridge"]["rmse"], math.sqrt(11 / 4))
        self.assertNotAlmostEqual(metrics["ridge"]["rmse"],
                                  (math.sqrt(1 / 2) + math.sqrt(10 / 2)) / 2)
        self.assertEqual(metrics["ridge"]["directional_accuracy"], 2 / 3)
        self.assertEqual(metrics["ridge"]["directional_sample_count"], 3)
        self.assertEqual(metrics["historical_mean"]["mae"], 1)
        self.assertEqual(metrics["historical_mean"]["rmse"], 1)
        self.assertEqual(metrics["historical_mean"]["directional_accuracy"], 1 / 3)
        self.assertEqual(metrics["zero_return"]["mae"], 3 / 4)
        self.assertEqual(metrics["zero_return"]["rmse"], math.sqrt(3 / 4))
        self.assertEqual(metrics["zero_return"]["directional_accuracy"], 0)
        all_zero = _pooled_metrics([row(0, 0, 0)])["overall"]["return_metrics"]
        self.assertIsNone(all_zero["ridge"]["directional_accuracy"])

    def test_comparison_rejects_reordering_outcomes_counts_and_fold_horizon(self):
        for column, value in (("window_id", "wrong"), ("actual_return", "123"),
                              ("fold_id", "wrong"), ("horizon", "24")):
            with self.subTest(column=column):
                copy = Path(self.temporary.name) / column
                shutil.copytree(self.fixture.output, copy)
                path = copy / "cluster_predictions.csv"
                with path.open(newline="", encoding="utf-8") as file:
                    reader = csv.DictReader(file)
                    rows, fields = list(reader), reader.fieldnames
                rows[0][column] = value
                with path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaisesRegex(ValueError, "match ordered"):
                    self.run_pipeline(copy)
        copy = Path(self.temporary.name) / "count"
        shutil.copytree(self.fixture.output, copy)
        path = copy / "cluster_metrics.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["folds"][0]["evaluation_count"] += 1
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(RidgeBaselineError, "cohort mismatch"):
            self.run_pipeline(copy)
        baseline = Path(self.temporary.name) / "baseline"
        shutil.copytree(self.fixture.baseline, baseline)
        path = baseline / "baseline_predictions.csv"
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            rows, fields = list(reader), reader.fieldnames
        rows[0], rows[1] = rows[1], rows[0]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "match ordered"):
            self.run_pipeline(baseline=baseline)

    def test_missing_malformed_and_nonfinite_features_fail(self):
        sample = self.folds[0].training[0]
        for features in ({}, {sample.window_id: np.ones(239)},
                         {sample.window_id: np.full(240, np.nan)},
                         {sample.window_id: np.full(240, np.inf)}):
            with self.subTest(features=features):
                with self.assertRaisesRegex(RidgeBaselineError, "features"):
                    _matrix(features, (sample,))

    def test_nonfinite_coefficients_and_predictions_fail(self):
        original_fit = Ridge.fit

        def bad_fit(model, *args, **kwargs):
            original_fit(model, *args, **kwargs)
            model.coef_[0] = np.inf
            return model

        with patch.object(Ridge, "fit", bad_fit):
            with self.assertRaisesRegex(RidgeBaselineError, "coefficients"):
                self.run_pipeline()
        with patch.object(Ridge, "predict", return_value=np.full(len(self.folds[0].evaluation), np.nan)):
            with self.assertRaisesRegex(RidgeBaselineError, "predictions"):
                self.run_pipeline()

    def test_extreme_returns_preserved_and_cutoff_enforced(self):
        fold = self.folds[0]
        extreme_train = replace(fold.training[0], target_return=1000000.0)
        extreme_eval = replace(fold.evaluation[0], target_return=-999999.0)
        changed = replace(fold, training=(extreme_train,) + fold.training[1:],
                          evaluation=(extreme_eval,) + fold.evaluation[1:])
        rows = {(changed.fold_id, changed.horizon, s.window_id): {
            "zero_return_prediction": "0", "historical_mean_return_prediction": "0"
        } for s in changed.evaluation}
        f = self.fixture
        _, hashes, source_hash = load_inputs(f.canonical, f.boundaries, f.training, f.validation)
        validation = ([changed], hashes, source_hash, 1, (changed.horizon,))
        original_fit = Ridge.fit
        seen = []

        def capture(model, matrix, labels, *args, **kwargs):
            seen.extend(labels)
            return original_fit(model, matrix, labels, *args, **kwargs)

        with patch("src.ridge_predictive_baseline._validate_manifest", return_value=validation), \
             patch("src.ridge_predictive_baseline._validate_comparison", return_value=rows), \
             patch.object(Ridge, "fit", capture):
            result = self.run_pipeline()
        self.assertEqual(seen[0], 1000000.0)
        self.assertGreater(result["folds"][0]["return_metrics"]["ridge"]["mae"], 1000)
        with (self.output / "ridge_predictions.csv").open(newline="", encoding="utf-8") as file:
            self.assertEqual(float(next(csv.DictReader(file))["actual_return"]), -999999.0)
        invalid = replace(changed, training=(replace(extreme_train, target_row=fold.cutoff),))
        with patch("src.ridge_predictive_baseline._validate_manifest",
                   return_value=([invalid], hashes, source_hash, 1, (1,))), \
             patch("src.ridge_predictive_baseline._validate_comparison", return_value=rows):
            with self.assertRaisesRegex(RidgeBaselineError, "leakage"):
                self.run_pipeline()

    def test_test_rows_are_not_parsed(self):
        # Fixture's canonical file ends with a deliberately malformed TEST record.
        result = self.run_pipeline()
        self.assertFalse(result["metadata"]["test_features_accessed"])
        self.assertFalse(result["metadata"]["test_outcomes_accessed"])


if __name__ == "__main__":
    unittest.main()
