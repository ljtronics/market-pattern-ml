import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.cluster import KMeans

from src.analyze_chronological_outcomes import Assignment
from src.cluster_predictive_baselines import (
    ClusterBaselineError,
    _cluster_statistics,
    _features,
    _predict,
    run_cluster_baselines,
)
from src.naive_baselines import run_baselines
from src.walk_forward import Fold, Sample, build_manifest, generate_folds, load_inputs


STEP = 14_400


class ClusterPredictiveTests(unittest.TestCase):
    validation_end = 450
    fold_count = 2

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.canonical = self.root / "canonical.csv"
        self.boundaries = self.root / "boundaries.json"
        self.training = self.root / "training.csv"
        self.validation = self.root / "validation.csv"
        self.manifest = self.root / "folds.json"
        self.baseline = self.root / "baseline"
        self.output = self.root / "cluster"
        train_end, validation_end = 150, self.validation_end
        with self.canonical.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("timestamp_open", "timestamp_close", "open", "high", "low", "close"))
            for row in range(validation_end):
                close = 100 + row * 0.1 + (row % 13) * 0.2
                writer.writerow((row * STEP, (row + 1) * STEP, close, close + 1, close - 1, close))
            writer.writerow(("malformed held-out data",))
        digest = hashlib.sha256(self.canonical.read_bytes()).hexdigest()
        source = "data/processed/bitstamp_btcusd_4h.csv"
        groups = (
            (self.training, "TRAIN", range(train_end - 59)),
            (self.validation, "VALIDATION", range(train_end, validation_end - 59)),
        )
        for path, partition, starts in groups:
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("window_id", "partition", "cluster", "source_start_row",
                                 "source_end_row_exclusive", "source_dataset_path",
                                 "source_dataset_sha256"))
                for start in starts:
                    writer.writerow((f"{digest}:4h:60:{start * STEP}", partition, 0,
                                     start, start + 60, source, digest))
        self.boundaries.write_text(json.dumps({
            "split_planner": "chronological_window_split",
            "canonical_row_count": validation_end + 1,
            "partitions": {
                "TRAIN": {"start_row": 0, "end_row_exclusive": train_end},
                "VALIDATION": {"start_row": train_end, "end_row_exclusive": validation_end},
            },
            "counts": {"train": train_end - 59, "validation": validation_end - train_end - 59},
            "provenance": {"canonical_dataset_path": source, "canonical_dataset_sha256": digest,
                           "manifest_sha256": "fixture-manifest"},
        }), encoding="utf-8")
        manifest = build_manifest(self.canonical, self.boundaries, self.training,
                                  self.validation, (1, 6, 24), self.fold_count)
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        run_baselines(self.manifest, self.baseline, self.canonical, self.boundaries,
                      self.training, self.validation)

    def tearDown(self):
        self.temporary.cleanup()

    def run_pipeline(self):
        return run_cluster_baselines(
            self.manifest, self.baseline, self.output, self.canonical,
            self.boundaries, self.training, self.validation,
        )

    def test_fit_scope_frozen_assignments_metrics_and_determinism(self):
        inputs, _, _ = load_inputs(self.canonical, self.boundaries, self.training, self.validation)
        folds = list(generate_folds(inputs.candles, inputs.training, inputs.validation,
                                    inputs.train_end, inputs.validation_end, (1, 6, 24), 2))
        fitted, evaluations, events = [], [], []
        original_fit, original_predict = KMeans.fit, KMeans.predict

        def fit(model, matrix, *args, **kwargs):
            events.append(("fit", len(fitted)))
            fitted.append(matrix.copy())
            return original_fit(model, matrix, *args, **kwargs)

        def features(path, windows):
            events.append(("features", [window.source_end_row_exclusive for window in windows]))
            return _features(path, windows)

        def predict(model, matrix, *args, **kwargs):
            before = model.cluster_centers_.copy()
            result = original_predict(model, matrix, *args, **kwargs)
            np.testing.assert_array_equal(before, model.cluster_centers_)
            evaluations.append(result.copy())
            return result

        with patch.object(KMeans, "fit", fit), patch.object(KMeans, "predict", predict), \
                patch("src.cluster_predictive_baselines._features", features):
            result = self.run_pipeline()
        self.assertEqual(len(fitted), 2)
        self.assertEqual(len(evaluations), 6)
        self.assertEqual(result["metadata"]["models_fitted"], 2)
        first_fit = next(index for index, event in enumerate(events) if event[0] == "fit")
        self.assertTrue(all(end <= 150 for kind, ends in events[:first_fit]
                            for end in ends if kind == "features"))
        for index, cutoff in enumerate((150, 300)):
            expected_windows = [window for window in inputs.training + inputs.validation
                                if window.source_end_row_exclusive <= cutoff]
            expected, _ = _features(self.canonical, expected_windows)
            np.testing.assert_array_equal(
                fitted[index], np.stack([expected[window.window_id] for window in expected_windows])
            )
        with (self.output / "cluster_predictions.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        cursor = 0
        for fold, assigned, metric in zip(folds, evaluations, result["folds"]):
            group = rows[cursor:cursor + len(fold.evaluation)]
            cursor += len(group)
            self.assertEqual([row["window_id"] for row in group],
                             [sample.window_id for sample in fold.evaluation])
            self.assertEqual([int(row["cluster"]) for row in group], list(assigned))
            actual = [float(row["actual_return"]) for row in group]
            predicted = [float(row["cluster_return_prediction"]) for row in group]
            probs = [float(row["cluster_positive_probability"]) for row in group]
            self.assertAlmostEqual(metric["return_metrics"]["cluster"]["mae"],
                                   sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual))
            self.assertAlmostEqual(metric["return_metrics"]["cluster"]["rmse"],
                                   math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual)))
            nonzero = [(a, p) for a, p in zip(actual, predicted) if a != 0]
            self.assertEqual(metric["return_metrics"]["cluster"]["directional_accuracy"],
                             sum((a > 0 and p > 0) or (a < 0 and p < 0)
                                 for a, p in nonzero) / len(nonzero) if nonzero else None)
            clipped = [min(1 - 1e-15, max(1e-15, p)) for p in probs]
            labels = [int(a > 0) for a in actual]
            self.assertAlmostEqual(metric["probability_metrics"]["cluster"]["brier_score"],
                                   sum((p - y) ** 2 for p, y in zip(clipped, labels)) / len(labels))
            self.assertAlmostEqual(metric["probability_metrics"]["cluster"]["log_loss"],
                                   -sum(y * math.log(p) + (1-y) * math.log1p(-p)
                                        for p, y in zip(clipped, labels)) / len(labels))
        accepted = json.loads((self.baseline / "baseline_metrics.json").read_text(encoding="utf-8"))
        for observed, baseline in zip(result["folds"], accepted["folds"]):
            self.assertEqual(observed["return_metrics"]["historical_mean"],
                             baseline["return_metrics"]["historical_mean"])
            self.assertEqual(observed["return_metrics"]["zero_return"],
                             baseline["return_metrics"]["zero_return"])
            self.assertEqual(observed["probability_metrics"]["historical_positive_rate"],
                             baseline["probability_metrics"]["historical_positive_rate"])
            self.assertEqual(observed["probability_metrics"]["constant_0_5"],
                             baseline["probability_metrics"]["constant_0_5"])
        paths = sorted(self.output.iterdir())
        first = [path.read_bytes() for path in paths]
        self.run_pipeline()
        self.assertEqual(first, [path.read_bytes() for path in paths])

    def test_training_statistics_sparse_and_unavailable_fallback(self):
        training = tuple(Sample(f"t{i}", "TRAIN", i, i + 60, 90, 0.1 if i < 15 else -0.2)
                         for i in range(31))
        fold = Fold("f", 1, 100, 200, training,
                    (Sample("e", "VALIDATION", 100, 160, 160, 999),))
        assignments = {sample.window_id: 0 if i < 30 else 1
                       for i, sample in enumerate(training)}
        stats = _cluster_statistics(fold, assignments)
        changed = Fold("f", 1, 100, 200, training,
                       (Sample("e", "VALIDATION", 100, 160, 160, -999),))
        self.assertEqual(stats, _cluster_statistics(changed, assignments))
        self.assertEqual(stats[0]["training_label_count"], 30)
        self.assertAlmostEqual(stats[0]["mean_return"], -0.05)
        self.assertEqual(stats[0]["positive_fraction"], 0.5)
        self.assertEqual(_predict(0, stats, 0.3, 0.4)[2], "")
        self.assertEqual(_predict(1, stats, 0.3, 0.4), (0.3, 0.4, "sparse_cluster"))
        self.assertEqual(_predict(None, stats, 0.3, 0.4), (0.3, 0.4, "unavailable_assignment"))
        future = Fold("f", 1, 90, 200, training, fold.evaluation)
        with self.assertRaisesRegex(ClusterBaselineError, "not available"):
            _cluster_statistics(future, assignments)

    def test_evaluation_feature_changes_do_not_affect_cutoff_fit(self):
        original = self.run_pipeline()
        inputs, _, _ = load_inputs(self.canonical, self.boundaries, self.training, self.validation)
        first_eval_ids = {
            sample.window_id for sample in next(generate_folds(
                inputs.candles, inputs.training, inputs.validation,
                inputs.train_end, inputs.validation_end, (1,), 2,
            )).evaluation
        }

        def altered_features(path, windows):
            features, digest = _features(path, windows)
            for window_id in first_eval_ids:
                if window_id in features:
                    features[window_id] = features[window_id] * 1.1
            return features, digest

        with patch("src.cluster_predictive_baselines._features", altered_features):
            changed = self.run_pipeline()
        self.assertEqual(original["metadata"]["models"][0]["centroids_sha256"],
                         changed["metadata"]["models"][0]["centroids_sha256"])
        for before, after in zip(original["folds"][:3], changed["folds"][:3]):
            self.assertEqual(before["cluster_statistics"], after["cluster_statistics"])

    def test_unavailable_assignment_preserves_sample_and_uses_baseline(self):
        original_predict = KMeans.predict

        def predict_with_unavailable(model, matrix, *args, **kwargs):
            assigned = original_predict(model, matrix, *args, **kwargs).astype(object)
            assigned[0] = None
            return assigned

        with patch.object(KMeans, "predict", predict_with_unavailable):
            result = self.run_pipeline()
        self.assertTrue(all(row["fallback_counts"]["unavailable_assignment"] == 1
                            for row in result["folds"]))
        with (self.output / "cluster_predictions.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        fallback = [row for row in rows if row["fallback_reason"] == "unavailable_assignment"]
        self.assertEqual(len(fallback), len(result["folds"]))
        for row in fallback:
            self.assertEqual(row["cluster"], "")
            self.assertEqual(row["cluster_return_prediction"], row["historical_mean_return_prediction"])
            self.assertEqual(row["cluster_positive_probability"], row["historical_positive_rate_prediction"])

    def test_alignment_and_invalid_features_are_errors(self):
        path = self.baseline / "baseline_predictions.csv"
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
            fields = list(rows[0])
        rows[0], rows[1] = rows[1], rows[0]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ClusterBaselineError, "ordered fold"):
            self.run_pipeline()
        window = Assignment("TRAIN", "bad", 0, 0, 60)
        self.canonical.write_text(
            self.canonical.read_text(encoding="utf-8").replace(",101.0,99.0,100.0", ",0,99.0,100.0", 1),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ClusterBaselineError, "Invalid features"):
            _features(self.canonical, [window])


if __name__ == "__main__":
    unittest.main()
