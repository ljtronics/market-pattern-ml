import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from src.analyze_chronological_outcomes import Assignment
from src.naive_baselines import (
    BaselineError,
    _probability_metrics,
    _return_metrics,
    _training_statistics,
    run_baselines,
)
from src.walk_forward import Fold, Sample, build_manifest, generate_folds, load_inputs


STEP = 14_400


class NaiveBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.canonical = self.root / "canonical.csv"
        self.boundaries = self.root / "boundaries.json"
        self.training = self.root / "training.csv"
        self.validation = self.root / "validation.csv"
        self.manifest_path = self.root / "folds.json"
        self.output = self.root / "outputs"
        self.train_end = 150
        self.validation_end = 450
        self._write_inputs()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_inputs(self):
        source = "data/processed/bitstamp_btcusd_4h.csv"
        with self.canonical.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("timestamp_open", "timestamp_close", "close"))
            for row in range(self.validation_end):
                timestamp = row * STEP
                close = 100.0 + row * 0.1 + (row % 7) * 0.03
                writer.writerow((timestamp, timestamp + STEP, close))
            writer.writerow(("held-out row is deliberately malformed",))
        digest = hashlib.sha256(self.canonical.read_bytes()).hexdigest()

        training = [
            Assignment("TRAIN", f"train-{start}", 0, start, start + 60)
            for start in range(self.train_end - 59)
        ]
        validation = [
            Assignment("VALIDATION", f"validation-{start}", 0, start, start + 60)
            for start in range(self.train_end, self.validation_end - 59)
        ]
        self._write_assignments(self.training, training, digest, source)
        self._write_assignments(self.validation, validation, digest, source)
        self.boundaries.write_text(json.dumps({
            "split_planner": "chronological_window_split",
            "canonical_row_count": self.validation_end + 1,
            "partitions": {
                "TRAIN": {"start_row": 0, "end_row_exclusive": self.train_end},
                "VALIDATION": {
                    "start_row": self.train_end,
                    "end_row_exclusive": self.validation_end,
                },
            },
            "counts": {
                "train": len(training),
                "validation": len(validation),
            },
            "provenance": {
                "canonical_dataset_path": source,
                "canonical_dataset_sha256": digest,
                "manifest_sha256": "fixture-manifest",
            },
        }), encoding="utf-8")
        manifest = build_manifest(
            self.canonical,
            self.boundaries,
            self.training,
            self.validation,
            (1, 6, 24),
            2,
        )
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    @staticmethod
    def _write_assignments(path, assignments, digest, source):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow((
                "window_id",
                "partition",
                "cluster",
                "source_start_row",
                "source_end_row_exclusive",
                "source_dataset_path",
                "source_dataset_sha256",
            ))
            for item in assignments:
                writer.writerow((
                    f"{digest}:4h:60:{item.source_start_row * STEP}",
                    item.partition,
                    item.cluster,
                    item.source_start_row,
                    item.source_end_row_exclusive,
                    source,
                    digest,
                ))

    def test_training_statistics_use_only_eligible_training_labels(self):
        training = (
            Sample("train-0", "TRAIN", 0, 60, 60, 0.1),
            Sample("train-1", "TRAIN", 1, 61, 61, -0.05),
        )
        first = Fold(
            "fold_01", 1, 100, 150, training,
            (Sample("eval", "VALIDATION", 100, 160, 160, 10.0),),
        )
        changed_evaluation = Fold(
            "fold_01", 1, 100, 150, training,
            (Sample("eval", "VALIDATION", 100, 160, 160, -100.0),),
        )
        self.assertEqual(_training_statistics(first), _training_statistics(changed_evaluation))
        self.assertAlmostEqual(_training_statistics(first)[0], 0.025)
        self.assertEqual(_training_statistics(first)[1], 0.5)

    def test_zero_direction_and_probability_metric_policies(self):
        result = _return_metrics([0.2, -0.1, 0.0], [0.0, -0.2, 0.3])
        self.assertEqual(result["directional_sample_count"], 2)
        self.assertEqual(result["directional_accuracy"], 0.5)
        self.assertAlmostEqual(result["mae"], 0.2)
        self.assertAlmostEqual(result["rmse"], math.sqrt(0.14 / 3))
        self.assertIsNone(_return_metrics([0.0], [0.0])["directional_accuracy"])

        clipped = _probability_metrics([1, 0], [0.0, 1.0])
        self.assertTrue(math.isfinite(clipped["log_loss"]))
        self.assertAlmostEqual(clipped["brier_score"], (1 - 1e-15) ** 2)
        constant = _probability_metrics([1, 0], [0.5, 0.5])
        self.assertEqual(constant["brier_score"], 0.25)
        self.assertAlmostEqual(constant["log_loss"], math.log(2))

    def test_empty_training_and_metric_inputs_are_rejected(self):
        fold = Fold("fold_01", 1, 100, 150, (), (
            Sample("eval", "VALIDATION", 100, 160, 160, 0.1),
        ))
        with self.assertRaisesRegex(BaselineError, "No eligible training"):
            _training_statistics(fold)
        with self.assertRaisesRegex(BaselineError, "non-empty"):
            _return_metrics([], [])
        with self.assertRaisesRegex(BaselineError, "non-empty"):
            _probability_metrics([], [])

    def test_predictions_align_with_manifest_and_reproduce_deterministically(self):
        result = run_baselines(
            self.manifest_path, self.output, self.canonical, self.boundaries,
            self.training, self.validation,
        )
        self.assertEqual(len(result["folds"]), 6)
        inputs, _, _ = load_inputs(
            self.canonical, self.boundaries, self.training, self.validation
        )
        expected = list(generate_folds(
            inputs.candles,
            inputs.training,
            inputs.validation,
            inputs.train_end,
            inputs.validation_end,
            (1, 6, 24),
            2,
        ))
        with (self.output / "baseline_predictions.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), sum(len(fold.evaluation) for fold in expected))
        cursor = 0
        for fold in expected:
            fold_rows = rows[cursor:cursor + len(fold.evaluation)]
            cursor += len(fold.evaluation)
            self.assertTrue(all(row["fold_id"] == fold.fold_id for row in fold_rows))
            self.assertTrue(all(int(row["horizon"]) == fold.horizon for row in fold_rows))
            self.assertEqual(
                [row["window_id"] for row in fold_rows],
                [sample.window_id for sample in fold.evaluation],
            )
            for row, sample in zip(fold_rows, fold.evaluation):
                self.assertEqual(int(row["target_row"]), sample.target_row)
                self.assertAlmostEqual(float(row["actual_return"]), sample.target_return)
        paths = [
            self.output / name
            for name in (
                "baseline_predictions.csv",
                "baseline_metrics.json",
                "baseline_metadata.json",
                "baseline_report.md",
            )
        ]
        first_outputs = [path.read_bytes() for path in paths]
        run_baselines(
            self.manifest_path, self.output, self.canonical, self.boundaries,
            self.training, self.validation,
        )
        self.assertEqual(first_outputs, [path.read_bytes() for path in paths])
        metadata = json.loads(paths[2].read_text(encoding="utf-8"))
        self.assertFalse(metadata["test_outcomes_accessed"])

    def test_manifest_must_match_regenerated_fold_records(self):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["folds"][0]["training_sample_count"] += 1
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(BaselineError, "does not match regenerated"):
            run_baselines(
                self.manifest_path, self.output, self.canonical, self.boundaries,
                self.training, self.validation,
            )


if __name__ == "__main__":
    unittest.main()
