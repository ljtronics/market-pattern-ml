import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analyze_chronological_outcomes import Assignment, Candle
from src.analyze_chronological_outcomes import _measure_outcome
from src.walk_forward import WalkForwardError, build_manifest, generate_folds


STEP = 14_400


def candles(count):
    return [Candle(i * STEP, 100.0 + i, True) for i in range(count)]


def windows(partition, start, end):
    return [
        Assignment(partition, f"{partition}-{row}", 0, row, row + 60)
        for row in range(start, end - 59)
    ]


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        self.train_end = 200
        self.validation_end = 500
        self.candles = candles(self.validation_end)
        self.training = windows("TRAIN", 0, self.train_end)
        self.validation = windows("VALIDATION", self.train_end, self.validation_end)

    def folds(self, horizons=(1, 6, 24), fold_count=2):
        return list(generate_folds(
            self.candles, self.training, self.validation, self.train_end,
            self.validation_end, horizons, fold_count,
        ))

    def test_chronological_blocks_and_horizon_aware_purging(self):
        folds = self.folds()
        for fold in folds:
            self.assertTrue(all(
                item.target_row < fold.cutoff
                and item.source_end_row_exclusive <= fold.cutoff
                for item in fold.training
            ))
            self.assertTrue(all(
                item.source_start_row >= fold.cutoff
                and item.target_row < fold.evaluation_end
                for item in fold.evaluation
            ))
            for item in fold.training + fold.evaluation:
                self.assertEqual(
                    item.target_row, item.source_end_row_exclusive + fold.horizon - 1
                )
                self.assertAlmostEqual(
                    item.target_return,
                    self.candles[item.target_row].close
                    / self.candles[item.source_end_row_exclusive - 1].close - 1,
                )
        first = folds[:3]
        self.assertEqual(
            [max(x.target_row for x in fold.training) for fold in first],
            [199, 199, 199],
        )
        self.assertEqual(
            [len(fold.training) for fold in first],
            [140, 135, 117],
        )
        self.assertTrue(any(x.partition == "VALIDATION" for x in folds[3].training))
        self.assertEqual(folds[0].evaluation_end, folds[3].cutoff)

    def test_future_labels_cannot_change_training_samples(self):
        original = self.folds((6,))[0]
        for index in range(original.cutoff, self.validation_end):
            self.candles[index] = Candle(index * STEP, 1_000_000 + index, True)
        modified = self.folds((6,))[0]
        self.assertEqual(original.training, modified.training)
        self.assertNotEqual(original.evaluation, modified.evaluation)

    def test_outcome_calculation_never_crosses_its_cutoff(self):
        calls = []

        def checked(candle_rows, window, horizon, limit):
            calls.append((window, horizon, limit))
            self.assertLess(window.source_end_row_exclusive + horizon - 1, limit)
            return _measure_outcome(candle_rows, window, horizon, limit)

        with patch("src.walk_forward._measure_outcome", side_effect=checked):
            first = next(generate_folds(
                self.candles, self.training, self.validation, self.train_end,
                self.validation_end, (24,), 2,
            ))
        self.assertTrue(calls)
        self.assertTrue(all(
            limit <= first.cutoff for window, _, limit in calls
            if window.partition == "TRAIN"
        ))

    def test_nonfinite_return_fails(self):
        self.training = [Assignment("TRAIN", "single", 0, 0, 60)]
        self.candles[59] = Candle(59 * STEP, 1e-308, True)
        self.candles[60] = Candle(60 * STEP, 1e308, True)
        with self.assertRaisesRegex(WalkForwardError, "non-finite"):
            self.folds((1,))

    def test_deterministic_generation(self):
        self.assertEqual(self.folds(), self.folds())

    def test_empty_and_insufficient_data_fail(self):
        with self.assertRaisesRegex(WalkForwardError, "Insufficient eligible data"):
            list(generate_folds(
                self.candles, [], self.validation, self.train_end,
                self.validation_end, (1,), 2,
            ))
        with self.assertRaisesRegex(WalkForwardError, "Insufficient eligible data"):
            self.folds((24,), 5)
        with self.assertRaisesRegex(WalkForwardError, "Invalid"):
            self.folds((3,), 2)

    def test_unordered_and_discontinuous_windows_fail(self):
        self.training.reverse()
        with self.assertRaisesRegex(WalkForwardError, "unordered"):
            self.folds((1,))
        self.training.reverse()
        for index in range(100, self.validation_end):
            self.candles[index] = Candle(
                (index + 1) * STEP, self.candles[index].close, True
            )
        with self.assertRaisesRegex(WalkForwardError, "discontinuous"):
            self.folds((1,))

    def test_gap_in_target_is_excluded(self):
        # A gap after a complete feature window invalidates only horizons crossing it.
        self.training = [Assignment("TRAIN", "single", 0, 0, 60)]
        for index in range(62, self.validation_end):
            self.candles[index] = Candle(
                (index + 1) * STEP, self.candles[index].close, True
            )
        self.validation = windows("VALIDATION", self.train_end, self.validation_end)
        self.assertEqual(len(self.folds((1,))[0].training), 1)
        with self.assertRaisesRegex(WalkForwardError, "Insufficient eligible data"):
            self.folds((6,))

    def test_existing_file_contract_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            canonical = root / "canonical.csv"
            with canonical.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("timestamp_open", "timestamp_close", "close"))
                for candle in self.candles:
                    writer.writerow((candle.timestamp_open, candle.timestamp_open + STEP, candle.close))
                writer.writerow(("unparseable held-out row",))
            digest = hashlib.sha256(canonical.read_bytes()).hexdigest()
            source = "data/processed/bitstamp_btcusd_4h.csv"
            boundaries = root / "boundaries.json"
            boundaries.write_text(json.dumps({
                "split_planner": "chronological_window_split",
                "canonical_row_count": self.validation_end + 1,
                "partitions": {
                    "TRAIN": {"start_row": 0, "end_row_exclusive": self.train_end},
                    "VALIDATION": {"start_row": self.train_end, "end_row_exclusive": self.validation_end},
                },
                "counts": {"train": len(self.training), "validation": len(self.validation)},
                "provenance": {
                    "canonical_dataset_path": source,
                    "canonical_dataset_sha256": digest,
                    "manifest_sha256": "manifest",
                },
            }), encoding="utf-8")
            files = []
            for name, assignments in (("train", self.training), ("validation", self.validation)):
                path = root / f"{name}.csv"
                with path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow((
                        "window_id", "partition", "cluster", "source_start_row",
                        "source_end_row_exclusive", "source_dataset_path", "source_dataset_sha256",
                    ))
                    for item in assignments:
                        writer.writerow((
                            f"{digest}:4h:60:{self.candles[item.source_start_row].timestamp_open}",
                            item.partition, item.cluster,
                            item.source_start_row, item.source_end_row_exclusive, source, digest,
                        ))
                files.append(path)
            manifest = build_manifest(canonical, boundaries, *files, (1, 6, 24), 2)
            self.assertEqual(manifest, build_manifest(canonical, boundaries, *files, (1, 6, 24), 2))
            self.assertEqual(len(manifest["folds"]), 6)
            self.assertTrue(all(fold["leakage_validation"] == "passed" for fold in manifest["folds"]))
            self.assertEqual(manifest["folds"][0]["training_sample_count"], 140)
            self.assertEqual(manifest["folds"][0]["evaluation_sample_count"], 90)
            content = files[0].read_text(encoding="utf-8")
            files[0].write_text(content.replace(f"{digest}:4h:60:0", "invalid-id", 1), encoding="utf-8")
            with self.assertRaisesRegex(WalkForwardError, "Window ID"):
                build_manifest(canonical, boundaries, *files, (1,), 2)
            canonical.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(WalkForwardError, "checksum"):
                build_manifest(canonical, boundaries, *files, (1,), 2)


if __name__ == "__main__":
    unittest.main()
