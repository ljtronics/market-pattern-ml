from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.generate_bitstamp_windows import INPUT_PATH as CANONICAL_DATASET_PATH
from src.generate_bitstamp_windows import FOUR_HOURS_SECONDS
from src.normalize_bitstamp_windows import (
    OUTPUT_PATH as NORMALIZED_DATASET_PATH,
)
from src.generate_bitstamp_windows import OUTPUT_PATH as MANIFEST_PATH
from src.search_historical_patterns import (
    DEFAULT_TOP_N,
    PatternMatch,
    PatternSearchResult,
    search_historical_patterns,
)


OUTCOME_HORIZONS = {
    "return_24h": 6,
    "return_3d": 18,
    "return_7d": 42,
}
_REQUIRED_CANONICAL_COLUMNS = {
    "timestamp_open",
    "timestamp_close",
    "close",
}


@dataclass(frozen=True)
class CandleClose:
    timestamp_open: int
    close: float


@dataclass(frozen=True)
class HistoricalMatchOutcome:
    rank: int
    window_id: str
    distance: float
    start_timestamp_open: int
    end_timestamp_close: int
    matched_final_close: float
    return_24h: float | None
    return_3d: float | None
    return_7d: float | None


@dataclass(frozen=True)
class HistoricalOutcomeSearchResult:
    search_result: PatternSearchResult
    outcomes: tuple[HistoricalMatchOutcome, ...]


def _read_canonical_closes(path: Path) -> list[CandleClose]:
    candles: list[CandleClose] = []
    try:
        with path.open(newline="", encoding="utf-8") as dataset_file:
            reader = csv.DictReader(dataset_file, strict=True)
            if (
                reader.fieldnames is None
                or not _REQUIRED_CANONICAL_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ValueError("canonical dataset is missing required columns")

            for row_number, row in enumerate(reader, start=2):
                try:
                    timestamp_open = int(row["timestamp_open"])
                    timestamp_close = int(row["timestamp_close"])
                    close = float(row["close"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid canonical candle on CSV row {row_number}"
                    ) from exc
                if timestamp_close != timestamp_open + FOUR_HOURS_SECONDS:
                    raise ValueError(
                        f"invalid H4 candle boundaries on CSV row {row_number}"
                    )
                if not math.isfinite(close) or close <= 0:
                    raise ValueError(
                        f"invalid close on canonical CSV row {row_number}"
                    )
                candles.append(CandleClose(timestamp_open, close))
    except csv.Error as exc:
        raise ValueError(f"malformed canonical dataset: {path}") from exc
    return candles


def _continuous_close(
    candles: list[CandleClose],
    match: PatternMatch,
    horizon: int,
) -> float | None:
    start_row = match.source_start_row
    end_row = match.source_end_row_exclusive
    final_row = end_row - 1
    target_row = end_row + horizon - 1
    if start_row < 0 or end_row <= start_row or final_row >= len(candles):
        raise ValueError(f"invalid source-row bounds for match {match.window_id}")

    if (
        candles[start_row].timestamp_open != match.start_timestamp_open
        or candles[final_row].timestamp_open
        != match.end_timestamp_close - FOUR_HOURS_SECONDS
    ):
        raise ValueError(
            f"canonical timestamps do not match search metadata for "
            f"{match.window_id}"
        )
    if target_row >= len(candles):
        return None

    for row_index in range(start_row, target_row):
        if (
            candles[row_index + 1].timestamp_open
            != candles[row_index].timestamp_open + FOUR_HOURS_SECONDS
        ):
            return None
    return candles[target_row].close


def analyze_match_outcomes(
    matches: tuple[PatternMatch, ...],
    canonical_dataset_path: Path = CANONICAL_DATASET_PATH,
) -> tuple[HistoricalMatchOutcome, ...]:
    """Measure fixed-horizon returns only after search has selected matches."""
    candles = _read_canonical_closes(Path(canonical_dataset_path))
    outcomes: list[HistoricalMatchOutcome] = []
    for match in matches:
        final_row = match.source_end_row_exclusive - 1
        if final_row < 0 or final_row >= len(candles):
            raise ValueError(f"invalid source-row bounds for match {match.window_id}")
        matched_final_close = candles[final_row].close
        horizon_returns: dict[str, float | None] = {}
        for return_name, horizon in OUTCOME_HORIZONS.items():
            future_close = _continuous_close(candles, match, horizon)
            horizon_returns[return_name] = (
                None
                if future_close is None
                else (future_close / matched_final_close) - 1
            )
        outcomes.append(
            HistoricalMatchOutcome(
                rank=match.rank,
                window_id=match.window_id,
                distance=match.distance,
                start_timestamp_open=match.start_timestamp_open,
                end_timestamp_close=match.end_timestamp_close,
                matched_final_close=matched_final_close,
                return_24h=horizon_returns["return_24h"],
                return_3d=horizon_returns["return_3d"],
                return_7d=horizon_returns["return_7d"],
            )
        )
    return tuple(outcomes)


def search_with_historical_outcomes(
    query_window_id: str,
    dataset_path: Path = NORMALIZED_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
    canonical_dataset_path: Path = CANONICAL_DATASET_PATH,
    top_n: int = DEFAULT_TOP_N,
    distinct_matches: bool = False,
) -> HistoricalOutcomeSearchResult:
    """Run the unchanged match search before examining outcome candles."""
    search_result = search_historical_patterns(
        query_window_id,
        dataset_path,
        manifest_path,
        top_n,
        distinct_matches,
    )
    outcomes = analyze_match_outcomes(
        search_result.matches,
        canonical_dataset_path,
    )
    return HistoricalOutcomeSearchResult(search_result, outcomes)


def _utc_datetime(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Report retrospective fixed-horizon outcomes for selected "
            "historical matches; this is not a prediction or trading signal."
        )
    )
    parser.add_argument("window_id", help="query window_id")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument(
        "--distinct",
        action="store_true",
        help="use Task 5's distinct-match selection",
    )
    parser.add_argument("--dataset", type=Path, default=NORMALIZED_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--canonical",
        type=Path,
        default=CANONICAL_DATASET_PATH,
    )
    args = parser.parse_args(argv)
    try:
        result = search_with_historical_outcomes(
            args.window_id,
            args.dataset,
            args.manifest,
            args.canonical,
            args.top_n,
            args.distinct,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    output = {
        "query_window_id": args.window_id,
        "outcome_method": "retrospective_only_not_a_prediction_or_signal",
        "overlapping_candidates_excluded": (
            result.search_result.overlapping_candidates_excluded
        ),
        "matches": [
            {
                **asdict(outcome),
                "start_timestamp_utc": _utc_datetime(
                    outcome.start_timestamp_open
                ),
                "end_timestamp_utc": _utc_datetime(
                    outcome.end_timestamp_close
                ),
            }
            for outcome in result.outcomes
        ],
    }
    if args.distinct:
        output["overlapping_matches_skipped"] = (
            result.search_result.overlapping_matches_skipped
        )
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
