import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


FOUR_HOURS_SECONDS = 4 * 60 * 60
INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h.csv"
)
OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h_gaps.csv"
)
REPORT_COLUMNS = [
    "missing_timestamp_utc",
    "previous_candle_timestamp_utc",
    "next_candle_timestamp_utc",
    "consecutive_missing_h4_candles",
]


@dataclass(frozen=True)
class GapRecord:
    missing_timestamp: int
    previous_timestamp: int
    next_timestamp: int
    consecutive_missing: int


@dataclass(frozen=True)
class GapSummary:
    total_gaps: int
    number_of_gap_episodes: int
    longest_consecutive_gap: int
    first_gap: str
    last_gap: str


def format_utc(timestamp: int) -> str:
    return datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc,
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def find_missing_candles(
    timestamps: Iterable[int],
) -> list[GapRecord]:
    actual_timestamps = sorted(set(timestamps))
    if len(actual_timestamps) < 2:
        return []

    earliest = actual_timestamps[0]
    latest = actual_timestamps[-1]
    actual_timestamp_set = set(actual_timestamps)
    missing_timestamps = [
        timestamp
        for timestamp in range(
            earliest + FOUR_HOURS_SECONDS,
            latest,
            FOUR_HOURS_SECONDS,
        )
        if timestamp not in actual_timestamp_set
    ]
    if not missing_timestamps:
        return []

    episodes: list[list[int]] = []
    for timestamp in missing_timestamps:
        if (
            episodes
            and timestamp - episodes[-1][-1] == FOUR_HOURS_SECONDS
        ):
            episodes[-1].append(timestamp)
        else:
            episodes.append([timestamp])

    records = []
    for episode in episodes:
        first_missing = episode[0]
        last_missing = episode[-1]
        previous_timestamp = max(
            timestamp
            for timestamp in actual_timestamps
            if timestamp < first_missing
        )
        next_timestamp = min(
            timestamp
            for timestamp in actual_timestamps
            if timestamp > last_missing
        )
        records.extend(
            GapRecord(
                missing_timestamp=timestamp,
                previous_timestamp=previous_timestamp,
                next_timestamp=next_timestamp,
                consecutive_missing=len(episode),
            )
            for timestamp in episode
        )

    return records


def summarize_gaps(records: list[GapRecord]) -> GapSummary:
    episode_lengths = {
        (record.previous_timestamp, record.next_timestamp):
        record.consecutive_missing
        for record in records
    }
    missing_timestamps = [
        record.missing_timestamp
        for record in records
    ]
    return GapSummary(
        total_gaps=len(records),
        number_of_gap_episodes=len(episode_lengths),
        longest_consecutive_gap=max(episode_lengths.values(), default=0),
        first_gap=(
            format_utc(min(missing_timestamps))
            if missing_timestamps
            else "N/A"
        ),
        last_gap=(
            format_utc(max(missing_timestamps))
            if missing_timestamps
            else "N/A"
        ),
    )


def read_timestamps(input_path: Path = INPUT_PATH) -> list[int]:
    with Path(input_path).open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        return [
            int(row["timestamp_open"])
            for row in csv.DictReader(csv_file)
        ]


def write_gap_report(
    records: list[GapRecord],
    output_path: Path = OUTPUT_PATH,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=REPORT_COLUMNS,
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "missing_timestamp_utc": format_utc(
                        record.missing_timestamp
                    ),
                    "previous_candle_timestamp_utc": format_utc(
                        record.previous_timestamp
                    ),
                    "next_candle_timestamp_utc": format_utc(
                        record.next_timestamp
                    ),
                    "consecutive_missing_h4_candles":
                        record.consecutive_missing,
                }
            )


def print_summary(summary: GapSummary) -> None:
    print(f"TOTAL GAPS: {summary.total_gaps}")
    print(f"NUMBER OF GAP EPISODES: {summary.number_of_gap_episodes}")
    print(f"LONGEST CONSECUTIVE GAP: {summary.longest_consecutive_gap}")
    print(f"FIRST GAP: {summary.first_gap}")
    print(f"LAST GAP: {summary.last_gap}")


def main() -> None:
    records = find_missing_candles(read_timestamps())
    write_gap_report(records)
    print_summary(summarize_gaps(records))


if __name__ == "__main__":
    main()
