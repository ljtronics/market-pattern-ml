Language:
Python

Phase 1 application type:
Local research environment.

Core areas:

Data
Feature Engineering
Similarity
Machine Learning
Evaluation
Visualisation

Principles:

Prefer simple models before complex models.

No model should be assumed superior without testing.

Future information must never enter historical model inputs.

ML experiments must be reproducible.

Changing a major architectural decision requires documenting the
reason in DECISIONS.md.

###### 1. Canonical Market Data Schema

The canonical market dataset represents one completed market candle
per row. The approved Phase 1 dataset is Bitstamp BTCUSD spot OHLCV at
a 4-hour timeframe, in UTC.

The canonical CSV columns, in order, are:

timestamp_open
timestamp_close
datetime_utc
symbol
base_asset
quote_asset
market_type
venue
provider
timeframe
is_complete
open
high
low
close
volume_base

`timestamp_open` identifies the candle's UTC opening boundary.
`timestamp_close` is the exclusive UTC end boundary and equals
`timestamp_open + 14400` for the Phase 1 4-hour candles.
`datetime_utc` is the UTC representation of `timestamp_open`.
`venue` and `provider` identify the market venue and data provider;
do not add a redundant `source` field.
`is_complete` is true for every row in the canonical dataset.
Only completed candles may be written.

### Data integrity rules

1. `timestamp_open` must be unique for a given venue, market type,
   symbol, and timeframe.
2. All canonical timestamps are UTC, and candles are stored in
   chronological order.
3. Prices must be finite and greater than zero.
4. `high` must be greater than or equal to open, close, and low.
   `low` must be less than or equal to open and close.
5. Volume must be finite and non-negative.
6. Misaligned timestamps, conflicting duplicate candles, invalid
   OHLC relationships, invalid prices, negative volume, and
   incomplete candles block canonical CSV output.
7. Missing candles must be detected and reported, but never silently
   filled with fabricated market observations.
8. Exact identical duplicates may be reported and removed before
   final validation.
9. Raw source files must remain unchanged after download.

### Raw versus canonical data

Raw source data belongs in `data/raw/` and must be preserved without
modification. Canonical cleaned data belongs in `data/processed/`.
The application converts source-specific raw data into the canonical
schema. Derived timeframes must be generated reproducibly from
canonical data.

### Higher-timeframe aggregation

When creating higher-timeframe candles:

open   = first open
high   = maximum high
low    = minimum low
close  = last close

volume_base              = sum
volume_quote             = sum
trade_count              = sum
taker_buy_base_volume    = sum
taker_buy_quote_volume   = sum

Derived candle boundaries must be explicitly defined and reproducible.

### Fixed-length pattern windows

Pattern windows are generated from the canonical dataset without changing
or duplicating its candle observations. `WINDOW_SIZE` is a positive,
configurable candle count and currently defaults to 60; 60 is an initial
research value, not an assumed optimum. The sliding stride is one candle.

A window contains exactly `WINDOW_SIZE` complete, valid candles from one
chronologically consecutive H4 run. Adjacent `timestamp_open` values must
differ by 14400 seconds, and each `timestamp_close` is the exclusive
`timestamp_open + 14400` boundary. Missing expected candles and invalid or
incomplete rows split runs; windows never bridge those boundaries and no
missing candle is fabricated or interpolated. Only full windows are
emitted. A run of length `L` contributes
`max(0, L - WINDOW_SIZE + 1)` windows.

Persist one manifest record per window. The manifest identifies the exact
canonical source using its repository-relative path and SHA-256 checksum,
and references the half-open zero-based source data-row range (header
excluded). It records the window size, stride, provenance, source row
bounds, first and last open timestamps, and final exclusive close
timestamp. It must not contain copied OHLCV values. Reconstructing a
window requires verifying the source checksum and validating the referenced
rows' timestamps. Duplicate or non-monotonic source timestamps fail
generation rather than being silently repaired.

### Baseline window normalization

The Task 2 baseline is calculated independently for every 60-candle
manifest window. Let `first_close` be the close of that window's first
candle. Divide each candle's open, high, low, and close by `first_close`;
the first normalized close is 1.0. Volume is excluded. No statistics or
candles outside that individual window participate in normalization.

Write a deterministic JSON Lines file in `data/processed/`, separate
from both the canonical dataset and the Task 1 manifest. Each record
represents one window and contains its `window_id`, canonical source path
and SHA-256, half-open source row bounds, and an ordered
`normalized_ohlc` array.
The `normalized_ohlc` array contains one four-number array per candle in
`[normalized_open, normalized_high, normalized_low, normalized_close]`
order. Array order corresponds to source-row order; the window ID and
source row bounds preserve the link to the manifest and canonical data.
Invalid or non-finite prices and non-finite normalized results fail rather
than being written.

### Baseline pattern similarity

Compare normalized 60-candle windows by preserving candle and OHLC order,
flattening each 60 × 4 representation to 240 values, and calculating
Euclidean distance. Lower distance means greater similarity; identical
representations have distance zero. No OHLC field is weighted differently.

The historical search accepts a query `window_id`, ranks other normalized
windows by this distance, and excludes any candidate whose half-open
canonical source-row range overlaps the query range. Results include rank,
distance, ID, row bounds, and timestamp bounds; the default limit is 10.
An explicit distinct-match option greedily keeps the best-ranked results
whose canonical source-row ranges do not overlap one another. The default
search remains unchanged, and the distinct search reports the number of
candidates skipped because they overlap an accepted match.

### Retrospective post-match outcomes

The Task 6 outcome analysis runs only after Task 5 has returned its final
ranked and selected matches. It does not participate in normalization,
distance calculation, ranking, query-overlap exclusion, or distinct-match
selection. For each selected match, use its final candle close as the
baseline and calculate close-to-close returns to the 6th, 18th, and 42nd
subsequent H4 closes. A horizon is unavailable if any candle boundary from
the matched window through that target is not H4-continuous or if the
canonical dataset ends first. Missing candles are never skipped,
interpolated, or fabricated. These retrospective outcomes are not
predictions or trading signals and are stored only outside canonical data.

### Cluster-conditioned post-window outcomes

For descriptive Week 4 analysis, reuse the accepted seed-42 K=8 window
assignments without retraining. For every manifest window, take the close of
its final candle as the baseline and calculate returns to the 1st, 3rd, and
6th subsequent H4 closes. Exclude an outcome if the canonical source ends
before the target candle or if any intervening candle boundary is not H4
continuous. Record exclusions by horizon and reason, and summarize valid
returns separately for each cluster and horizon using mean, median,
percentage positive, and population standard deviation.

Store per-window outcomes, cluster summaries, and input provenance under
`data/processed/cluster_outcomes/`, separate from accepted assignments,
manifest, and canonical data. These results are exploratory and in-sample:
future outcome candles are not directly included as features in individual
clustering windows, but K-Means centroids were fitted using the full
historical dataset, so earlier cluster assignments may be influenced by later
historical observations. Results are EXPLORATORY / IN-SAMPLE; this does not
rule out look-ahead influence or establish predictive validity. Windows
overlap heavily and observations are not independent. Do not infer
statistical significance or predictive usefulness from these summaries.

### ML rule

The canonical dataset contains market observations only.
ML-derived information such as returns, indicators, volatility,
normalised prices, embeddings, cluster IDs, future returns,
classifications, and model predictions must NOT be written into the
canonical market dataset. These belong in separate feature, label,
or model-output datasets. This separation reduces accidental
future-data leakage and keeps the underlying market observations
reproducible.