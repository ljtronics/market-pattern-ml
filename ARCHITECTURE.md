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

### ML rule

The canonical dataset contains market observations only.
ML-derived information such as returns, indicators, volatility,
normalised prices, embeddings, cluster IDs, future returns,
classifications, and model predictions must NOT be written into the
canonical market dataset. These belong in separate feature, label,
or model-output datasets. This separation reduces accidental
future-data leakage and keeps the underlying market observations
reproducible.