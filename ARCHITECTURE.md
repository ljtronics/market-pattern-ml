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

###### 1.Canonical Market Data Schema

The canonical market dataset represents one completed market candle
per row.

For Phase 1, the canonical raw timeframe is 1 minute where reliable
1-minute data is available.

All higher timeframes must be derived from the canonical data.

### Required fields

timestamp_open
- UTC timestamp identifying the beginning of the candle.
- Primary time identifier.

timestamp_close
- UTC timestamp identifying the end of the candle.

symbol
- Canonical trading symbol.
- Example: BTCUSDT.

market_type
- Market type represented by the observation.
- Examples: spot, futures.

source
- Data source or venue.
- Example: binance.

timeframe
- Candle interval.
- Canonical Phase 1 value: 1m.

open
- First traded price during the candle.

high
- Highest traded price during the candle.

low
- Lowest traded price during the candle.

close
- Last traded price during the candle.

volume_base
- Traded volume expressed in the base asset.

volume_quote
- Traded volume expressed in the quote asset where supplied by
  the source.

trade_count
- Number of trades represented by the candle where supplied by
  the source.

taker_buy_base_volume
- Base-asset taker-buy volume where supplied by the source.

taker_buy_quote_volume
- Quote-asset taker-buy volume where supplied by the source.


### Data integrity rules

1. timestamp_open must be unique for a given:
   source + market_type + symbol + timeframe.

2. All canonical timestamps are represented in UTC.

3. Candles must be stored in chronological order.

4. high must be greater than or equal to open and close.

5. low must be less than or equal to open and close.

6. high must be greater than or equal to low.

7. Prices must be positive.

8. Volumes and trade counts cannot be negative.

9. Missing candles must not silently be filled with synthetic market
   observations.

10. Duplicate candles must be detected and reported.

11. Incomplete candles must not be treated as completed observations.

12. Raw source files must remain unchanged after download.


### Raw versus canonical data

Raw source data:

data/raw/

The exact downloaded source data is preserved here without modification.

Canonical cleaned data:

data/processed/

The application converts source-specific raw data into the canonical
schema.

Derived timeframes are generated from canonical lower-timeframe data
rather than manually edited.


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

ML-derived information such as:

returns
RSI
moving averages
volatility
normalised prices
embeddings
cluster IDs
future returns
future classifications
model predictions

must NOT be written into the canonical raw market dataset.

These belong in separate feature, label, or model-output datasets.

This separation is required to reduce accidental future-data leakage
and keep the underlying market observations reproducible.