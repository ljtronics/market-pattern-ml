## D001 - Canonical Raw Market Data Granularity

Status: Approved

Decision:

For Phase 1, use 1-minute OHLCV data as the canonical raw
cryptocurrency market-data granularity where reliable 1-minute
data is available.

Higher timeframes will be derived reproducibly from this data.

Downloaded raw source files must remain unchanged.

Reason:

The project must preserve sufficient granularity to support
future experiments across multiple timeframes without requiring
separate primary datasets for every timeframe.

## D002 - Canonical Market Data Schema

Status: Approved

Each canonical candle contains:

Identity and provenance:

timestamp_open
timestamp_close
symbol
base_asset
quote_asset
market_type
venue
provider
timeframe

Market observations:

open
high
low
close
volume_base

Optional source observations:

volume_quote
trade_count
taker_buy_base_volume
taker_buy_quote_volume

Quality metadata:

is_complete

Rules:

- All canonical timestamps are UTC.
- Candle identity must be unique for the applicable venue,
  market type, symbol, timeframe and opening timestamp.
- Symbol naming must be normalised consistently.
- Raw downloaded source files must never be modified.
- Missing candles must be detected and reported, not silently
  replaced with artificial market observations.
- Duplicate candles must be detected.
- Invalid OHLC relationships must cause validation failure.
- Negative volume or trade counts are invalid.
- Incomplete candles must not enter completed-candle ML datasets.
- Source fields unavailable from a provider remain null rather
  than being fabricated.
- Derived timeframes must be reproducible from canonical data.
- ML features, labels, future returns, embeddings, cluster IDs and
  predictions must remain outside the canonical market dataset.