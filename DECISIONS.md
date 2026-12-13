## D001 - Canonical Raw Market Data Granularity

Status: Superseded by D004

Decision:

The original decision was to use 1-minute OHLCV data as the canonical raw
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

## D003 - Initial Phase 1 Market Dataset

Status: Superseded by D004

Proposed decision:

Use Bitstamp BTC/USD spot-market data as the initial Phase 1
research dataset, with 1-minute candles.

Configuration:

Venue: Bitstamp
Provider: Bitstamp
Market type: spot
Symbol: BTCUSD
Base asset: BTC
Quote asset: USD
Canonical raw timeframe: 1 minute
Canonical timezone: UTC

Purpose:

This dataset will be used to establish the initial data pipeline,
historical similarity baseline, unsupervised pattern discovery,
and representation-learning experiments.

Scope:

This decision applies only to the initial Phase 1 research
dataset. It does not imply that later models will be restricted
to Bitstamp, BTC/USD, spot markets, or a single exchange.

Outstanding validation:

Before this decision becomes Approved, verify that sufficient
historical 1-minute data can be obtained reproducibly from the
chosen Bitstamp data source.

## D004 - Phase 1 Canonical Research Timeframe

Status: Approved

Supersedes:
D001 and D003

Decision:

Use Bitstamp BTCUSD spot 4-hour OHLCV data as the approved canonical
market dataset for Phase 1.

Configuration:

Venue: Bitstamp
Provider: Bitstamp
Market type: spot
Symbol: BTCUSD
Base asset: BTC
Quote asset: USD
Canonical timeframe: 4 hours
Bitstamp OHLC step: 14400 seconds
Timezone: UTC

Verified historical coverage:

The configured canonical dataset begins on 2011-09-01 UTC. The project
probe demonstrated usable 4-hour BTC/USD observations from
2013-01-01 00:00:00 UTC.

The probe did not demonstrate usable 4-hour observations during
the tested 2012 period.

Reason:

The project prioritises long historical coverage for market-pattern
discovery while retaining substantially greater temporal resolution
than daily data.

Four-hour data provides six observations per day and gives the
Phase 1 research dataset substantially greater pattern resolution
than daily observations.

Scope:

This is the Phase 1 research timeframe.

It does not prevent later experiments using 1-minute, daily,
multiple-timeframe or other market datasets.

Raw provider data must remain unchanged.

Future changes to the research timeframe require a new decision
rather than silently modifying this decision.