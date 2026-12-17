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

## D005 - Phase 1 H4 Pattern-Window Manifest

Status: Approved

Decision:

Generate fixed-length pattern windows from the approved canonical
Bitstamp BTCUSD spot H4 dataset. `WINDOW_SIZE` is configurable and
defaults to 60 candles as an initial research value; this does not
assume that 60 is optimal. The sliding stride is one candle.

Only complete, valid candles in chronological H4 continuity may form a
window. Every adjacent open timestamp must differ by 14400 seconds.
Missing candles, invalid rows, and incomplete rows split continuous runs.
Windows must never bridge, interpolate, or fabricate missing observations.
Only full windows are emitted.

Persist one manifest record per window. The manifest references the exact
canonical dataset using its repository-relative path and SHA-256 checksum,
and the half-open zero-based source data-row range, excluding the header.
It records sufficient provenance and timestamp bounds to identify,
reconstruct, and validate a window, but contains no duplicated candle
OHLCV observations. The canonical dataset remains the single source of
truth.

Duplicate and non-monotonic timestamps fail window generation rather
than being silently deduplicated or reordered.

Reason:

Fixed-length windows provide the first historical pattern-similarity
baseline input while preserving canonical source data and making every
window reproducible and auditable.

## D006 - First-Close OHLC Window Normalization

Status: Approved

Decision:

For each existing 60-candle manifest window, divide every candle's open,
high, low, and close by that window's first candle close. The first
normalized close is therefore 1.0. Volume is excluded. The reference price
is derived only from candles in that individual window; no dataset-wide
statistics or candles outside the window are used.

Write one deterministic JSON Lines record per manifest window to a
separate normalized representation. Each record retains the `window_id`,
canonical source path and SHA-256, and source row bounds. Its ordered
`normalized_ohlc` array contains one four-number array per candle in
`[open, high, low, close]` order. The canonical dataset and Task 1 manifest
remain unchanged.

Invalid, non-finite, zero, or negative OHLC values and non-finite
normalized results fail normalization rather than being emitted.

Reason:

First-close scaling is a transparent baseline for comparing the relative
OHLC shape of windows at different absolute price levels. A per-window
representation preserves the Task 1 provenance link without copying the
canonical candle records or adding volume.

## D007 - Euclidean Pattern-Similarity Baseline

Status: Approved

Decision:

Compare normalized 60-candle OHLC windows by preserving candle order and
`[open, high, low, close]` order, flattening each window to 240 values,
and calculating Euclidean distance. Lower distance indicates greater
similarity, identical representations have distance zero, and no OHLC
field receives additional weighting.

Reason:

Euclidean distance provides a simple, deterministic, and symmetric initial
baseline for the existing normalized representation. More complex
similarity methods remain out of scope until evaluated in later tasks.

## D008 - Historical Pattern Search Baseline

Status: Approved

Decision:

Search the normalized-window dataset for the nearest patterns to a selected
`window_id` using the D007 Euclidean distance. Exclude the query window and
all other windows whose half-open canonical source-row ranges overlap the
query range. Rank eligible results by ascending distance, breaking ties by
`window_id`; return up to 10 matches by default with their source-row and
timestamp bounds.

Reason:

Overlapping sliding windows share canonical observations with the query and
are therefore excluded from this baseline search. Task 5 reports pattern
similarity only; D010 defines a separate, downstream retrospective outcome
analysis that cannot affect search.

## D009 - Distinct Historical Pattern Matches

Status: Approved

Decision:

Keep the D008 search behavior as the default. An explicit distinct-match
option returns up to the requested number of matches with pairwise
non-overlapping half-open canonical source-row ranges. Candidates are
considered by ascending Euclidean distance and then `window_id`; greedily
accept each candidate that does not overlap an accepted result. Query-range
exclusion remains unchanged. Report the number of candidates skipped due to
overlap with an accepted match.

Reason:

Distinct historical episodes avoid returning multiple near-identical
sliding windows from one source segment without changing the existing
similarity metric or default API behavior.

## D010 - Retrospective Post-Match Historical Outcomes

Status: Approved

Decision:

First complete the D008/D009 search, including ranking, query-overlap
exclusion, and distinct-match selection. Only after the selected matches
are fixed, measure close-to-close returns from each match's final candle
close to the 6th, 18th, and 42nd subsequent H4 closes (24 hours, 3 days,
and 7 days). Do not rerank or filter matches using outcomes.

A horizon is unavailable if the canonical dataset ends before its target
candle or any H4 gap occurs between the matched window and that target.
Never skip or interpolate missing candles. Keep outcomes separate from
canonical market data; this is retrospective analysis, not a prediction or
trading signal.

Reason:

Report what followed historically similar episodes while strictly
separating outcome inspection from all match-selection operations.

## D011 - Exploratory K-Means Clustering Baseline

Status: Approved

Decision:

Fit one scikit-learn K-means baseline with `K=8` to each existing
normalized 60-candle OHLC window flattened in candle order and
`[open, high, low, close]` field order. Do not apply additional scaling,
weighting, volume, or future outcomes. Use a fixed random seed and a
single native computation thread for repeatable output. Retain window
assignments with source provenance, centroids reshaped to 60 × 4, cluster
sizes, inertia, settings, and input hashes in a separate clustering output
directory.

Report raw window counts alongside a simple maximal set of
non-overlapping source-row windows per cluster. Stride-one windows overlap
heavily, so raw membership counts are not independent episode counts.
Clusters are exploratory groups only; this baseline does not claim
predictive value or that the groups are true market patterns. Future outcome
candles are not directly included as features in individual clustering
windows. However, K-Means centroids are fitted using the full historical
dataset, so earlier cluster assignments may be influenced by later historical
observations. Results are EXPLORATORY / IN-SAMPLE; this does not rule out
look-ahead influence or establish predictive validity.

Reason:

Establish a reproducible, interpretable unsupervised baseline for the
accepted normalized-window dataset without changing canonical data or the
Week 2 pipeline.

## D012 - Leakage-Controlled Chronological K-Means Validation

Status: Approved

Decision:

Keep the accepted full-history seed-42 K=8 result unchanged as a
descriptive baseline. For a separate experiment, split ordered canonical
rows at `floor(0.70 * N)` and `floor(0.85 * N)` into half-open 70/15/15
training, validation, and test intervals. Admit only windows wholly
contained in one interval; count and exclude boundary-crossing windows.
Record the canonical checksum, row bounds, and UTC boundaries.

On the current 33,460-row dataset, cuts are rows 23,422 and 28,441
(2022-05-13T16:00:00Z and 2024-08-28T00:00:00Z); 22,006/4,665/4,724
windows are retained and 118 are excluded. Recompute these snapshot values
from the input rather than hard-coding them.

Reuse D006's per-window first-close normalization. Fit K=8 with the
accepted seed-42 settings on training windows only, persist and freeze the
centroids, then assign validation/test without fitting. Keep new outputs
separate from the global baseline. Calculate 1/3/6-candle close returns
only when target and intervening candles remain H4-contiguous within the
same partition; exclude and count boundary and gap cases. Outcomes do not
influence fitting, preprocessing, assignment, or test-stage decisions.

Report partition/cluster sample sizes, outcome distributions and
exclusions, calendar-year cluster shares, outlier-sensitive summaries,
and non-overlapping-window sensitivity. Compare labels across model runs
using same-window contingency tables and label-invariant adjusted Rand
index, never assumed cluster-ID equivalence. Assess seed stability using
training-only fits with seeds 42–46; seed 42 is primary. Make no
significance or predictive-performance claims.

The full contract and implementation sequence are in the
“Chronological K-Means validation” section of `ARCHITECTURE.md`.

Reason:

The existing global centroids use future historical observations relative
to early windows. Strict row partitions, whole-window containment,
training-only fitting, frozen-centroid assignment, and partition-bounded
outcomes provide a simple chronological descriptive framework without
changing accepted outputs or implying predictive validity.

## D013 - Final Out-of-Sample Outcome Evaluation Protocol

Status: Approved

Decision:

Freeze the final TEST evaluation protocol before any TEST outcome is opened.
The protocol below applies to the frozen training-only seed-42 K=8 model,
its existing TRAIN/VALIDATION outcomes, and the future TEST outcome evaluation.

Primary horizon:

- Use 6 H4 candles (24 hours) as the primary descriptive horizon.
- Use 1 candle (4 hours) and 3 candles (12 hours) only as secondary
  comparisons.
- For every window, use the close-to-close formula
  `(future_close / window_final_close) - 1`.
- Retain the partition-boundary and H4-continuity exclusion rules already
  approved in D012. Report valid and excluded counts for every partition,
  cluster, and horizon.

Primary exact summary fields:

- membership count and cluster share;
- valid outcome count and excluded outcome count;
- arithmetic mean;
- median;
- 5% trimmed mean, removing `floor(n * 0.05)` observations from each tail;
- positive-return percentage, with a return positive only when `> 0`;
- population standard deviation;
- P05, P25, P50, P75, and P95 using linear-interpolation Type 7;
- first and final timestamp coverage.

Benchmarks:

- Overall partition benchmark: all valid windows in TRAIN, VALIDATION, or TEST
  with no cluster filter, using the same horizon and exclusion rules.
- Cluster benchmark: valid windows assigned to the same frozen-model cluster,
  separately for TRAIN, VALIDATION, and TEST.
- Historical benchmark: compare TEST only after final evaluation against
  frozen TRAIN and VALIDATION summaries for the same cluster and horizon,
  while reporting TEST as an untouched descriptive partition.
- The full-history K=8 labels remain a separate exploratory baseline only.
  Do not equate its cluster numbers with chronological cluster numbers.
- Calendar-year (UTC) membership shares and return summaries describe
  historical regime differences. Year groups may be empty or uneven.

Small-cluster conventions:

- Empty cluster: report count zero, valid observations zero, and all return
  statistics as unavailable; do not impute values.
- Fewer than 30 valid observations: report every configured statistic and
  label the cluster `insufficient observations` at that horizon.
- 30–99 valid observations: report every configured statistic and label the
  cluster `limited sample (30-99)`; do not suppress outliers or claim
  significance.
- 100 or more valid observations: report every configured statistic normally.
- These thresholds are descriptive reporting conventions, not significance
  thresholds.

Overlap sensitivity:

- Preserve the raw stride-one overlapping-window summaries as the default
  view.
- Independently, greedily form a non-overlapping episode set within each
  cluster, not globally across clusters.
- Sort candidate windows for the cluster by source start row ascending, then
  `window_id` ascending; accept a window if and only if its half-open source
  row range does not overlap an accepted range.
- Use this same greedy selection at every horizon. Recompute means, medians,
  trimmed means, positive percentages, percentiles, population standard
  deviation, counts, exclusions, and timestamp coverage for the accepted set.
- Use the same source-row rule for TRAIN, VALIDATION, and TEST.
- Feature-window non-overlap reduces dependence between feature episodes but
  does not make overlapping forward outcome intervals independent.

Descriptive classification:

- `stable historical behaviour`: at least 30 valid primary-horizon
  observations in each of TRAIN and VALIDATION for the cluster; arithmetic
  mean, median, and 5% trimmed mean have the same sign; and the TRAIN and
  VALIDATION sign patterns do not reverse at the 24-hour horizon.
- `unstable historical behaviour`: at least 30 valid primary-horizon
  observations are available, but the sign of mean, median, or trimmed mean
  disagrees, or TRAIN and VALIDATION sign patterns reverse. It may also be
  used for large regime differences described in the same-year or overall
  benchmark tables.
- `insufficient observations`: fewer than 30 valid primary-horizon
  observations, or no non-overlapping episodes available for a cluster.
- `sensitive to extreme returns`: the absolute difference between arithmetic
  mean and 5% trimmed mean is at least 0.01 return units (1 percentage point),
  or median and mean disagree in sign. This is a descriptive flag only.
- Large benchmark differences are descriptive if the absolute mean difference
  is at least 0.01 and/or positive-return-rate difference is at least 10
  percentage points, mirroring D012. These are not significance thresholds.
- Do not calculate confidence intervals or statistical significance, and do
  not claim predictive performance, a profitable strategy, or true cluster
  identities.

TEST isolation:

- Do not open, parse, or calculate outcomes from TEST candles until the
  protocol and this decision are frozen and independent protocol verification
  is complete.
- Do not use TEST membership counts or TEST summary values to tune or
  reinterpret the thresholds in this protocol.
- Do not fit, refit, modify, or reassign the frozen model or centroids.
- Do not modify K-Means parameters, split boundaries, or cluster IDs.
- Store all final TEST outputs separately and mark them as final
  out-of-sample descriptive results.

Reason:

This protocol reports a primary 24-hour horizon, comparable secondary and
benchmark summaries, robust and small-sample behavior, and overlap sensitivity
without confusing descriptive consistency with predictive validity or
statistical significance. It also prevents TEST-driven protocol changes.

## D014 - First Autoencoder Representation

Status: Approved

Decision:

Add a small, fully connected PyTorch autoencoder for the accepted normalized
60-candle OHLC windows. Flatten each window in candle-major `[open, high, low,
close]` order to 240 float32 inputs. Use the architecture
`240 -> 128 -> 64 -> 16 -> 64 -> 128 -> 240`; apply ReLU after the 128- and
64-unit encoder layers and 64- and 128-unit decoder layers. Keep the 16-unit
latent layer and 240-unit output linear. Train with mean squared error over
all 240 values and Adam (`lr=0.001`).

Use batch size 256, at most 200 epochs, and validation-loss early stopping
with patience 15, `min_delta=1e-6`, and restoration of the best validation
checkpoint. Seed Python, NumPy, PyTorch, and the shuffled training sampler
with 42. Train on CPU with deterministic PyTorch algorithms and one CPU
thread. Keep the final partial batch.

Use the accepted D012 chronological partitions and D006 normalized inputs
unchanged: divide each candle's OHLC by that window's first candle close,
preserving 60 candles and `[open, high, low, close]` order; exclude volume.
Fit model parameters using TRAIN only. Use VALIDATION only for early stopping
and selection of the best checkpoint. TEST is excluded from training, tuning,
early stopping, and architecture selection. Do not modify canonical data,
normalized windows, split artifacts, or accepted K-Means outputs; place new
model artifacts separately under
`data/processed/autoencoder_16/`.

Save a PyTorch checkpoint containing the model state dictionary and run
metadata: architecture/configuration, seed and deterministic settings,
selected epoch and validation loss, Python/PyTorch/NumPy/scikit-learn/
threadpoolctl versions, CPU details, input and manifest SHA-256 hashes,
partition boundaries and window counts, and feature/normalization
definitions. Record the exact CPU PyTorch build used; target Python 3.12.1,
PyTorch 2.6.0, NumPy 1.26.4, and scikit-learn 1.9.1 for the initial
implementation environment.

The encoder returns one 16-dimensional vector per input window. Save vectors
with their `window_id` and partition in a separate deterministic artifact,
preserving input order. Validate the 60-by-4 shape, feature order, IDs,
source hashes, and finiteness before training and inference; fail with the
affected window ID on non-finite input or output. Reproduce inference from
the saved checkpoint/configuration using CPU, `eval()` mode, and no gradients.

Report training and validation reconstruction MSE for the best checkpoint,
plus fixed, identified TRAIN and VALIDATION reconstruction examples. Verify
latent shape and finite values. Latent similarity uses unscaled Euclidean
distance in 16 dimensions. Reconstruction quality and latent similarity are
descriptive representation measures, not evidence of predictive usefulness.

Keep the existing 240-feature Euclidean and K=8 K-Means results unchanged.
Any later comparison must use shared eligible window IDs and consistent
overlap exclusions. Fit any K-Means on latent vectors on TRAIN only and
assign held-out partitions with frozen centroids. Do not treat the previously
examined D013 TEST outcomes as a fresh untouched holdout; predictive
generalisation claims require a suitable new, untouched evaluation period.

Reason:

This symmetric, compact baseline tests whether the accepted OHLC windows can
be represented in 16 dimensions without introducing indicators, extra
timeframes, or changes to accepted pipelines. Training-only fitting and
validation-only selection preserve the chronological separation.

Implementation sequence:

1. 4B-2: Implement the model and deterministic configuration; test layer
   dimensions, forward output shape, and checkpoint round-trip.
2. 4B-3: Train from TRAIN and early-stop on VALIDATION; test data isolation,
   loss reporting, and best-checkpoint restoration.
3. 4B-4: Extract TRAIN and VALIDATION latent vectors with IDs; test 16-value
   output, ordering, provenance, and non-finite rejection.
4. 4B-5: Verify reconstruction and latent artifacts against source windows
   and saved inference configuration, without accessing TEST outcomes.

## D015 - 240D Versus 16D Representation Comparison

Status: Approved

Decision:

Compare the accepted 240-feature representation and frozen 16-dimensional
autoencoder latents on the exact accepted D012 TRAIN and VALIDATION windows:
22,006 TRAIN and 4,665 VALIDATION (26,671 total). Derive membership from the
accepted manifest and verify the same ordered IDs are present in all four
methods. Fail on missing, extra, or non-finite rows; never silently intersect
the cohorts. Do not load TEST data or outcomes. Keep the accepted 240D
seed-42 K=8 model unchanged. Fit the 16D K=8 model on TRAIN latents only,
using the accepted K-Means seed-42 configuration, then assign VALIDATION
using frozen centroids.

Similarity:

- Use the same candidate pool (all shared TRAIN/VALIDATION IDs) and the same
  query IDs in both spaces. Initialize one
  `numpy.random.default_rng(42)`, sort IDs within each partition, select up
  to 256 without replacement from TRAIN then VALIDATION, sort each selected
  list, and persist the IDs.
- Exclude the query and candidates with overlapping half-open source-row
  ranges. Build each top-10 list greedily, rejecting candidates overlapping
  an already-selected neighbour; order by distance, then `window_id` as in
  D008. Report top-10 Jaccard overlap between spaces and mean per-query
  Spearman rank correlation (average ranks for ties) over the common
  eligible candidate pool.
- Repeat retrieval as a temporal-neighbour sensitivity analysis, additionally
  excluding candidates whose non-overlapping source-row gap (rows between
  the two half-open ranges) from the query is less than 60. Apply identical
  rules in both spaces.
- Report per-space distance quantiles and, per query, the nearest eligible
  distance divided by the median eligible distance; summarize these ratios
  across queries. Never compare raw distance magnitudes across
  representations. Measure
  encoder inference, search latency, and stored representation size
  separately on the same CPU/thread configuration; report median latency
  across five timed runs after warm-up.

Clustering and representation:

- Report cluster counts and shares by partition. Report mean squared
  within-cluster distance per feature and the within-cluster sum-of-squares
  fraction of total sum of squares, separately per representation.
- Assess seed stability with evaluation-only TRAIN fits for seeds 42–46 in
  each space using the D012 K-Means settings (`K=8`, `n_init=10`,
  `max_iter=300`, `tol=1e-4`, k-means++/Lloyd, one native thread); report
  pairwise ARI on TRAIN and on VALIDATION assignments from each frozen fit.
  Do not overwrite or replace the accepted 240D model. Compare the primary
  fits with a contingency table and label-invariant ARI; use a maximum-
  overlap one-to-one mapping for presentation only. Cluster numbers have no
  cross-model identity. Report TRAIN/VALIDATION cluster sizes and shares plus
  per-cluster nearest-centroid distance distributions and validation share
  shifts; never refit on VALIDATION.
- Report D014 TRAIN/VALIDATION reconstruction MSE, latent per-coordinate
  variance and effective rank `exp(-sum(p * ln(p)))`, where `p` is each
  covariance eigenvalue divided by their sum; also report effective rank
  divided by representation width. The 240D identity representation has
  zero reconstruction error by definition; report it as the lossless
  reference, not as a learned model. Reconstruction error is in the shared
  normalized input units; latent distance, variance, and unnormalised
  compactness are not directly comparable across dimensions. Compactness
  ratios and normalized effective rank are dimensionless descriptive
  comparisons, not evidence of superior clusters.

Historical outcomes and interpretation:

- Reuse accepted window-level outcomes and apply D013 unchanged: horizons
  6/24h primary and 1/4h plus 3/12h secondary, partition-bounded continuity
  exclusions, summary fields, small-sample labels, and raw plus
  within-cluster non-overlap views. Report each model's own cluster
  summaries and the same unclustered TRAIN/VALIDATION partition benchmarks.
  Keep the comparison cohort fixed regardless of outcome availability, and
  report valid/excluded counts. Any cluster alignment is membership-only and
  for presentation, never outcome-selected. Do not access or regenerate TEST
  outcomes.
- Assess retrieval, clustering, compression, and historical consistency as
  separate questions; do not combine them into a single score or claim
  predictive usefulness. More consistent historical outcomes means only
  descriptive D013 TRAIN-versus-VALIDATION consistency under each model's
  own assignments. Without relevance labels, retrieval overlap/rank
  agreement describe concordance, not which representation retrieves better;
  report any speed or storage advantage separately. Judge compression by
  latent width together with reconstruction distortion, clustering by
  stability/agreement/compactness, and outcome consistency by D013 summaries
  only.

Implementation sequence:

1. **4C-1 — Freeze comparison cohort and queries:** validate manifest
   membership, exact counts/IDs, provenance, and deterministic query IDs;
   test that TEST is excluded.
2. **4C-2 — Compare similarity:** implement shared candidate filtering,
   distinct top-10 lists, ranking/overlap, distance summaries, temporal-gap
   sensitivity, and timed cost reporting.
3. **4C-3 — Compare clustering:** fit only the new 16D TRAIN K-Means,
   assign VALIDATION, report size/stability/ARI/compactness; preserve all
   accepted 240D outputs.
4. **4C-4 — Compare descriptive quality and outcomes:** summarize D014
   reconstruction/latent variation and apply D013 to TRAIN/VALIDATION only.
5. **4C-5 — Independently verify:** verify cohort equality, deterministic
   queries, overlap/tie behavior, frozen assignment, label invariance,
   D013 fields, and TEST isolation using TRAIN/VALIDATION and synthetic
   fixtures only. Do not begin Phase 2.

Remaining risks: the autoencoder checkpoint was selected using VALIDATION;
stride-one windows and forward outcomes are dependent; temporal-gap
exclusion is a sensitivity view, not a way to create independent samples;
and no untouched holdout remains for this comparison. All results are
descriptive.

## D016 - Phase 2A-1 Walk-Forward Protocol

Status: Approved by Lead for Task 2A-1

Use the existing D012 TRAIN and VALIDATION partitions, with five consecutive
equal-row VALIDATION blocks by default. Initially train on eligible TRAIN
windows, then expand with earlier VALIDATION windows only after their labels
are available. Require evaluation windows and targets to remain inside their
block; exclude training feature overlap with the block and purge targets at
or after the block start. Retain the D012 partition-boundary and continuity
rules for all labels. Support horizons 1, 6, and 24 candles.

Use raw or stateless per-window features only until a future task explicitly
fits learned transformations independently at each cutoff. Do not reuse the
accepted full-TRAIN K-Means or validation-selected autoencoder as historical
fold-time model states. The framework does not train a model or evaluate TEST.
VALIDATION is consequently a rolling evaluation period rather than an
untouched holdout; overlapping samples are dependent.