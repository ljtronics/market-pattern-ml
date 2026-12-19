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

### Chronological K-Means validation

The accepted seed-42 K=8 model fitted on all 31,513 windows remains the
historical descriptive baseline and its outputs are not modified. A separate
experiment provides chronological, leakage-controlled descriptive
assignments.

#### Split contract

Read the canonical candles in their validated ascending `timestamp_open`
order. For `N` canonical data rows (excluding the CSV header), set
`b1 = floor(0.70 * N)` and `b2 = floor(0.85 * N)`. Define the training,
validation, and test source-row intervals as `[0, b1)`, `[b1, b2)`, and
`[b2, N)`. Store the canonical SHA-256, zero-based interval bounds, and UTC
timestamps of the first row in each interval and the final exclusive candle
close in experiment provenance. These proportions are of observed candle
rows, not elapsed calendar time; missing intervals remain missing.

Assign a manifest window to a partition only if its full half-open source
range `[source_start_row, source_end_row_exclusive)` is contained in that
partition's row interval. Exclude and report windows that cross a boundary.
This keeps feature candles disjoint across partitions. Sliding windows may
overlap one another within a partition; preserve them for the baseline, but
report raw counts separately from non-overlapping episode counts.

Within-partition feature-window overlap is dependence between samples, not
by itself future-outcome leakage. Leakage occurs if future outcome candles
enter a feature or fitted preprocessing/model input, or if an outcome target
crosses its assigned partition. The window and outcome rules below prevent
those cases.

For the current 33,460-row canonical file, row intervals are `[0, 23422)`,
`[23422, 28441)`, and `[28441, 33460)`. The validation and test partitions
begin at `2022-05-13T16:00:00Z` and `2024-08-28T00:00:00Z`, respectively.
Training begins at `2011-09-01T04:00:00Z`; the final exclusive close is
`2026-12-13T04:00:00Z`. The current manifest
contains 22,006, 4,665, and 4,724 whole feature windows in those partitions,
respectively, with 118 crossing windows excluded. These are derived
snapshot values, not constants; recalculate and record them from the
checksummed canonical input and manifest.

#### Features and model

Reuse D006 normalization unchanged: divide each candle's OHLC by that
individual window's first close. It uses no global or cross-window
statistics, so validation and test normalization requires no fitted
statistics. Do not change the normalized dataset or accepted outputs. Any
future transformation with learned parameters must fit on training windows
only and be frozen before held-out assignment.

Fit K-Means with K=8 on training windows only, using the accepted seed-42
configuration (`n_init=10`, `max_iter=300`, `tol=1e-4`, k-means++/Lloyd,
one native thread). Persist centroids, model settings, and input provenance
separately from `data/processed/kmeans_k8/`. Use that fitted model's frozen
centroids to assign train, validation, and test windows; no held-out
partition may be used for fitting or centroid updates. The training
assignments are produced by the fitted model; validation and test use
prediction/nearest-centroid assignment only.

#### Partition-bounded outcomes

For a window with source rows `[s, e)`, use the close at `e - 1` as the
baseline. At horizons `h = 1, 3, 6`, calculate
`close[e + h - 1] / close[e - 1] - 1`. Accept the outcome only when the
target row is within the same partition and every intervening
`timestamp_open` advances by exactly 14,400 seconds. Never skip or fill a
missing H4 candle. Persist valid outcomes and exclusions separately from
canonical candles and record exclusion counts by horizon and reason
(partition/end boundary or missing H4 interval). A training outcome that
would reach validation is excluded; validation and test outcomes likewise
cannot cross their own partition ends.

Outcome values are downstream descriptive labels, never K-Means features,
fit inputs, normalization inputs, or grounds for changing centroids. Do not
use validation or test outcome summaries to fit or tune this experiment.
If later work introduces choices informed by validation, declare those
choices before opening the test outcomes; test remains the final untouched
descriptive partition.

#### Reporting and comparison

For each partition and frozen-model cluster, report feature-window count and
share, non-overlapping episode count, outcome valid/excluded counts, and
return mean, median, positive-return percentage, population standard
deviation, quantiles (at least P05/P95), and a 5%-trimmed-mean sensitivity.
Include calendar-year cluster shares and timestamp coverage to make regime
composition visible. Preserve raw overlapping-window summaries, but show
non-overlapping-window sensitivity separately; adjacent outcomes also
overlap, so neither count represents independent samples. Small clusters
and outliers must remain visible through counts and robust summaries; do
not suppress them or imply significance.

Cluster IDs are arbitrary per fit. Do not equate chronological cluster
numbers with the existing global cluster IDs 0–7. On shared window IDs,
show a contingency table and adjusted Rand index (label-permutation
invariant) as descriptive agreement measures; the globally fitted labels
are not leakage-free. Report outcome summaries under each model's own
cluster assignments rather than claiming matched cluster identities.
Assess seed stability with pairwise adjusted Rand index for K=8 fits using
seeds 42–46 on training windows only; seed 42 is the primary run, and
validation/test outcomes do not choose a seed. Report held-out cluster
sizes and assignment-distance summaries to describe temporal changes
without refitting on those periods. Make no statistical-significance or
predictive-performance claims.

#### Developer implementation sequence

1. Add a deterministic split planner that derives row boundaries,
   timestamps, and source provenance; test flooring, half-open ranges, and
   small/empty boundary cases.
2. Select whole manifest windows by source-row containment, count purged
   boundary windows, and test that no feature rows are shared across
   partitions, including around missing-candle gaps.
3. Fit the seed-42 model on training windows only, persist its centroids and
   metadata separately, and assign each partition without refitting; test
   fit input membership and frozen-centroid assignments.
4. Add horizon outcome generation with partition bounds and H4 continuity;
   test horizons 1/3/6, boundary censoring, gaps, and end-of-data exclusions.
5. Add descriptive summaries and historical-baseline comparison/stability
   reports (counts, robust return metrics, annual shares, contingency/ARI,
   and non-overlap sensitivity); test label permutation invariance and
   overlapping-interval handling.

### Final out-of-sample evaluation protocol

Primary output:

- The 24-hour horizon (horizon 6) is the primary descriptive table.
- Horizon 1 and horizon 3 are secondary comparison columns in the same
  partition/cluster output rather than separate performance claims.
- For each partition and cluster, output membership count/share, valid and
  excluded outcome counts, arithmetic mean, median, 5% trimmed mean,
  positive-return percentage, population standard deviation, P05/P25/P50/
  P75/P95, and UTC timestamp coverage.
- For each partition, also output an unclustered overall distribution using
  the identical horizon and exclusion rules.

Benchmarks and historical comparison:

- Overall partition returns, cluster-conditioned returns, and frozen TRAIN/
  VALIDATION summaries are benchmarked against the same horizon and valid-
  observation rules. Cluster IDs remain fit-local and are not assumed to
  describe the same market regime across fits.
- Calendar-year cluster shares and cluster return summaries are the historical
  regime-difference view.
- TEST comparisons against TRAIN/VALIDATION occur only after TEST outcomes
  have become eligible for final evaluation.

Small-cluster and overlap handling:

- Empty clusters remain explicit rows with unavailable return fields.
- Fewer than 30 valid observations receive the insufficient label; 30–99
  receive the limited-sample label. Both rules are reporting conventions,
  not significance thresholds.
- For the within-cluster non-overlapping sensitivity view, sort within each
  cluster by source start row and then window ID, then greedily accept
  pairwise source-range-disjoint windows. Recalculate all summary fields.
- Raw overlapping summaries are retained because stride-one feature windows
  are dependent. Non-overlap sensitivity never converts observations into
  independent forward outcomes.

Descriptive criteria and isolation:

- Stability, instability, insufficient-observation, and extreme-return
  sensitivity labels follow D013. Large differences and sample thresholds
  are descriptive conventions only.
- No significance test or predictive-performance claim is permitted.
- TEST output data is not accessed during protocol implementation or
  independent verification. Protocol verification uses TRAIN/VALIDATION,
  fixtures, or synthetic data only.

#### Final implementation plan

1. Protocol implementation: add the reporting contract only after the
   existing frozen model and TRAIN/VALIDATION artifacts are fixed. Implement
   deterministic summary, benchmark, small-cluster, calendar-year, and
   within-cluster non-overlap logic without reading TEST outcomes or changing
   model code.
2. Independent protocol verification: review hashes and diffs, run synthetic
   fixtures and TRAIN/VALIDATION-only checks, verify horizon formulas,
   percentile/trimmed-mean rules, empty and small cluster rows, deterministic
   greedy overlap selection, exclusions, and TEST isolation. Do not inspect
   TEST return statistics.
3. Final TEST outcome evaluation: after independent verification is signed off,
   add the frozen TEST outcome calculation and report only the D013 fields and
   comparisons. No model or protocol retuning is allowed in this phase.

### First autoencoder representation

The first learned representation is a CPU-trained PyTorch fully connected
autoencoder over the existing D006 normalized windows. It consumes exactly
60 candles × 4 OHLC values, flattened candle-major in `[open, high, low,
close]` order (240 float32 values). Each candle's OHLC is divided by that
window's first candle close; volume is excluded and the first normalized
close is 1.0. It does not change canonical data, normalization, chronological
partitions, or accepted K-Means artifacts.

#### Model and training contract

Use `240 -> 128 -> 64 -> 16 -> 64 -> 128 -> 240`. Apply ReLU after the
128- and 64-unit encoder layers and 64- and 128-unit decoder layers. The
16-dimensional latent layer and output layer are linear; a bounded output
activation is inappropriate because normalized OHLC values are not bounded
above by one. Train with elementwise mean squared error averaged across
features and samples, using Adam at learning rate `0.001`.

Use TRAIN windows only for gradient updates. Shuffle TRAIN with a seeded
sampler; keep the final partial batch. VALIDATION is evaluated without
gradients after each epoch and is used only for early stopping and checkpoint
selection. Use batch size 256, maximum 200 epochs, patience 15, minimum
validation-loss improvement `1e-6`, and restore the best validation
checkpoint. No TEST data or outcomes may influence training, tuning,
stopping, or architecture decisions.

Use seed 42 for Python, NumPy, PyTorch, and the training sampler. Enable
PyTorch deterministic algorithms, CPU execution, and one CPU thread. Capture
the CPU and exact dependency versions because deterministic operations do
not guarantee bit-identical results across different software or hardware.
Initial implementation target: Python 3.12.1, CPU PyTorch 2.6.0, NumPy
1.26.4, and scikit-learn 1.9.1; record the exact installed versions,
including threadpoolctl, in each run.

#### Inputs, artifacts, and inference

Read the accepted normalized-window representation and select windows wholly
contained in the D012 TRAIN and VALIDATION intervals. Retain the accepted
window IDs and source-row provenance. Verify the input checksum against the
manifest and assert 60 ordered OHLC quadruples per window before flattening.
Do not rewrite or copy modified data into canonical or accepted output files.

Write new artifacts only under `data/processed/autoencoder_16/`. The
checkpoint must include the model `state_dict` and run metadata: architecture,
training settings, seed/deterministic settings, best epoch and validation
loss, exact dependency versions and CPU details, canonical/manifest/
normalized-input hashes, partition row boundaries, feature order, and
normalization definition. Keep human-readable metadata alongside the
checkpoint. Inference loads that checkpoint, checks input provenance and
feature ordering, calls `eval()` under no-gradient execution on CPU, and
fails with the associated window ID if any input, reconstruction, or latent
value is non-finite.

The encoder emits exactly 16 float32 values per window. Persist latent
vectors with `window_id` and partition in a deterministic, separate artifact,
in input order. The initial extraction covers TRAIN and VALIDATION. Do not
access TEST outcomes for training or validation of this representation.

#### Evaluation and later baseline comparison

For the best checkpoint, report average feature-wise reconstruction MSE on
TRAIN and VALIDATION, with the metric definition and sample counts. Include
preselected TRAIN and VALIDATION window IDs with original and reconstructed
60 × 4 sequences (or equivalent aligned values), not examples selected
because they look favorable. Verify reconstruction shape, 16-dimensional
latent shape, ID alignment, feature order, and finite values. These checks
and reconstruction metrics describe representation fit only; they do not
establish predictive utility.

Later compare the four methods on shared eligible windows:

- A. Existing 240-feature Euclidean distance, preserving D007/D008 ordering,
  tie-breaking, and source-range overlap exclusions.
- B. Existing 240-feature K=8 K-Means outputs, unchanged; where a
  chronological comparison is needed, use the D012 TRAIN-fitted frozen
  model and its assignments.
- C. Euclidean distance between 16-dimensional encoder outputs, with the
  same query-window and source-range exclusions as A.
- D. K=8 K-Means fitted only on TRAIN latent vectors, then frozen for
  VALIDATION assignment.

The approved comparison contract, fairness rules, and implementation
sequence are in DECISIONS.md, D015.

#### Implementation sequence

1. **4B-2 — Autoencoder implementation:** define the model/configuration and
   checkpoint interface; test dimensions, forward shape, and checkpoint
   round-trip.
2. **4B-3 — Training and reconstruction:** train on TRAIN, select by
   VALIDATION, and report losses/examples; test isolation and best-state
   restoration.
3. **4B-4 — Latent extraction:** save TRAIN/VALIDATION vectors with IDs;
   test dimensions, order, provenance, and finite-value checks.
4. **4B-5 — Representation verification:** independently verify saved
   reconstructions/latents against source windows and checkpoint metadata
   without using TEST outcomes.

### 240D versus 16D comparison (Week 4C)

Follow D015; use only the accepted D012 TRAIN and VALIDATION windows
(22,006 and 4,665; 26,671 total). Require exact window-ID and order equality
across all four methods. Do not read TEST data or outcomes, alter accepted
240D models, or use outcomes to filter windows. Keep the four method outputs
separate.

For similarity, use all shared windows as the candidate pool and the same
deterministic seed-42 sample of up to 256 query IDs per partition. Sort
partition IDs; initialize one `numpy.random.default_rng(42)` and sample
without replacement from TRAIN then VALIDATION; sort and persist each sample.
Exclude the query and overlapping source ranges; greedily return ten mutually
non-overlapping neighbours, ordered by distance then `window_id`. Report
top-10 Jaccard overlap, mean Spearman rank correlation across common
candidates, per-space distance quantiles, and the per-query nearest eligible
distance/median eligible distance ratio summarized across queries. Repeat
with a 60-source-row minimum gap (rows between the two
half-open ranges) from the query to expose near-temporal-neighbour
sensitivity. Time encoder inference and search separately on the same
CPU/thread setup; report median of five post-warm-up runs and representation
storage size. Raw distance magnitudes are not cross-space comparable.

Fit the new K=8 latent model on TRAIN only with the accepted seed-42
configuration (`n_init=10`, `max_iter=300`, `tol=1e-4`, k-means++/Lloyd,
one native thread); assign VALIDATION with frozen centroids. Report cluster
sizes and shares, validation share shifts and per-cluster nearest-centroid
distance distributions, within-cluster mean squared distance per feature,
and the within-cluster/total sum-of-squares ratio. The 4C-3 small-cluster
flag (partition share strictly below 1%) is a
descriptive reporting convention only; it does not affect cluster assignments,
D013 classifications, model comparisons, or evaluation conclusions. D013
small-sample labels are separate. For each representation,
evaluate training-only seed 42–46 fits without replacing the accepted 240D
result; report pairwise ARI on TRAIN and frozen VALIDATION assignments.
Compare primary assignments by
contingency table and label-invariant ARI. Any maximum-overlap label mapping
is presentation-only. Report D014 restored-checkpoint evaluation reconstruction
MSE from the accepted checkpoint metadata, latent coordinate
variances and effective rank `exp(-sum(p * ln(p)))`, where `p` is each
covariance eigenvalue divided by their sum; also report effective rank divided
by representation width. Report cluster compactness separately. Treat the
240D identity representation's zero reconstruction error as a lossless
reference. Reconstruction MSE uses the same normalized input units; raw latent
distances and dimension-dependent variances/compactness are not directly
comparable.

Reuse accepted outcomes with D013's unchanged horizons, partition-boundary
and continuity exclusions, summary fields, small-sample conventions, and
overlap sensitivity. Report each model's own clusters and identical
unclustered TRAIN/VALIDATION partition benchmarks; keep the window cohort
fixed regardless of outcome availability and report valid/excluded counts.
Perform no TEST outcome calculation. With no relevance labels, retrieval
overlap/rank agreement measures concordance, not which space retrieves
better; report computational advantages separately. Assess compression by
latent width and reconstruction distortion, clustering by stability,
agreement and compactness, and outcome consistency by D013 summaries.
Treat these as separate descriptive questions, not predictive claims or a
combined score.

#### Developer implementation sequence

1. **4C-1 — Shared cohort:** validate checksummed TRAIN/VALIDATION manifest
   IDs/counts and persist deterministic query IDs; test equality and TEST
   exclusion.
2. **4C-2 — Similarity comparison:** implement common candidate/query rules,
   overlap handling, ranking/overlap metrics, distance summaries, temporal
   sensitivity, and cost measurements.
3. **4C-3 — Clustering comparison:** fit latent K-Means on TRAIN, assign
   VALIDATION, and report sizes, stability, label-invariant agreement, and
   compactness without modifying accepted 240D artifacts.
4. **4C-4 — Representation and outcomes:** report D014 quality/variation
   metrics and D013 TRAIN/VALIDATION descriptive outcomes.
5. **4C-5 — Independent verification:** verify deterministic sampling,
   shared IDs, overlap/tie rules, frozen assignments, label invariance,
   outcome parity, and TEST isolation with synthetic and TRAIN/VALIDATION
   data only. Do not begin Phase 2.

### Phase 2A-1 walk-forward framework

The approved initial protocol divides the existing VALIDATION row interval
into five consecutive equal-row blocks using integer floor boundaries. Each
fold trains on eligible TRAIN and earlier VALIDATION windows. Training
windows and their partition-bounded labels must finish strictly before the
block's first row; evaluation feature windows and their targets must be fully
inside that block. Fold count and horizons are configurable; supported
horizons are 1, 6, and 24 H4 candles. The last close-to-close return uses
`close[e + h - 1] / close[e - 1] - 1`, excluding H4 gaps and partition
boundaries. Insufficient folds fail instead of silently disappearing.

Run `python -m src.walk_forward` to write the separate JSON manifest under
`data/processed/walk_forward_2a_1/`. The command refuses to overwrite an
existing manifest. It verifies the complete canonical file's SHA-256 as raw
bytes, but parses candles only through the VALIDATION boundary; no TEST
outcomes are opened or calculated. Manifests include input and ordered
window-ID hashes, cutoffs, counts, and leakage checks. `load_inputs` and
`generate_folds` expose the corresponding sample IDs, source ordinals, and
returns for downstream research. Neither clusters nor fitted model states
are included in a sample.

This milestone fits no preprocessing or model. Only raw or independently
first-close-normalized windows are suitable without per-fold fitting. Any
future learned transformation must be fitted afresh on information available
at the fold cutoff; the accepted 16D checkpoint and fitted K-Means states are
not fold-time representations. Evaluation returns must be withheld from
fitting and prediction until their target candles have closed. Within-fold
overlapping windows and labels remain dependent: sample counts are not
independent episode counts. Later folds use earlier VALIDATION labels, so
VALIDATION is a rolling evaluation period, not an untouched holdout. D014
also records that the previously examined TEST period is not a fresh holdout.

#### Naive predictive baselines (Phase 2A-2)

Run `python -m src.naive_baselines` to evaluate zero-return, fold-training
historical-mean, and fold-training positive-rate baselines against the accepted
`walk_forward_2a_1/folds.json` manifest. The implementation verifies the
manifest against regenerated Phase 2A-1 fold records and requires exact
provenance and ordered eligible window IDs. Statistics are fit separately for
each fold and horizon using eligible training labels only. The optional fixed
0.5 probability forecast is reported as a no-skill reference.

Outputs are isolated under `data/processed/walk_forward_2a_2/`: per-sample
predictions, per-fold/horizon metrics, reproducibility metadata, and a concise
report. Directional accuracy excludes zero realised returns; zero predictions
are incorrect for nonzero realised returns. Returns equal to zero are
non-positive for classification. Log loss clips probabilities to
`[1e-15, 1 - 1e-15]`. Metrics describe the rolling VALIDATION period, not an
untouched holdout; overlapping samples are dependent. Input candles are parsed
only through VALIDATION, and TEST outcomes are not accessed.

#### Cluster-conditioned predictive baselines (Phase 2A-3)

Run `python -m src.cluster_predictive_baselines` after the accepted fold and
naive baseline outputs exist. It reconstructs the existing first-close
normalized 60-by-4 OHLC representation from canonical TRAIN and VALIDATION
rows, using the same normalization function. For each cutoff, one new K=8
K-Means model is fitted on feature windows ending by that cutoff, without
using labels or Phase 1 cluster assignments. Its centroids are frozen for
all horizons and evaluation samples in that block.

Each cluster's mean return and positive-return fraction use only eligible
training labels for the corresponding horizon. Clusters with fewer than 30
labels, and legitimately unavailable evaluation assignments, fall back to
fold-wide training statistics; invalid features fail validation. Saved
baseline predictions must match the regenerated evaluation IDs, outcomes,
and training statistics exactly. Outputs under
`data/processed/walk_forward_2a_3/` include predictions, cluster counts and
statistics, fallback counts, baseline comparison metrics, provenance, and a
descriptive report. Reading the entire canonical dataset as raw bytes solely
for its SHA-256 provenance checksum is permitted. Parsing TEST candles,
loading TEST features or assignments, and calculating TEST outcomes are
prohibited. TEST information must not be used for fitting, prediction,
evaluation, tuning, or model selection. The rolling-validation and
dependent-window limitations above continue to apply.

### Walk-forward Ridge baseline (Task 2A-4)

`python -m src.ridge_predictive_baseline` evaluates independent Ridge
regressions for each accepted fold and horizon. Each StandardScaler and
Ridge model is fitted only on eligible training windows and labels; features
are the accepted first-close-normalized 60 x OHLC representation. Ordered
evaluation cohorts and outcomes must match both earlier baselines. Outputs
in `data/processed/walk_forward_2a_4/` include predictions, return metrics,
configuration, provenance, and a comparison report. Pooled comparisons use
the saved evaluation occurrences, by horizon and across horizons; RMSE pools
squared errors and directional accuracy excludes zero realised returns. TEST
features and outcomes are not parsed; full-file raw-byte hashing is only for
provenance.

### ML rule

The canonical dataset contains market observations only.
ML-derived information such as returns, indicators, volatility,
normalised prices, embeddings, cluster IDs, future returns,
classifications, and model predictions must NOT be written into the
canonical market dataset. These belong in separate feature, label,
or model-output datasets. This separation reduces accidental
future-data leakage and keeps the underlying market observations
reproducible.