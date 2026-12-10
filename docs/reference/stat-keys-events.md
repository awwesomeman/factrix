---
title: Stat keys for event and hit-rate metrics
---

!!! abstract "Answers"
    `metadata` keys of the event-study and hit-rate metrics: `caar`, `bmp_z`, `corrado_rank`, hit rates, `event_*`, `clustering_hhi`, `mfe_mae`.
    See [Stat keys by metric](stat-keys-by-metric.md) for key roles and the cross-metric summary.

## `caar` family (`factrix.metrics.caar`)

### `caar`

- *primary*: `p_value` — non-overlapping `t` on per-event-period CAAR.
  `value`, `stat`, `p_value` and `n_obs` all describe the event-spaced
  subsample (`n_obs_axis = "events"`, the shared event-battery token).
- **`value` is per period.** It is `CAR / h`, inherited from
  `compute_forward_return`'s `/ forward_periods` normalisation, not the
  cumulative abnormal return the name suggests. Multiply by
  `EvaluationResult.forward_periods` for the cumulative quantity; do not use
  `overlap_periods`, which can be smaller on a coarse evaluation grid.
- *descriptive*: `n_event_periods` (number of periods with an event),
  `total_events` (underlying events behind the portfolio),
  `n_event_periods_sampled`, `mean_caar_full` / `n_event_periods_full`
  (the full per-period series, for reference),
  `n_event_periods_dropped_non_finite` (non-finite `caar` periods dropped
  before spacing), `n_events_dropped_non_finite` (events with a non-finite
  return or factor dropped by `compute_caar`),
  `n_events_overlapping` / `n_events_sampled` (removed by, and surviving,
  the non-overlap spacing pass; a non-zero removal fires
  `EVENT_WINDOW_OVERLAP`), `n_events_dropped_no_estimation_window`,
  `return_scale` (`per_period_simple` on the standard pipeline,
  `supplied_abnormal_return` for a caller-supplied abnormal-return column, or
  `unspecified` for a hand-built CAAR frame), `event_weighting` (`sign`,
  `factor_magnitude`, or `unspecified`), `abnormal_return_model` and
  `estimation_window_event_share` (carried up
  from `compute_caar`; the share of each tested event's estimation window
  that lies inside other events' forward windows — above
  `ESTIMATION_WINDOW_EVENT_SHARE_WARN` the mean-adjusted model's abnormal
  returns are negatively correlated and the test is conservative, which
  `ESTIMATION_WINDOW_CONTAMINATED` records; measured 4.7 / 2.3 / 5.0% size at
  h = 1 / 5 / 21 on 20 assets, 0.0% on one asset at h = 21),
  `warning_codes` (conditional, e.g. `FEW_EVENTS`; `SPARSE_MAGNITUDE_WEIGHTED`
  when the sparse factor is mixed-sign and not a clean ±1 ternary;
  `NON_FINITE_INPUT_DROPPED` when `compute_caar` dropped event rows).

### `bmp_z`

Boehmer-Musumeci-Poulsen standardised-abnormal-return cross-sectional
`z` test, with optional Kolari-Pynnönen clustering adjustment.

- *primary*: `p_value`.
- *descriptive*: `n_events`, `n_event_periods` (distinct event periods —
  the effective sample once events cluster; `FEW_EVENTS` fires on it when
  below `MIN_EVENTS_WARN` and events share periods, and on the raw event
  count when it is below `MIN_EVENTS_WARN × overlap_periods`),
  `n_events_overlapping` / `n_events_sampled` (removed by, and surviving,
  the per-asset non-overlap spacing pass; a non-zero removal fires
  `EVENT_WINDOW_OVERLAP`), `abnormal_return_model` / `estimation_window` /
  `estimation_window_source` / `estimation_window_lag` (the abnormal-return
  model behind the SAR numerator: `mean_adjusted` on the one-bar returns of
  `price` over the same window as the vol, lag `0`, or on lagged
  `forward_return` rows without `price`; `market_adjusted_supplied` when
  the panel carries `abnormal_return`), `estimation_window_event_share`
  (share of the tested events' estimation windows inside other events'
  forward windows; above `ESTIMATION_WINDOW_EVENT_SHARE_WARN` the
  mean-adjusted `z` is conservative and `ESTIMATION_WINDOW_CONTAMINATED`
  fires — measured 4.3 / 3.7 / 0.3% size at h = 1 / 5 / 21 on 20 assets,
  nominal 5%; the model is also not robust to heavy skew at h > 1, 18% at
  h = 5 on a lognormal null, where `corrado_rank` holds 4.3%), `n_dropped`
  (= `n_dropped_no_vol` + `n_dropped_non_finite_return`), `std_sar`,
  `estimation_window`, `include_prediction_error_variance`,
  `vol_source` (`"price"` or `"forward_return"`), `vol_estimation_lag`
  (rows the fallback std is lagged so its window ends before the event;
  `0` on the price path).
- *descriptive* (conditional, KP applied): `kolari_pynnonen_r` (one-way
  ANOVA ICC(1)), `kolari_pynnonen_n_eff`, `kolari_pynnonen_r_source`,
  `kolari_pynnonen_applied`, `kolari_pynnonen_scaling` (the design-effect
  deflator `1/sqrt(1+(n_eff-1)r)`), `stat_uncorrected`.

## `corrado` (`factrix.metrics.corrado_rank`)

### `corrado_rank` (emits `MetricResult.name = "corrado_rank"`)

- *primary*: `p_value` — Corrado nonparametric rank `z`.
- *sample*: `n_event_periods` — distinct event periods surviving the
  per-asset non-overlap spacing pass, and the sample behind
  `stat` / `p_value` / `n_obs` (axis `events`). Same-period events are
  averaged into one observation before the test, so the event period is the
  unit of inference and within-period clustering lands in the denominator.
- *descriptive*: `n_events` (raw event rows — `n_event_periods` times the mean
  events per period, **not** the test's sample size), `events_per_period_mean`,
  `events_per_period_max` (clustering profile; read them together with
  `clustering_hhi`), `n_pairs_total` (finite return cells behind the ranks),
  `n_events_dropped_non_finite`, `n_events_dropped_no_estimation_window`
  (events whose asset had too little history for the abnormal-return
  estimate), `abnormal_return_model` (`"mean_adjusted"` or
  `"market_adjusted_supplied"`), `estimation_window`, `estimation_window_lag`,
  `estimation_window_source`, `estimation_window_event_share` (see `bmp_z`;
  `ESTIMATION_WINDOW_CONTAMINATED` above the advisory share),
  `overlap_periods` (the spacing stride),
  `n_events_overlapping` / `n_events_sampled` (removed by, and surviving,
  the spacing pass; a non-zero removal fires `EVENT_WINDOW_OVERLAP`).
- *degenerate*: a zero standard deviation of the event-period mean ranks
  returns `value=NaN` with `WarningCode.DEGENERATE_VARIANCE` and no test.

## `positive_rate` (`factrix.metrics.positive_rate`)

### `positive_rate`

`MetricResult.stat` is the binomial hit count
(`stat_type="binomial_hits"`); the `p_value` is the exact two-sided
binomial test at every `n`.

- *primary*: `p_value` — exact binomial test on non-overlapping wins
  (stride `overlap_periods`).
- *descriptive*: `n_hits`. The trial count is the period-axis drop-stat
  `n_periods_out` (the surviving non-overlapping observations).
- *warning code* (conditional): `serial_correlation_detected` when the
  strided hit indicators remain persistent, violating the independent-trials
  assumption of the exact binomial reference.

## `directional_hit_rate` (`factrix.metrics.directional_hit_rate`)

### `directional_hit_rate`

Small-N robust sibling of `positive_rate`. `MetricResult.value` is the
directional hit rate (sign-agreement fraction); `stat` is the
Pesaran-Timmermann `z` statistic (`stat_type="z"`), tested one-sided.

- *primary*: `p_value` — one-sided Pesaran-Timmermann test conditioning
  on the marginal up/down frequencies of prediction and realisation.
- *descriptive*: `p_correct` (realised hit rate), `p_expected`
  (hit rate under directional independence), `p_up_pred` (fraction of
  positive predictions), `p_up_real` (fraction of positive realisations),
  `kolari_pynnonen_r` (within-period ICC of the sign-hit indicator, `None`
  on a single-asset series), `kolari_pynnonen_n_eff` (mean assets-per-period),
  `kolari_pynnonen_applied` (whether the Kolari-Pynnönen deflation fired).
- *descriptive* (conditional, adjustment applied): `stat_uncorrected`
  (the raw `S_n` before the cross-sectional-correlation deflation).
- *degenerate*: one-signed predictions or realisations that collapse the
  Pesaran-Timmermann variance keep the descriptive hit rate in `value`, set
  `stat=None` / `p_value=None`, and report
  `WarningCode.DEGENERATE_VARIANCE`. `inspect_data()` classifies a visibly
  one-sided factor as degraded under the same advisory contract.

## `event_quality` (`factrix.metrics.event_quality`)

### `event_hit_rate`

The point estimate is always the hit rate. The test fields depend on the
estimated null and same-period dependence.

- *primary*: `p_value` — a generalised sign test (Cowan 1992): the null is
  `sign_base_rate`, the frequency with which a *signed* hit happens on the
  non-event rows, not 0.5. `sign_base_rate_up` is the unsigned share of
  positive abnormal returns; a long event hits with that probability under
  the null and a short event with its complement, so `sign_base_rate` is the
  mixture weighted by the share of tested events on each side. Exact binomial
  when events do not share periods, clustered normal on the hit indicator when
  they do (`stat_type` switches from `binomial_hits` to `z`, `method` names
  which ran, and `EVENT_CLUSTERING_ADJUSTED` is the record of the switch).
  `h0` carries the null actually tested. At `sign_base_rate` 0 or 1 the null
  variance is zero: `stat`, `p_value` and `alternative` are `None`,
  `signal_status="degenerate_zero_variance"`, and `DEGENERATE_VARIANCE` is
  recorded. `stat_type` and clustering diagnostics are absent because no
  statistic is formed.
- *descriptive*: `sign_base_rate`, `sign_base_rate_up`,
  `sign_base_rate_source` (`non_event_rows`, or `assumed_symmetric` when
  there are too few non-event rows to estimate it), `n_base_rate_rows`.
- *descriptive*: `kolari_pynnonen_r` / `kolari_pynnonen_n_eff` /
  `kolari_pynnonen_r_source` / `kolari_pynnonen_applied` (the within-period
  clustering estimate and whether the deflator ran),
  `n_events` (events surviving the non-overlap spacing pass —
  the binomial `n`), `n_hits`, `n_events_dropped_non_finite`
  (events with a non-finite return / factor, excluded from `n`),
  `n_events_dropped_no_estimation_window` (events whose asset had too little
  history for the abnormal-return estimate), `abnormal_return_model` /
  `estimation_window` / `estimation_window_source` / `estimation_window_lag`
  / `estimation_window_event_share` (above
  `ESTIMATION_WINDOW_EVENT_SHARE_WARN` the mean-adjusted null is
  conservative and `ESTIMATION_WINDOW_CONTAMINATED` fires: 6.0 / 1.7 / 1.7%
  size at h = 1 / 5 / 21 on 20 assets, nominal 5%),
  `n_events_overlapping` / `n_events_sampled` (removed by, and surviving,
  the spacing pass; a non-zero removal fires `EVENT_WINDOW_OVERLAP`).
- *descriptive* (conditional, clustering adjustment applied):
  `kolari_pynnonen_scaling`, `stat_uncorrected`.

### `event_ic`

- *primary*: `p_value` — from the Fisher `z` of the Spearman ρ between
  `|factor|` and the signed abnormal return, using the
  Fieller-Hartley-Pearson Spearman SE `1.06/sqrt(n-3)` (not the Pearson
  `1/sqrt(n-3)`) and deflated for same-period clustering of the per-event rank
  score. `stat` and `p_value` therefore come from one approximation rather than
  two.
- *descriptive*: `n_events` (post-spacing), `n_events_dropped_non_finite`,
  `n_events_dropped_no_estimation_window`, `abnormal_return_model` /
  `estimation_window` / `estimation_window_lag`, `sign_base_rate_up` /
  `sign_base_rate_source` / `n_base_rate_rows` (carried by the shared event
  filter; only `event_hit_rate` tests against them),
  `n_events_overlapping` / `n_events_sampled`, `kolari_pynnonen_r` /
  `kolari_pynnonen_n_eff` / `kolari_pynnonen_r_source` /
  `kolari_pynnonen_applied` (plus `kolari_pynnonen_scaling` /
  `stat_uncorrected` when the deflator applied).

`MetricResult.stat = None` and the short-circuit `reason` is set to
`"not_applicable_discrete_signal"` when the signal lacks magnitude
variance (e.g. binary {-1, +1}).

### `event_skewness`

Descriptive; no test. `MetricResult.p_value`, `stat` and `alternative` are
`None` at every sample size, and no `stat_type` / `h0` / `method` key is
written.

- *descriptive*: `n_events` (post-spacing), `n_events_dropped_non_finite`,
  `n_events_dropped_no_estimation_window`, `abnormal_return_model` /
  `estimation_window` / `estimation_window_lag`, `sign_base_rate_up` /
  `sign_base_rate_source` / `n_base_rate_rows`,
  `n_events_overlapping` / `n_events_sampled`.

factrix publishes no D'Agostino skew-test `z` beside the point estimate.
That test has no calibrated pooled form here, for two independent reasons: it assumes the signed abnormal returns
are normal under the null and over-rejects on the excess kurtosis a sampled
event panel carries with no clustering at all (19.0% and 23.3% at a nominal
5%), and it over-rejects again at 30.3% when same-period events share a
shock and a factor sign. The sibling clustering deflation repairs neither —
it moves the first to 17.7% / 22.7% and over-corrects the second to 0.0%.
The size table and both null definitions are in
[inference calibration](inference-calibration.md#event-skewness-has-no-calibrated-test).
Test the direction of an event payoff with `event_hit_rate` / `event_ic` /
`bmp_z`, which stay sized on both.

### `profit_factor`

Descriptive; no test.

- *descriptive*: `total_gains`, `total_losses`, `n_events`, `n_wins`,
  `n_losses`, `no_gains`, `no_losses`, `profit_factor_status`,
  `n_events_dropped_non_finite`, `n_events_dropped_no_estimation_window`,
  `abnormal_return_model` / `estimation_window` / `estimation_window_lag`,
  `sign_base_rate_up` / `sign_base_rate_source` / `n_base_rate_rows`.
  `profit_factor_status` is `"finite"` for ordinary gain/loss samples,
  `"unbounded_no_losses"` when positive gains have no offsetting losses
  (`value = inf`), and `"undefined_no_gains_or_losses"` when both gross gains
  and gross losses are zero (`value = NaN`).

### `signal_density`

Per-asset event frequency; descriptive (the period-axis analogue
is `clustering_hhi`).

- *descriptive*: `n_events_total`, `n_assets_with_events`,
  `mean_events_per_asset`, `mean_bars_between_events`.

## `event_horizon` (`factrix.metrics.event_horizon`)

### `event_around_return`

Pre/post-event return profile; descriptive.

- *censor audit*: `n_events_eligible` counts events selected from the
  evaluation grid before path availability is checked. Every `per_offset`
  member reports `eligible`, `computed`, `censored`, and `censor_reasons`;
  its `n` remains an alias for `computed`.

- *descriptive*: `n_events` (distinct `(date, asset)` events behind the
  curve — also `n_obs`, axis `events`; one event contributes one row per
  offset, so this is not the row count), `per_offset` (dict
  `offset → {benchmark, mean, se, t, median, p25, p75, hit_rate, n}`; the
  summary statistics are measured after subtracting each event asset's own
  horizon-matched baseline),
  `baseline_bar_return_by_asset` (the unconditional mean single-*period*
  return for every asset that can form one), `baseline_bar_return` (the
  equal-asset-weighted mean of that mapping, published only as a compact panel
  diagnostic), `n_assets_in_baseline` (assets behind that mapping),
  `benchmark_weighting` (`"event_weighted_mean_signed_per_asset"`, the contract
  for each per-offset `benchmark`), `leakage_null_scale` (`≈ 0.8 × mean se` — what the
  headline is worth under *no* leakage, since `E|x̄| > 0` always and shrinks
  as events accumulate). `reason` is set to
  `no_pre_event_offset_with_enough_events` and `value` is `NaN` when no
  negative offset cleared the 5-event floor — `0.0` there was the *best*
  possible score for a quantity never computed. An observed non-finite or
  non-positive price instead withdraws the entire curve with
  `reason=invalid_price_data`, an empty `per_offset` mapping, and
  `WarningCode.METRIC_UNAVAILABLE`; `n_invalid_prices` reports the offending
  row count. A baseline that no valid price could form takes the same branch —
  same empty `per_offset` and same warning — under
  `reason=no_finite_baseline_returns` with `n_invalid_prices=0`. `n_events` /
  `n_obs` still report the events used by the raw-path
  computation, but its per-offset counts are withheld because that curve was
  discarded. Null prices remain valid missing data on a ragged panel. An event
  asset with no adjacent-period return is censored under
  `missing_asset_baseline`; if none of the computed event paths has an asset
  baseline, the metric short-circuits under `no_event_asset_baselines`.

- *benchmark horizon and unit*: offset `k > 0` is a simple return from `t+1`
  to `t+1+k`, so each event's benchmark is
  `(1 + baseline_bar_return_by_asset[asset_id])**k - 1`; offsets at or below
  zero use that asset's single-period baseline. It is multiplied by
  `sign(factor)` before subtraction. Each per-offset `benchmark` is the
  event-weighted mean of those signed values, so the raw signed mean is exactly
  `mean + benchmark`; the scalar does not undo the event-specific subtraction
  from quantiles.
- `p_value` is `None` — no hypothesis test runs, and no offset carries a
  `p`: the headline `value` is the pre-event leakage score and per-horizon
  `hit_rate` is a raw fraction of positive signed returns. Offsets overlap
  each other within an event and, unlike the event significance tests, this
  metric applies no non-overlap sampling across events, so the curve is a
  shape to read rather than a test to interpret.
- Interpret a larger headline value as more potential pre-event leakage. It
  is the mean absolute single-bar excess return across eligible pre-event
  offsets, not a cumulative pre-event CAR.

## `clustering` (`factrix.metrics.clustering_hhi`)

### `clustering_hhi` (emits `MetricResult.name = "clustering_hhi"`)

Descriptive; three concentration measures on different axes. The HHI itself
is invariant to how many assets fire per date and is bounded below by `1/D`,
so it cannot answer "do my events cluster?" on its own — read it with the two
companions.

- *descriptive*: `n_events`, `n_event_periods`, `n_periods_effective`
  (`1/HHI`), `hhi_normalized` (`(HHI - 1/D)/(1 - 1/D)`; `0` when every event
  date carries the same count, **including** under perfect cross-sectional
  clustering), `events_per_period_mean` (Kish effective cluster size — the
  cross-sectional axis, and the same $n_{\mathrm{eff}}$ the Kolari-Pynnönen deflator
  consumes), `events_per_period_max`, `share_events_in_bursts` (share of
  events whose same-asset predecessor sits within `cluster_window` periods on
  the full panel calendar — the temporal axis), `cluster_window`.

## `mfe_mae` (`factrix.metrics.mfe_mae`)

### `mfe_mae` (emits `MetricResult.name = "mfe_mae"`)

Descriptive; no test.

- *descriptive*: `mfe_p50`, `mae_p25` (MAE is a signed non-positive
  excursion, so the *worst* quartile is the 25th percentile),
  `mfe_mae_ratio` (= `mfe_p50 / |mae_p25|`), `mfe_mae_ratio_status`
  (`finite`; `unbounded_no_adverse_excursion` with `value = inf` when the
  events never traded against entry — the best outcome, which must not share
  a score with the worst; `undefined_no_excursion` with `value = NaN` when
  neither excursion exists), `n_events`.
- *descriptive* (conditional, when σ-normalised inputs available):
  `mfe_z_p50`, `mae_z_p25`, `mfe_mae_ratio_z`, `mfe_mae_ratio_z_status`,
  `n_events_z`.
- *censor audit*: `n_events_eligible`, `n_events_computed`,
  `n_events_censored`, and `censor_reasons`. Only computed paths enter the
  summary and its sample floor; `n_events` aliases `n_events_computed`.
- `p_value` is `None` — descriptive metric, no hypothesis test.
