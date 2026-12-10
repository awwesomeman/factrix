---
title: Stat keys for panel factor metrics
---

!!! abstract "Answers"
    `metadata` keys of the cross-sectional factor metrics: `ic`, `fm_beta`, `monotonicity`, quantile and K-spreads, `spanning_alpha`, `ic_trend`.
    See [Stat keys by metric](stat-keys-by-metric.md) for key roles and the cross-metric summary.

## `ic` family (`factrix.metrics.ic`)

### `ic`

- *primary*: `p_value` — test on the per-period IC series, from the configured `inference`: a `t`-test on a non-overlapping stride of `overlap_periods` (default), a Newey-West HAC `t`-test, or a stationary-bootstrap empirical *p*.
- *descriptive*: `n_periods` (the sample the `value` / `stat` / `p_value` describe — the strided subsample under `NonOverlapping`, the full series under `NeweyWest` / `StationaryBootstrap`; equals `n_obs`), `n_periods_full` and `mean_ic_full` (the full per-period series, for reference), `overlap_periods`, `tie_ratio` (median across periods), `min_assets_per_period` / `warn_assets_per_period` when the upstream IC series carries per-period asset counts, `stat_type` (the test actually run: `"t"` under `NonOverlapping` / `NeweyWest`, `"bootstrap-mean"` under `StationaryBootstrap`), `h0` (`"mu=0"`), and `method`.
- *descriptive* (conditional, `NeweyWest`): `newey_west_lags` (resolved Bartlett bandwidth) and `hac_dof` (the effective degrees of freedom the `t` is read against; `None` when the sample is too short to run the kernel).
- *descriptive* (conditional, `StationaryBootstrap`): `n_resamples` and `seed` (the resolved seed, reported even when not supplied, so an unseeded run stays reproducible; `null` when a `numpy.random.Generator` was supplied — that stream is the caller's to reproduce), `p_value_mc_se` (Monte-Carlo SE of the empirical *p*), `block_length` (the resolved Politis-White mean block length) and `studentized`. See [Resampling knobs](statistical-methods.md#resampling-knobs).
- *warning*: `WarningCode.FEW_ASSETS` when retained per-period IC cross-sections are below `MIN_IC_ASSETS_WARN`; `WarningCode.HAC_BANDWIDTH_ILL_CONDITIONED` under `NeweyWest` when the resolved bandwidth exceeds `n_periods / 5`.
- *short-circuit*: `reason` `insufficient_ic_periods` (too few periods) carries `min_required`; `insufficient_ic_assets` (every cross-section below `MIN_IC_ASSETS_HARD`, so no per-period IC survived — common on one-valid-pair panels) carries `min_assets_required`.

### `ic_ir`

Descriptive metric — `MetricResult.stat` is `None` and no `p_value`
is emitted.

- *descriptive*: `mean_ic`, `std_ic`, `n_periods`, `tie_ratio`, `min_assets_per_period` / `warn_assets_per_period` when the upstream IC series carries per-period asset counts.
- *warning*: `WarningCode.FEW_ASSETS` when retained per-period IC cross-sections are below `MIN_IC_ASSETS_WARN`.
- *degenerate*: a zero IC-series standard deviation returns `value=NaN`
  with `WarningCode.DEGENERATE_VARIANCE`; it is not a hypothesis and does
  not enter multiple-testing families.

## `fm_beta` family (`factrix.metrics.fm_beta`)

### `fm_beta` (emits `MetricResult.name = "fm_beta"`)

- *primary*: `p_value` — NW HAC `t` on per-period λ. With
  `is_estimated_factor=True` the Shanken EIV correction is applied
  post-hoc and the corrected `p_value` replaces the raw value — unless the
  correction is unavailable, in which case both are withheld (see the
  σ²_f ≈ 0 entry below).
- *secondary-test* (conditional, `is_estimated_factor=True`):
  `p_value_uncorrected`, `stat_uncorrected`. These remain descriptive-only
  diagnostics when the Shanken correction is unavailable.
- *descriptive*: `n_periods`, `newey_west_lags` (the resolved HAR
  bandwidth), `hac_dof` (the effective degrees of freedom the `t` is read
  against), `overlap_periods`,
  `is_estimated_factor`, `warning_codes` (conditional),
  `min_assets_per_period` / `warn_assets_per_period` when the upstream
  FM beta series carries per-period asset counts.
- *warning*: `WarningCode.HAC_BANDWIDTH_ILL_CONDITIONED` when the resolved
  bandwidth exceeds `n_periods / 5`.
- *descriptive* (conditional, Shanken applied): `shanken_c`,
  `shanken_factor_return_var` (the caller-supplied σ²_f). The corrected
  `p_value` is read against the same `hac_dof` as `p_value_uncorrected`,
  so `p_value >= p_value_uncorrected` always.
- *descriptive* (conditional, σ²_f ≈ 0): `shanken_correction` =
  `"unavailable_zero_factor_variance"` — the correction is undefined when
  factor-return variance collapses. The mean beta remains, but `stat` /
  `p_value` are withheld with `WarningCode.DEGENERATE_VARIANCE`; the
  uncorrected test stays in the explicitly named secondary fields only.

### `pooled_beta` (emits `MetricResult.name = "pooled_beta"`)

- *primary*: `p_value` — single- or two-way clustered OLS `t`. When
  the cluster count G < 3 the test is short-circuited with `stat =
  None`, `value = NaN`, and `p_value = 1.0`: with two clusters the sample
  cannot support a clustered estimate, so the algebraic slope is not
  exposed as a usable pooled beta. Rank-deficient designs withhold the
  unidentified slope and all test fields without fabricating a conservative
  p-value. Covariance failures after a full-rank fit keep the identified
  `value` but withhold the test — see `variance_status` below.
- Sample size: `MetricResult.n_obs` (row count entering the test).
- *descriptive*: `overlap_periods` (the injected evaluation-grid horizon) and
  `overlap_adjustment_applied`. The latter is `False` for clustered covariance,
  which does not consume the horizon, and `True` for Driscoll-Kraay HAC.
- *descriptive*: `n_clusters` (one-way) or `n_clusters_a`,
  `n_clusters_b`, `n_clusters_intersection` (two-way).
- *descriptive* (conditional, short-circuit): `reason =
  "insufficient_clusters"`, `n_clusters` (smallest G — first-class
  `n_obs` carries the row count), `min_required` (always 3), plus
  `metric_unavailable` in `warning_codes`.
- *descriptive* (conditional): `variance_status` =
  `"non_psd_two_way_covariance"` when the requested two-way covariance cannot
  support a slope test. The pooled OLS slope remains available, but `stat` /
  `p_value` are withheld with `WarningCode.DEGENERATE_VARIANCE`; factrix does
  not substitute a one-way covariance.
- *descriptive* (conditional): `variance_status` =
  `"singular_pooled_design_matrix"` for a rank-deficient design or a covariance
  inversion failure. A rank-deficient design also carries `design_rank` and
  `n_parameters` and has no identified `value`; if OLS was full rank and only
  covariance inversion failed, its identified slope remains available. Both
  shapes withhold `stat` / `p_value` / `alternative` and carry
  `WarningCode.DEGENERATE_VARIANCE`.
- *descriptive* (Driscoll-Kraay path, `driscoll_kraay=True`):
  `se_method` (`"driscoll_kraay"`), `n_periods` (length of the
  cross-sectional score-sum series), and `driscoll_kraay_lags` (the
  resolved Bartlett bandwidth), `hac_scale` (`T / (T - L - 1)`),
  and `hac_dof` (the scalar HAR reference degrees of freedom). At 30 or more
  periods the DK path emits
  `WarningCode.HAC_BANDWIDTH_ILL_CONDITIONED` when `L > T / 5`; below 30
  it emits the binding `WarningCode.UNRELIABLE_SE_SHORT_PERIODS` without a
  redundant bandwidth echo. It short-circuits to `value = NaN` with
  `reason = "insufficient_pooled_periods"` below 3. An explicit
  `driscoll_kraay_lags` replaces the automatic base
  but cannot undercut the overlap floor or exceed the estimability cap.

### `fm_beta_sign_consistency`

Descriptive; no test.

- *descriptive*: `expected_sign`, `n_periods`,
  `min_assets_per_period` / `warn_assets_per_period` when the upstream
  FM beta series carries per-period asset counts.

## `directional_pair_accuracy` (`factrix.metrics.directional_pair_accuracy`)

### `directional_pair_accuracy`

Descriptive small-N ordering diagnostic. `MetricResult.value` is pooled
comparable-pair accuracy. `p_value` and `stat` are `None` because same-period
asset pairs are not treated as independent Bernoulli trials.

- *descriptive*: `method`, `n_pairs`, `n_raw_pairs`, `n_periods`,
  `n_correct_pairs`, `n_incorrect_pairs`, `factor_tie_pairs`,
  `return_tie_pairs`, `both_tie_pairs`, `dropped_pairs`,
  `n_dropped_non_finite`, `pooled_accuracy`, `mean_per_date_accuracy`,
  `mean_pairs_per_period`, `min_pairs_per_period`, `max_pairs_per_period`,
  `tie_epsilon`.
- *warning*: `WarningCode.FEW_ORDERING_PAIRS` when comparable pairs sit below
  `MIN_PAIR_ACCURACY_PAIRS_WARN` but clear the hard floor.
- *short-circuit*: `reason` `insufficient_ordering_pairs` carries
  `min_required` on the pairs axis; `no_factor_column` and `no_return_column`
  name missing inputs.

## `monotonicity` (`factrix.metrics.monotonicity`)

### `monotonicity`

`MetricResult.value` and `MetricResult.stat` both carry the
Patton-Timmermann (2010) MR statistic `mr_min_diff` — `J = min_i mean_t Δ_{i,t}`,
the smallest average adjacent bucket-return difference, in return units.
`p_value` is its stationary-bootstrap empirical p under
`H₀: min_i E[Δ_i] ≤ 0` ("the relation is *not* monotone in the declared
direction"), one-sided (`alternative="greater"`).

The headline is the MR test rather than `mean |Spearman|` with a cross-asset
`t` on the signed series, because `mean |Spearman|` has a large null floor
that moves with `n_groups` — measured 0.67 / 0.42 / 0.27 at `n_groups` =
3 / 5 / 10 on panels where H₀ holds by construction, since `E|ρ| > 0` by
Jensen — and a reader takes that noise floor for MR evidence. The MR test's
own rejection frequency on the same panels is 5.0% / 5.0% / 4.0% at a nominal 5%.

- *primary*: `p_value` — bootstrap p for the MR test.
- *MR detail*: `mr_min_diff`, `mr_adjacent_diffs` (every `Δ̄_i`, so the
  binding step is visible), `mr_direction`, `n_resamples`,
  `seed` (resolved and reported when not supplied, so an
  unseeded run is still reproducible after the fact; `null` when a
  `numpy.random.Generator` was supplied), `p_value_mc_se`
  (Monte-Carlo SE of the empirical p, `sqrt(p(1-p)/n_resamples)` — how far
  the p would move on a re-run with a different seed, ~0.7pp at the default
  `n_resamples=999` and p near 0.05; `n_resamples` is floored at 199 — see
  [Resampling knobs](statistical-methods.md#resampling-knobs)).
- *descriptive Spearman shape*: `mean_abs_spearman` (magnitude, ≥ 0),
  `mean_signed` (direction consistency), `signed_spearman_t`,
  `signed_spearman_p_value`, and `signed_spearman_alternative` (always
  `"two-sided"`). This secondary test asks whether mean signed Spearman differs
  from zero in either direction; it does not use the distinct headline MR
  test's one-sided `alternative="greater"`. A high magnitude with a near-zero
  signed mean still says the factor sorts returns but flips sign across dates.
- *descriptive*: `n_valid_periods`, `n_groups`, `median_cross_section`
  (median per-period count of finite values in this factor), `tie_ratio`,
  `tie_policy`.
- `warning_codes` (conditional): `HIGH_TIE_RATIO` under
  `tie_policy="ordinal"`, `FEW_ASSETS` when this factor's median finite
  cross-section is below `MIN_ASSETS_WARN`, and `THIN_QUANTILE_GROUPS` when
  fewer than `MIN_GROUP_ASSETS` finite names back each requested bucket.
- *short-circuit*: `reason` `insufficient_assets_for_quantile_groups` reports
  `n_obs` as this factor's median finite count on the post-stride sample where
  buckets are actually formed, not the raw panel universe.

## `quantile` (`factrix.metrics.quantile`)
- `warning_codes` (conditional): `HIGH_TIE_RATIO` under `tie_policy="ordinal"`
  when the median per-period `tie_ratio` exceeds `TIE_RATIO_WARN_THRESHOLD`.

### `quantile_spread`

- *primary*: `p_value` — non-overlapping `t`-test on the
  (top − bottom) spread series (Newey-West HAC on the full series under
  `inference=NEWEY_WEST`, a block-bootstrap empirical p on the full
  series under `inference=STATIONARY_BOOTSTRAP`). Small cross-sections
  (`median_cross_section < MIN_ASSETS_WARN`) attach `few_assets` and
  change nothing else; see the shared small-N note below.
- *secondary-test*: `long_alpha`, `long_stat`, `long_p_value` —
  long-leg attribution (mean excess and `t` / p-value), on
  `n_periods_long_leg` observations.
- *secondary-test*: `short_alpha`, `short_stat`, `short_p_value`,
  `short_significance` — short-leg attribution, on
  `n_periods_short_leg` observations.
- *secondary-test*: `leg_alternative` — always `"two-sided"` for both leg
  p-values, independent of the headline `alternative`. The headline tests the
  sum `long_alpha + short_alpha`; a directional hypothesis about that sum does
  not imply that each component has the same direction.
- *descriptive*: `n_periods` (**the sample the headline test ran on**,
  equal to `n_obs`: the strided series under `NON_OVERLAPPING`, the full
  overlapping series under `NEWEY_WEST` / `STATIONARY_BOOTSTRAP`),
  `n_periods_strided` (the non-overlap count, always present),
  `median_cross_section` (median per-period count of finite factor values
  behind the `few_assets` diagnostic), `tie_ratio`, `tie_policy`,
  `stat_type` (the test actually run: `"t"` under `NonOverlapping` /
  `NeweyWest`, `"bootstrap-mean"` under `StationaryBootstrap`), `method`.
- *descriptive*: `n_periods_in`, `n_periods_out`, `dropped_periods`,
  `drop_rate`, `drop_reason` — the non-finite-drop bookkeeping on the
  **strided** spread series (`n_periods_in` also appears on the
  no-surviving-periods short-circuit).
- *descriptive* (conditional, no-signal): `signal_status`
  (`"no_signal_zero_variance_factor"`) when the factor has observations
  but no cross-sectional variation. This is a valid `p_value = 1.0`
  result, not a short-circuit `reason`.
- `warning_codes` (conditional): `HIGH_TIE_RATIO` under `tie_policy="ordinal"`
  when the median per-period `tie_ratio` exceeds `TIE_RATIO_WARN_THRESHOLD`;
  `THIN_QUANTILE_GROUPS` when the median cross-section leaves fewer than
  `MIN_GROUP_ASSETS` names per bucket.

### `quantile_spread_vw`

Value-weighted variant. It takes the same `inference=` knob off the same
allowlist as `quantile_spread`, so the equal-weighted / value-weighted
pair is tested the same way on the same date set; under `NEWEY_WEST` the
VW leg gives up the first date, whose lagged weight does not exist.

- *descriptive*: `n_periods`, `n_periods_strided`, `median_cross_section`,
  `n_groups`, `overlap_periods`, `method`, `stat_type`, `h0`, `tie_ratio`,
  `tie_policy`, `weights_lagged`, `n_periods_in`, `n_periods_out`,
  `dropped_periods`, `drop_rate`, `drop_reason`.
- *descriptive* (conditional, full-series inference): `n_periods_full` plus
  the selected inference member's metadata (`newey_west_lags` / `hac_dof`,
  or `n_resamples` / `seed` / `p_value_mc_se` / `block_length` /
  `studentized`).

`weights_lagged` records whether the weighting input was lagged before the
join. Unlike `quantile_spread`, the value-weighted metric does not emit
long/short attribution tests.

It also carries the same thin-cross-section diagnostics — `few_assets`
on the median per-period finite-factor count and `thin_quantile_groups`
off the shared bucket threshold. Both are needed because a metric whose
purpose is a capacity / robustness cross-check would otherwise report clean
on a panel whose legs hold a single name each. This includes the conditional
no-signal `signal_status` (`"no_signal_zero_variance_factor"`, a valid
`p_value = 1.0` result) when the factor has no cross-sectional variation.

## `k_spread` (`factrix.metrics.k_spread`)
- `warning_codes` (conditional): as `quantile_spread` — `HIGH_TIE_RATIO`,
  `THIN_QUANTILE_GROUPS`.

### `k_spread`

Fixed-K (top-K − bottom-K) long-short spread; the small-N sibling of
`quantile_spread`.

- *primary*: `p_value` — non-overlapping `t`-test on the spread
  series (`method` records the inference member that ran, and
  `stat_type` (the test actually run: `"t"` under `NonOverlapping` / `NeweyWest`, `"bootstrap-mean"` under `StationaryBootstrap`) the statistic it reports).
- *descriptive*: `k` (names per leg), `tie_ratio` / `tie_policy` (the
  same tie diagnostics `quantile_spread` and `monotonicity` report —
  the tie ratio is reported because a discrete signal's legs are otherwise
  filled by row order among tied names, and that arbitrary split would be
  reported as a spread),
  `cross_sectional_dispersion`
  (mean per-period cross-sectional return std), `top_return`,
  `bottom_return`, `n_periods` (**the sample the headline test ran on**,
  equal to `n_obs`: strided under `NON_OVERLAPPING`, full overlapping
  under `NEWEY_WEST` / `STATIONARY_BOOTSTRAP`), `n_periods_strided`,
  `median_cross_section` (median per-period count of usable names behind
  the `few_assets` diagnostic), `method`. The `k`-too-large short-circuit
  reports `max_assets_per_date`; the no-surviving-periods short-circuit
  reports `n_periods_in`.
- *descriptive* (conditional, no-signal): `signal_status`
  (`"no_signal_zero_variance_factor"`) when the factor has observations
  but no cross-sectional variation. This is a valid `p_value = 1.0`
  result, not a short-circuit `reason`.
- `warning_codes` (conditional): `HIGH_TIE_RATIO` under `tie_policy="ordinal"`
  when the median per-period `tie_ratio` exceeds `TIE_RATIO_WARN_THRESHOLD`.

### Shared small-N note

Both `quantile_spread` and `k_spread` attach `few_assets` when the
**median per-period** cross-section (`median_cross_section`) is below
`MIN_ASSETS_WARN` — how many names back a bucket mean is a per-period
quantity, so a rotating universe with many lifetime `asset_id`s but few
names quoted at a time still counts as thin. The warning is advisory; the
headline test does not change. An earlier automatic switch to a
block-bootstrap CI in this regime was removed after measurement: the
bootstrap p rejected 8–20% at a nominal 5% against the `t`'s 7–9%, and
its heavy-tail rationale had the size direction backwards (the `t` is
size-robust to heavy tails; the small-`n` bootstrap is not).

## `spanning` (`factrix.metrics.spanning`)

### `spanning_alpha`

- *primary*: `p_value` — `t` on α from the multivariate spanning
  regression. A single restriction, so the HAC SE, the `T/(T−L−1)` scale
  and the reference `ν` all come from `_resolve_scalar_wald_hac`; the
  regression residual count stays available as `_OLSResult.df_resid` but is
  not what the `t` is read against.
- Sample size: `MetricResult.n_obs` (length of the aligned
  candidate-series).
- *warning codes* (conditional): `serial_correlation_detected` (candidate
  spread persistent once strided at `overlap_periods`),
  `unreliable_se_short_periods` (fewer than 30 periods after that stride),
  `hac_bandwidth_ill_conditioned` when `n_periods >= 30` and `L > T / 5`.
- *descriptive*: `n_base_factors`, `base_factors` (list of base-factor
  names), `betas` (per-base OLS slope dict), `r_squared`.
- *descriptive* (conditional, short-circuit): `reason`.

### `greedy_forward_selection`

Stepwise selection meta-metric; descriptive `MetricResult` with
`value` = count of surviving (selected) factors, `p_value = None`, and
`stat = None`. Per-candidate `t`-stats are *not* valid for inference
(selection bias).

- *descriptive*: `selected_factors` (list of `SpanningResult`),
  `eliminated_factors`, `all_candidates`,
  `t_stats_inference_invalid` (always `True`).

## `trend` (`factrix.metrics.trend`)

### `ic_trend`

Theil-Sen median slope on the IC series for magnitude; significance from
the Mann-Kendall test on the same ranks. `MetricResult.stat` is Kendall's
`tau` between the sequence index and the series. A constant
series has no rank ordering to test: `stat` / `p_value` are `None` with
`degenerate_variance`, `value` (the zero slope) is kept.

Two departures from textbook Mann-Kendall, both because its null variance
assumes serially independent observations and the default input (a
per-period IC over h-period forward returns) is MA(h−1):

- the series is sub-sampled to non-overlapping observations at stride
  `overlap_periods` before anything is computed, so `value` is a slope
  *per sampled step* and `n_obs` is the survivor count;
- `p_value` comes from the Hamed-Rao (1998) variance-inflated normal
  statistic on the survivors, not from `scipy.stats.kendalltau`'s iid p.

Measured null rejection at nominal 5% on an overlapping series: raw
Mann-Kendall 0.37–0.68, strided + Hamed-Rao 0.02–0.05. The stride is
~99% of that fix — in every overlap cell "strided" and "strided +
Hamed-Rao" agree to within 1pp. Hamed-Rao handles residual persistence
*after* striding and is not calibrated on its own (Hamed-Rao alone on an
overlapping series: 0.16–0.32). Residual persistence that striding
cannot remove (an AR factor at `h = 1`) still leaves the test oversized
and carries `serial_correlation_detected`.

The stride costs power, and at `overlap_periods = 21` costs nearly all
of it. Against a drift of 2 sd over the sample, raw Mann-Kendall versus
strided + Hamed-Rao: 0.865 → 0.360 (`T=60, h=5`), 0.971 → 0.713
(`T=120, h=5`), 0.999 → 0.952 (`T=240, h=5`), 0.888 → 0.086
(`T=120, h=21`), 0.951 → 0.425 (`T=240, h=21`). At `h = 21` the metric
needs roughly 240+ periods before it can detect anything.

- *primary*: `p_value` — Hamed-Rao corrected Mann-Kendall trend
  significance.
- *descriptive*: `n_periods` (survivors after striding), `n_periods_raw`,
  `stride`, `variance_inflation` (Hamed-Rao `n/n*`), `residual_autocorr`,
  `ci_low`, `ci_high`, `ci_excludes_zero`, `intercept`.
- *descriptive* (conditional, augmented Dickey-Fuller (ADF) run): `adf_stat`, `adf_p`,
  `unit_root_suspected` — a suspected unit root now also raises
  `persistent_regressor`.
