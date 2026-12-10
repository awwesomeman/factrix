---
title: Stat keys for time-series and common-factor metrics
---

!!! abstract "Answers"
    `metadata` keys of `predictive_beta` and the `common_*` metrics.
    See [Stat keys by metric](stat-keys-by-metric.md) for key roles and the cross-metric summary.

## `predictive_beta` (`factrix.metrics.predictive_beta`)

### `predictive_beta`

Single-asset dense predictive regression. `MetricResult.value` is the
**Stambaugh-bias-corrected** slope in `forward_return ~ factor`;
`MetricResult.stat` is its `t` statistic for `H0: beta = 0`.

OLS on this regression is biased whenever the predictor is persistent
*and* its AR(1) innovation correlates with the return innovation
(Stambaugh 1999) — the classic dividend-yield artefact. The bias is the
**product** of the two, which is why the ADF screen alone cannot detect
it: ADF proxies persistence only. Measured against a true `beta = 0` at
`T = 60, phi = 0.95, rho = -0.9`, plain OLS averaged `+0.076` and
rejected 20.6% at a nominal 5%.

The fix is the Amihud-Hurvich (2004) augmented regression: the
bias-corrected AR(1) residual proxy enters as a second regressor, and
the slope on the predictor is the reduced-bias estimator. Its standard
error carries a generated-regressor term
(`Var_aug + gamma^2 Var(phi_c) c^2`) — without it the proxy absorbs the
correlated part of the return innovation and the test rejects ~50% of
true nulls.

Two departures from Amihud-Hurvich, both factrix choices. (1) The
covariance inside the augmented regression is horizon-dependent: at
`overlap_periods = 1` it is AH's own homoskedastic `s^2 (X'X)^-1` read
against `t_{m-3}`, because that regression is not overlapping and a
Bartlett kernel there is pure downward bias in the SE (it cost 4pp of size
at `T = 60`); at `h > 1` it is the Bartlett HAC covariance read against the
fixed-`b` effective df `_har_dof`, since a single-restriction slope test is
not the `K x K` Wald the narrow bandwidth rule exists for. (2) AH (2004) is
an `h = 1` method — summing the innovation proxy over `t+1..t+h` is a
factrix extension, and the design drops its last `h-1` rows rather than
carrying zero-padded truncated proxy sums.

Measured on 2000 draws per cell with a true `beta = 0`. The `rho = 0` rows
carry no Stambaugh channel at all and are there to separate the correction
from the inference:

| T    | φ    | ρ    | h | bias (OLS → AH)   | size (OLS → AH) |
|------|------|------|---|-------------------|-----------------|
| 60   | 0.50 |  0.0 | 1 | +0.0010 → +0.0012 | 0.086 → 0.043   |
| 60   | 0.90 |  0.0 | 1 | +0.0009 → −0.0007 | 0.091 → 0.050   |
| 60   | 0.95 |  0.0 | 1 | −0.0014 → −0.0022 | 0.102 → 0.055   |
| 60   | 0.99 |  0.0 | 1 | +0.0017 → +0.0015 | 0.084 → 0.050   |
| 60   | 0.95 | −0.9 | 1 | +0.0670 → +0.0114 | 0.183 → 0.075   |
| 120  | 0.95 | −0.9 | 1 | +0.0313 → +0.0026 | 0.125 → 0.083   |
| 240  | 0.95 | −0.9 | 1 | +0.0147 → +0.0007 | 0.088 → 0.062   |
| 60   | 0.50 |  0.0 | 5 | −0.0095 → −0.0137 | 0.144 → 0.121   |
| 60   | 0.90 |  0.0 | 5 | −0.0029 → −0.0115 | 0.214 → 0.145   |
| 120  | 0.50 |  0.0 | 5 | −0.0050 → −0.0059 | 0.107 → 0.097   |
| 240  | 0.95 |  0.0 | 5 | +0.0002 → −0.0000 | 0.130 → 0.102   |
| 60   | 0.95 | −0.9 | 5 | +0.2733 → −0.0031 | 0.370 → 0.058   |
| 120  | 0.95 | −0.9 | 5 | +0.1449 → +0.0058 | 0.262 → 0.068   |
| 1000 | 0.90 |  0.0 | 5 | −0.0005 → +0.0018 | 0.103 → 0.075   |

Read the two blocks separately. At `h = 1` the corrected test is
calibrated (4.3–5.5% at `rho = 0`, 6.2–8.3% in the strongest Stambaugh
cells). At `h > 1` it is not — 7.5–14.5%, present at `rho = 0` for every
`phi`, and plain OLS-NW carries the same excess. That is the
overlapping-regression HAC problem, not the Stambaugh channel; see the
[HAC family calibration](inference-calibration.md#hac-family-calibration).

The correction also costs power where OLS's apparent power was partly its
own bias: at `T = 60, phi = 0.95, rho = -0.9` the corrected test rejects
28.8% of a true alternative against OLS's 88.6% (`T = 120`: 44.4% against
90.7%). At `rho = 0`, where OLS is unbiased, the gap is small (63.2%
against 70.5% at `T = 60`).

Every key names the fit it belongs to. `alpha`, `residual_lag1_autocorr`,
`n_obs`, `n_periods` and `n_periods_effective` describe the **corrected**
fit — the model `value` came from, on the rows it was estimated on.
`beta_ols_uncorrected` and `r_squared_ols_uncorrected` are the
pre-correction OLS reference on the full finite-pair sample
(`n_periods_finite`). There is deliberately no corrected `r_squared`: the
Amihud-Hurvich slope does not minimise the sum of squares, so `1 - SSR/SST`
off its residual can go negative and has no standing in this literature,
which reports `R²` for the OLS regression.

- *primary*: `p_value` — two-sided bias-corrected slope test.
- *primary sample*: `n_obs` — the rows the headline test ran on, which is
  `n_periods_finite - overlap_periods`. The augmented design spends the first
  observation on the AR(1) lag and, at `overlap_periods > 1`, the last
  `overlap_periods - 1` windows on the horizon-summed innovation proxy. If
  that design cannot be formed, the metric short-circuits; its `n_obs` then
  records the finite-pair count available before bailing.
- *descriptive*: `n_periods` (= `n_obs`), `n_periods_finite` (the finite
  `(factor, return)` pairs available before the augmented design trimmed its
  rows), `n_periods_effective` (`n_periods // overlap_periods` — the
  non-overlapping observations the short-sample gate reads),
  `residual_lag1_autocorr` (lag-1 autocorrelation of the reported model's
  residuals, strided at `overlap_periods`), `newey_west_lags`,
  `overlap_periods`, `hac_applied` (whether the headline corrected test used
  HAC), `har_lags` (at `overlap_periods > 1`, the headline HAR bandwidth the
  kernel **ran at** — the augmented design is `n_periods` rows and a
  Bartlett sum cannot use a lag it has no pair for, so on a long horizon this
  is narrower than the bandwidth resolved from the full series; `None` at
  `h = 1`, where the corrected test is homoskedastic;
  `newey_west_lags` stays the narrow covariance bandwidth resolved for the
  uncorrected OLS reference), `alpha` (the intercept the corrected slope implies
  on the `n_obs` rows), `r_squared_ols_uncorrected`, `factor_std`,
  `adf_stat`, `adf_p`, `adf_threshold`, `unit_root_suspected`.
- *descriptive* (Stambaugh correction): `stambaugh_adjusted` (True on every
  computed result), `beta_ols_uncorrected`, `stambaugh_bias_estimate`
  (`beta_ols_uncorrected - value`), `ar1_phi`,
  `ar1_phi_corrected`, `innovation_corr` ($\hat\rho$),
  `stambaugh_bias_channel` ($|\hat\rho \phi_{corrected}|$),
  `ar1_phi_corrected_explosive` (`ar1_phi_corrected >= 1` — the corrected
  AR(1) coefficient is deliberately not clamped, because clamping it
  re-opens the bias the correction exists to close).

!!! note "`no_amihud_hurvich_fit`: the inference keys describe the attempt"

    This metric's headline is the Amihud-Hurvich augmented regression, not
    plain OLS. When that regression cannot be fitted — most reachably when a
    long `overlap_periods` leaves the horizon-summed design under five rows —
    the metric short-circuits rather than substituting the biased OLS slope,
    and `metadata["reason"]` is `no_amihud_hurvich_fit`.

    Each key on that payload is judged on its own side of the
    [short-circuit envelope](stat-keys-shared.md#which-auxiliary-keys-a-short-circuit-may-carry),
    not as one "inference" bundle:

    | key | side | value |
    |---|---|---|
    | `har_lags`, `newey_west_lags` | resolved for the attempt | the resolved bandwidth |
    | `beta_ols_uncorrected`, `factor_std` | measured before the bail | the measurement |
    | `hac_applied`, `stambaugh_adjusted` | claims a stage ran | `False` |

    `beta_ols_uncorrected` is the uncorrected slope the metric declined to
    publish as the headline. The `(hac_applied=False, har_lags=<int>)` pair
    that results is unreachable on any computed result — an impossible
    combination a consumer can detect, rather than a plausible one that reads
    as a completed fit.

    As the envelope says, branch on `reason` before reading these keys.
- *warning*: `WarningCode.PERSISTENT_REGRESSOR` when the ADF p-value exceeds
  `adf_threshold`, **or** `stambaugh_bias_channel` exceeds `0.7`, **or**
  `ar1_phi_corrected_explosive`. The channel trigger is the one that
  matters: it reads the actual bias channel rather than a unit-root verdict
  on the regressor alone. ADF fired on 1% of runs at `phi = 0.5` where the
  bias is already present, and stayed silent on 62% of biased runs at
  `T = 240`. The threshold is 0.7 rather than the earlier 0.3 because a
  size sweep over `T` in {60, 120, 240} x `phi` in {0.5, 0.9, 0.95, 0.99} x
  `rho` in {-0.5, -0.9} puts every cell with a channel at or below 0.5 at
  4.1–6.6% — calibrated — while cells above 0.8 sit at 5.7–9.1%. At 0.3 the
  code fired on the whole `rho = -0.5` column and read "oversized here"
  where it is not. The code means "the corrected test is itself somewhat
  oversized in this regime", not "beta may carry Stambaugh bias" — the bias
  is corrected. It is about the *regressor*, not overlapping windows.
- *warning*: `WarningCode.OVERLAPPING_PREDICTIVE_INFERENCE` whenever
  `overlap_periods > 1`. The corrected test remains 7.5-14.5% oversized
  across the measured null cells, including independent-regressor designs;
  read the returned p-value against a raised hurdle and compare `h = 1` or
  a genuinely non-overlapping design.
- *warning*: `WarningCode.SERIAL_CORRELATION_DETECTED` when the **reported**
  model's residuals — `y - alpha - value * factor` over the `n_obs` rows,
  strided at `overlap_periods` — have a lag-1 autocorrelation above
  `PERSISTENT_SERIES_AUTOCORR`. Reading the uncorrected OLS residuals here
  flipped the verdict on draws where the two slopes are far apart.
- *warning*: `WarningCode.UNRELIABLE_SE_SHORT_PERIODS` when
  `n_periods_effective` is below `MIN_PERIODS_WARN`.
- *warning*: `WarningCode.HAC_BANDWIDTH_ILL_CONDITIONED` when **either** the
  resolved bandwidth satisfies `L > n_periods_finite / 5` on at least 30 finite
  pairs, **or** the applied bandwidth satisfies `L > n_periods / 5` on at least
  30 rows of the augmented design. The second pair is the one the Bartlett sum
  formed its lag products from: an explicit `newey_west_lags` can leave the
  design thin while the finite pairs are not, and 4,252 of the 757,735
  reachable `(n_periods_finite, overlap_periods, newey_west_lags)` cells carry
  no other warning when it does. The message runs one clause per comparison
  that fired, each naming the metadata key whose value it prints. This screen
  and `UNRELIABLE_SE_SHORT_PERIODS` are not a partition — both fire wherever
  both hold.
- *degenerate*: zero factor variance returns `value=NaN` with
  `WarningCode.DEGENERATE_VARIANCE` and no test.
- *short-circuit*: `reason` `insufficient_predictive_periods`,
  `no_amihud_hurvich_fit`, `no_factor_column`, or `no_return_column`. The
  `insufficient_predictive_periods` floor is a pre-flight gate on
  `n_periods_finite`, before the augmented design trims its rows.
  `no_amihud_hurvich_fit` retains `beta_ols_uncorrected` as a descriptive
  reference but does not substitute its estimate or inference; it also
  reports `stambaugh_adjusted=False`.

## `common_beta` (`factrix.metrics.common_beta`)

### `common_beta`

- *primary*: `p_value` — `t` on the cross-asset mean of the per-asset OLS
  β, with the [calendar-time SE](glossary.md#calendar-time-portfolio):
  `SE² = V_EW + τ̂²/N`, where `V_EW` is the
  Newey-West(`h−1`) variance of the equal-weight portfolio's slope on the
  factor (the mean beta is that slope on a rectangular panel) and `τ̂²` is
  the cross-sectional beta variance in excess of the per-asset estimation
  noise. The textbook iid `std(β)/√N` understates the SE without bound when
  assets share a residual component (44.8% size at N=8, ρ=0.5); the
  Kolari-Pynnönen factor it briefly used instead had zero power once the
  true betas were dispersed. Here calendar-time names the `CS_THEN_TS`
  aggregation order; the calculation reads only the panel's period grid.
- *descriptive*: `n_assets`, `beta_std`, `median_beta`,
  `calendar_time_se_applied`, and — when it applied — `ew_portfolio_beta`
  (the equal-weight portfolio slope, equal to `value` on a rectangular
  panel), `ew_portfolio_beta_se`, `ew_portfolio_periods` (shared panel
  periods),
  `beta_dispersion_excess` (`τ̂²`), `dof` (Welch-Satterthwaite df across the
  two variance components) and `stat_uncorrected` (the iid `t`).
  `calendar_time_se_source` records `unavailable_hand_built_frame` (no
  panel behind the frame), `shared_period_count_unavailable`,
  `too_few_shared_periods`, or `invalid_calendar_time_variance`. Only the
  hand-built-frame case reports the iid `t`; producer failures withhold the
  test.
- *warning*: `WarningCode.FEW_ASSETS` below `MIN_ASSETS_WARN`.
- *warning*: `WarningCode.COMMON_BETA_IID_FALLBACK` when a hand-built beta
  table has no calendar-time variance; `WarningCode.DEGENERATE_VARIANCE`
  when producer-supplied calendar-time inference fails.

### `common_beta_profile`

Descriptive; no test.

- *descriptive*: `n_assets`, `n_positive_beta`, `n_negative_beta`,
  `n_neutral_beta`, `positive_beta_mean`, `negative_beta_mean`,
  `abs_beta_mean`, `beta_std`, `positive_minus_negative_beta_spread`,
  `neutral_epsilon`, `method`.
- *descriptive* (conditional, one-sided profile): `spread_status` =
  `"requires_positive_and_negative_betas"` when there is no positive/negative
  split to summarize.

### `common_beta_r_squared`

Descriptive; no test.

- *descriptive*: `n_assets`, `median_r_squared`, `min_r_squared`,
  `max_r_squared`.

### `common_beta_sign_consistency`

Descriptive symmetric consistency — `value ∈ [0.5, 1.0]`.

- *descriptive*: `n_assets`, `fraction_positive`.

## `common_asymmetry` (`factrix.metrics.common_asymmetry`)

### `common_asymmetry`

Two complementary methods:

Both are **single-restriction** contrasts, so both take the scalar HAR
reference (`_resolve_scalar_wald_hac`): bandwidth, `T/(T−L−1)` variance
scale and the kernel's fixed-`b` effective `ν`.

- **Method A** (always): Wald F (finite-sample `F_{1, ν}`) on
  `H₀: β_long + β_short = 0` with HAR HAC SE.
- **Method B** (conditional, ≥ 2 distinct values per side):
  Wald F (finite-sample `F_{1, ν}`) on `H₀: β_pos = β_neg`.

- *primary*: `p_value` — Method A. `stat` / `p_value` are `None` with
  `degenerate_variance` when the contrast's HAC variance collapses (e.g.
  a constant return); `value` is kept.
- *secondary-test* (conditional, Method B ran):
  `method_b`, `stat_type_method_b`, `beta_pos`, `beta_neg`,
  `p_wald_slopes`, `h0_method_b` (`"beta_pos = beta_neg"`).
- *warning codes* (conditional): `serial_correlation_detected` (per-period
  factor persistent once strided at `overlap_periods`),
  `unreliable_se_short_periods` (fewer than 30 periods after that stride),
  `hac_bandwidth_ill_conditioned` when `n_periods >= 30` and `L > T / 5`.
- *descriptive*: `beta_long`, `beta_short`, `abs_short_over_long`,
  `n_pos`, `n_neg`, `n_zero`, `n_periods`, `newey_west_lags_used`,
  `method_b_skipped` (conditional), `intercept` (conditional),
  `beta_zero` (conditional).

## `common_quantile` (`factrix.metrics.common_quantile`)

### `common_quantile_spread`

- *primary*: `p_value` — Wald F on `H₀: β_top = β_bottom` from an OLS fit
  on bucket dummies. A single restriction, so it takes the scalar HAR
  reference (`_resolve_scalar_wald_hac`): finite-sample `F_{1, ν}` at the
  kernel's fixed-$b$ effective `ν`. `stat` /
  `p_value` are `None` with `degenerate_variance` when the contrast's HAC
  variance collapses (e.g. identical bucket means every period); `value`
  is kept.
- *secondary-test*: `spearman_rho`, `spearman_p` — small-sample
  Spearman of (bucket-idx, mean-return) for monotonicity diagnostic.
- *warning codes* (conditional): `thin_quantile_periods`,
  `serial_correlation_detected` (per-period factor persistent once strided
  at `overlap_periods`), `unreliable_se_short_periods` (fewer than 30
  periods after that stride), `hac_bandwidth_ill_conditioned` when
  `n_periods >= 30` and `L > T / 5`.
- *descriptive*: `n_groups`, `n_periods`, `n_distinct_factor`,
  `newey_west_lags_used`, `buckets` (list of `{idx, mean_return, n}`).
