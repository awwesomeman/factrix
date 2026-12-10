---
title: Stat keys shared across metrics
---

!!! abstract "Answers"
    Keys and envelopes that more than one metric emits: bootstrap resample counts, `alternative_requested`, drop-stat keys, and the short-circuit envelope.
    See [Stat keys by metric](stat-keys-by-metric.md) for key roles and the cross-metric summary.

## Bootstrap resample counts — `StationaryBootstrap` metrics

`n_resamples` is the requested draw count retained for exact replay with
`seed`. `n_resamples_used` is the number of finite studentized roots that
enter the empirical p-value. It can be smaller than `n_resamples`; keeping
both preserves reproducibility while exposing the p-value denominator.

## `alternative_requested` — every metric, degenerate path only

A metric that withholds its test on a degenerate sample returns
`p_value=None` and `alternative=None`, so the tail it would have run under
has nowhere left to live on the result. Every such result therefore carries
`metadata["alternative_requested"]`, and **only** such a result does: on a
normal path `MetricResult.alternative` already records it, so a second copy
would read as a degeneracy marker. Metrics that expose no `alternative`
knob record `"two-sided"` here, which is what they ran.

## Drop-stat schema — metrics that filter an upstream sample

Metrics that discard unusable observations expose the same five descriptive
keys for the affected axis:

- Period axis: `n_periods_in`, `n_periods_out`, `dropped_periods`,
  `drop_rate`, `drop_reason`.
- Asset axis: `n_assets_in`, `n_assets_out`, `dropped_assets`, `drop_rate`,
  `drop_reason`.

The `*_in` and `*_out` counts describe the sample before and after filtering;
`dropped_*` is their difference. `drop_reason` is `None` when nothing was
dropped. `WarningCode.EXCESSIVE_PERIOD_DROPS` and
`WarningCode.EXCESSIVE_ASSET_DROPS` direct users to these fields.

## Short-circuit envelope

Every metric falls back to a uniform short-circuit `MetricResult`
when input data fails the metric's preconditions (for example, an
insufficient sample or missing input). A defined point estimate whose
hypothesis test degenerates keeps its `value` and instead withholds only
`stat`, `p_value`, and `alternative`. The short-circuit shape is:

- `value = float("nan")`, `stat = None`, `significance = ""`.
- `MetricResult.n_obs: int | None` — first-class sample size the
  estimator saw before bailing (e.g. how many periods / events were
  actually available). Populated when the short-circuit knows the
  number; `None` otherwise.
- `metadata["reason"]: str` names the short-circuit branch (e.g.
  `"insufficient_ic_periods"`, `"no_return_column"`,
  `"not_applicable_discrete_signal"`, `"insufficient_clusters"`).
- `MetricResult.p_value = 1.0` — conservative scalar default for callers
  reading the field directly (descriptive short-circuits use `None`).
  `multi_factor.bhy` keeps `insufficient_*` placeholders in the test
  family at that inert 1.0 by default; `inactive_policy="exclude"` drops
  them instead.
- Optional diagnostic keys naming what was missing or under-spec:
  `min_required`, `min_required_per_asset`, `min_required_per_regime`,
  `missing_column`, `std_u`, `hint`, `n_distinct`. Each is
  descriptive — emitted only on the short-circuit branch that
  needed it; consumers should branch on `reason` before reading.

A `no_*_column` short-circuit is a statement about the **data**, never about
the call: it fires only for a column parameter left at its documented default
(`factor`, `forward_return`, `price`, `market_cap`) that the frame does not
carry. A column the caller *named* — any `*_col` / `*_cols` argument set away
from its default — is validated at the metric gate instead, and a name the
frame lacks raises `UserInputError` with the frame's columns as did-you-mean
candidates rather than returning a NaN envelope. Every `reason` is a fixed
token, so consumers can branch on it.

### Which auxiliary keys a short circuit may carry

A short circuit runs no kernel, so the contract is about what a key can
truthfully *say*, not about which keys appear. Auxiliary keys are common on
these payloads: a branch usually bails partway, and what it established up to
that point is worth reporting.

- **Keys describing the input, the configuration, or the attempt** carry their
  real values. Configuration echoes (`n_groups`, `tie_policy`,
  `rebalance_lag`, `overlap_periods`, `weights_lagged`), settings resolved for
  the attempt (`newey_west_lags`), and measurements taken before the bail
  (`factor_std`, `tie_ratio`, `n_events`, `beta_ols_uncorrected`) are all true
  statements about work that actually happened.
- **Keys that would describe the withheld result** are neutralised — `NaN`
  (`mfe_mae`'s `mfe_mae_ratio`), `None` (`event_around_return`'s
  `baseline_bar_return`), empty (`per_offset`), `False` (`predictive_beta`'s
  `hac_applied` and `stambaugh_adjusted`, `oos_decay`'s `sign_flipped`), or an
  explicit failure state (`oos_decay`'s `status = "VETOED"`).

The two sides are judged **per key, never per branch**.
`predictive_beta`'s `no_amihud_hurvich_fit` is the worked example: `har_lags`
stays affirmative because resolving the bandwidth really happened, while
`hac_applied` — a past-tense claim that the HAC covariance was computed — goes
to `False`. The resulting `(hac_applied=False, har_lags=<int>)` pair is
unreachable on any computed result, and that is the point: an impossible
combination is detectable, where a plausible one reads as a completed fit.

A branch may instead document that a withheld-result key describes the
attempt, but only where neutralising is **impossible or destroys
information** — not where it is merely less convenient — and the branch must
say which applies. No metric currently needs this; the bar is written down so
a future case is argued rather than assumed.

The mechanically decidable half is linted: FX008 in
`tests/stats/test_short_circuit_flag_polarity.py` rejects a
`*_applied` / `*_adjusted` / `*_flipped` key that reports a
stage as having run on a short-circuit payload. Its baseline of documented
exceptions is empty, so the rule holds without carve-outs. Whether a
value-bearing key was neutralised is a
semantic question no lint settles; this section is the contract for it.
