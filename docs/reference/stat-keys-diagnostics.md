---
title: Stat keys for concentration, out-of-sample and tradability
---

!!! abstract "Answers"
    `metadata` keys of `top_concentration`, `oos_decay` and the tradability metrics.
    See [Stat keys by metric](stat-keys-by-metric.md) for key roles and the cross-metric summary.

## `concentration` (`factrix.metrics.concentration`)

### `top_concentration`

**Descriptive; no hypothesis test.** `p_value`, `stat` and
`alternative` are `None`. The earlier one-sided `t` against
`H₀: ratio ≥ 0.5` is withdrawn: 0.5 sits far inside the null rather than
near it — the null diversification ratio is ~0.91 on a Gaussian factor
with `abs_factor` weights, and the measured rejection rate is 0 of 300
draws at a nominal 5% at both 10 and 48 tested periods, so the p could
not reject at any sample size. See
[inference-calibration reference](inference-calibration.md#coverage-contract).

- *descriptive*: `method`, `mean_n_top`, `ratio_eff_to_total`, `tie_ratio`,
  `weight_by`, `q_top` (requested top fraction; per period the bucket is
  the `max(1, floor(n · q_top))` highest finite factor values),
  `n_top_members_selected` / `n_top_members_dropped` ((date, asset)
  pairs the cutoff selected, and how many of those were excluded from
  both the HHI and `n_top` for a non-finite weight),
  `warning_codes` (conditional).
- *descriptive* (conditional, one-signed `abs_factor` input):
  `n_positive_factor_values`, `n_negative_factor_values`.

## `oos` (`factrix.metrics.oos_decay`)

### `oos_decay` (emits `MetricResult.name = "oos_decay"`)

`MetricResult.stat = None`; rank-based PASS/VETO gate, no formal
hypothesis test.

- *descriptive*: `status` (`"PASS"` / `"VETOED"`), `sign_flipped`,
  `is_ratio`, `mean_is`, `mean_oos`, `survival_threshold`.

#### `oos_decay_splits` — robustness sweep over the primitive

Not a registered metric: a plain workflow function over `oos_decay`, so it
carries no `MetricSpec` and does not route through `evaluate`. Documented
here because its `MetricResult` shares the schema of this reference.

`MetricResult.stat = None`; the same PASS/VETO gate as the primitive, read
off a pre-declared set of split fractions rather than one. `value` is the
median survival ratio across those splits, and is `NaN` when any declared
split could not be assessed.

- *descriptive*: `status` (`"PASS"` / `"VETOED"`), `splits` (one record per
  declared fraction, ascending — each carrying `split_fraction`, `n_is`,
  `n_oos`, `purge_periods`, `survival`, `sign_flipped`, `status`, and where
  the primitive emitted them `mean_is`, `mean_oos`, `reason`,
  `signal_status`), `split_fractions`, `n_splits`, `n_assessable`,
  `n_sign_flips`, `aggregate` (`"median"`), `sign_flip_policy`
  (`"any_flip_vetoes"`), `forward_periods`, `purge_periods`,
  `survival_threshold`.
- *descriptive* (conditional, withheld aggregate): `reason` —
  `"unassessable_splits"` when at least one declared split produced no
  finite ratio. The aggregate is defined over the declared set, so it is
  withheld rather than recomputed over whichever subset survived.
- `forward_periods` and `purge_periods` carry the same number by
  construction: the purge gap applied is the forward-return window declared.
  Both are emitted because the first names what the caller declared and the
  second names what the split actually removed; they would part company if a
  future variant ever clipped the gap.

## `tradability` (`factrix.metrics.tradability`)

All four are descriptive — `MetricResult.stat = None` and no
`p_value` is emitted. They feed cost/benefit arithmetic, not
inference.
- `warning_codes` (conditional): `THIN_QUANTILE_PERIODS` when the historical
  buckets average fewer than 5 periods each.

### `rank_turnover`

- *descriptive*: `mean_rank_autocorrelation`,
  `std_rank_autocorrelation`, `n_pairs`, `overlap_periods`,
  `rebalance_lag`, `quantile`, `n_cross_section_mean`.

### `notional_turnover`

- *descriptive*: `n_rebalances` (joint long-short sample),
  `n_top_rebalances`, `n_bottom_rebalances` (per-leg samples), `n_groups`,
  `median_cross_section` (median per-period count of finite factor values),
  `overlap_periods`, `rebalance_lag`, `mean_top_turnover`,
  `mean_bottom_turnover`
  (each leg's mean one-way replaced fraction, `0.5 * sum |w_t - w_{t-1}|` =
  `1 - overlap / max(prior, current) leg size`; `value` is their per-date mean
  on the joint sample and need not equal the arithmetic mean of published leg
  means when one leg has additional valid rebalances —
  `mean_top_turnover` is the matched proxy for an equal-weight top-quantile
  long-only book), `mean_tail_size`, `mean_top_tail_size`,
  `mean_bottom_tail_size` (the **current** leg sizes at `t`, which equal the
  turnover denominator only while the legs do not shrink).

Both turnover metrics report two strides. `overlap_periods` is the panel's
evaluation-grid overlap stamp — an inference quantity, injected, never a user
knob. `rebalance_lag` is the stride the metric actually paired consecutive
observations at, counted in evaluation-grid observations; it equals
`overlap_periods` unless the caller passed `rebalance_lag=`.

### `breakeven_cost`

Scalar-input metric (consumes pre-aggregated scalars rather than a
date-keyed DataFrame).

- *descriptive*: `gross_spread`, `turnover`, `holding_periods`.
- *short circuit*: `reason` = `no_gross_spread` / `no_turnover` when an input
  `MetricResult` was itself unavailable, with `upstream_metric` and
  `upstream_reason`; `reason` = `no_unique_breakeven_cost` when turnover and
  gross spread are both zero, where `net` is zero at every cost and no single
  cost is the boundary.

### `net_spread`

Scalar-input metric.

- *descriptive*: `gross_spread`, `cost_drag`, `estimated_cost_bps`,
  `turnover`, `holding_periods`.
- *short circuit*: `reason` = `no_gross_spread` / `no_turnover`, with
  `upstream_metric` and `upstream_reason`, as for `breakeven_cost`.

`holding_periods` is the cost-amortisation interval: the number of
**underlying return periods** between rebalances, the same unit
`compute_forward_return` normalises `gross_spread` to. It is neither the
evaluation-grid `overlap_periods` nor the turnover metrics' `rebalance_lag`.
Both helpers also record `n_groups` and `pairing_checked` when handed the
producing `MetricResult`s rather than bare floats.
