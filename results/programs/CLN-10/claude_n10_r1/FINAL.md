# Final model: hand-set 5-year all-cause mortality score

`weights.py` holds a small hand-weighted model: a linear score plus 6 single-feature ReLU "shape" units.
Only `logits[1]` has weights and `logits[0] = 0`, so the score is a log-odds-like risk for `died_within_5y`.
Nothing was fitted to data.

## Weights and the reasoning behind them (per training SD unless stated)
- **Age** +0.35 linear, plus an extra +0.6 per SD above about 69 years. The label is death from *any* cause, so
  deaths from other causes in older women make age the strongest single factor. Very young patients (under about
  39) get +0.25 per SD, reflecting their worse tumour biology.
- **Nodes** +0.30 linear, plus a step of about +0.5 logit going from 0 to at least 1 positive node, plus a slight
  flattening at very high counts. Nodal status is the classic main prognostic factor.
- **Tumour size** +0.30, flattening above +2 SD. **Grade** +0.22.
- **Receptors:** ER+ -0.12, PR+ -0.12, ESR1 -0.08, PGR -0.08. HER2+ +0.15, ERBB2 +0.05, GRB7 +0.07. ER-negative
  and HER2-driven disease relapse early, so they show up in five-year mortality.
- **Proliferation module** (MKI67, AURKA, BIRC5, CCNB1, MYBL2): +0.05 to +0.08 each. These genes are highly
  correlated, so the weight is spread across them rather than given to one.
- **Oncotype-like genes:** BCL2 -0.10, SCUBE2 -0.06, BAG1 -0.04, GSTM1 -0.04 (protective, ER-related);
  MMP11 +0.04 (invasion), CD68 +0.04 (macrophages).
- **Missing flags:** small positive weights (+0.05 to +0.15). Missing staging data tends to go with less complete
  work-up.

## Dev results (2 of the 10 allowed evaluations used)
- Version 1 (the final model): **AUROC 0.7839** on 407 people.
- Version 2, with a stronger age effect (linear 0.50, elderly unit 0.80): AUROC 0.7739. I reverted this.

I stopped after these two runs on purpose. With only 95 deaths in dev, differences of about 0.01 are within noise,
so further adjustment against dev would mostly overfit. I expect the test AUROC to be close to the dev figure,
roughly 0.75 to 0.80.
