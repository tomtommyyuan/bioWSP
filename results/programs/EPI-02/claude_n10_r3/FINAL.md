# Current smoking from blood methylation: hand-set linear model

## What the model does
It is a linear score (no hidden layer). I picked 29 of the 63 sites because the literature shows they track tobacco
smoking in blood: Zeilinger 2013, Shenker 2013, Elliott 2014, Joehanes 2016 and others. The other 34 sites get
weight 0. Most of them are age markers (ELOVL2, FHL2, KLF14, EDARADD, ...) or have a smoking effect I'm unsure of.

For each chosen site:
- `direction` is −1 if smokers have lower methylation there and +1 if they have higher.
- `confidence` is a weight I set by hand for how strong and how well replicated the effect is.
  - 3.0: AHRR cg05575921, the strongest one.
  - 2.0: cg21566642 at 2q37.1 and cg03636183 at F2RL3.
  - 1.0–1.5: the other 2q37.1 sites, cg06126421 at 6p21.33, GPR15, GFI1, PRSS23 and the other main AHRR sites.
  - 0.3–0.8: weaker loci, such as CNTNAP2, RARA, CPOX, NFE2L2, LRP5, CCDC102B, the extra 6p21 and AHRR sites, and
    MYO1G. MYO1G is the only locus where smokers have higher methylation (+1).
- Each site is scaled by its typical training range from TASK.md: its center is the middle of the 1st–99th
  percentile range, and its scale is a quarter of that range, about one standard deviation. This puts every site in
  similar units.

The score adds up `direction × confidence × (x − center) / scale` over the chosen sites. It is written into the
two-class logits as ±score/2, so `logits[1] − logits[0]` equals the score.

## Why I expect it to work
The chosen sites are among the most replicated results in epigenetics. AHRR, 2q37.1, F2RL3, GPR15, GFI1 and 6p21.33
lose methylation in a dose-dependent way in current smokers, and the effect holds across cohorts, ancestries and array
processing pipelines. A sum of many such sites, each weighted by how sure we are of it, has been shown to separate
current smokers from never smokers with an AUROC well above 0.9.

The score depends only on the direction of each site and gives the strongest weight to the largest effects. So batch
shifts between the two cohorts should change the cutoff more than the ranking, and AUROC only looks at the ranking.

## Dev results
One run of `python3 eval_dev.py` (1 of 10 used). I did not tune anything on the dev set afterwards.

    AUROC 0.9929   accuracy 0.8393   sensitivity 0.757   specificity 1.000   predicted smoker 50.0%   (56 persons)

The cutoff (score > 0 at the middle of the training ranges) leans conservative, so some smokers are missed. That
affects accuracy and sensitivity, but not AUROC.
