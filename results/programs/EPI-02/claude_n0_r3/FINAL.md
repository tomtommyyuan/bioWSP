# Current-smoking score from blood methylation: hand-set linear model

**Model.** Linear (only `W0` and `b`). Only the `current_smoker` logit is used; the `never_smoker` logit is 0.
28 of the 63 sites are used. They are well-replicated smoking-associated CpGs from Joehanes 2016, Zeilinger 2013,
Shenker 2013 and Elliott 2014. The age sites (ELOVL2, KLF14, FHL2, EDARADD, etc.) get weight 0.

Each site is standardized with the TASK.md 1st–99th percentile range: the center is the midpoint and the scale is
range/4.65, which is about one SD. Then it gets a signed weight:
- **Hypomethylated in smokers (negative sign):**
  - AHRR cg05575921, weight 3. This is the strongest single marker known.
  - 2q37.1 cg21566642 (2), cg01940273 (1.5) and cg05951221 (1.5).
  - F2RL3 cg03636183 (1.5).
  - 6p21.33 cg06126421 (1.5).
  - GPR15 cg19859270 (1.2).
  - GFI1 cg09935388, cg12876356, cg18146737 and cg18316974 (0.6–1.0).
  - Other AHRR sites, other 2q37 and 6p21 sites, and PRSS23, RARA, CNTNAP2, NOS1AP and NFE2L2 (0.2–1.0).
- **Hypermethylated in smokers (positive sign):** MYO1G cg12803068 (1.0) and cg22132788 (0.5).

The bias puts the cutoff a little to the never-smoker side of the range midpoints. The training cohort is about
69% smokers, so its midpoints sit inside the smoker distribution. This cutoff only affects accuracy, sensitivity
and specificity; it does not change AUROC.

**Why I expect it to work.**
- In blood, smoking lowers methylation at AHRR, 2q37.1, F2RL3, GPR15, 6p21 and GFI1 in a strong, dose-dependent
  way. These effects have been replicated across many cohorts, and GSE50660 is one of the discovery cohorts.
- Each of cg05575921, cg21566642 and cg03636183 alone usually separates current from never smokers with an AUROC of
  about 0.85–0.95.
- Adding up many concordant markers, with weights in standardized units, cuts per-site noise and gives a ranking
  that holds up across cohorts. The two cohorts were processed by different depositors, which can shift the absolute
  beta values, but that shift barely affects the ranking.

**Testing.** `python3 check.py` passes: the weights have the right shapes, and the model runs on the synthetic
inputs. There was no real data, so I have no measured performance.
