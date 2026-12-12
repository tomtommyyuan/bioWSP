# Final model: hand-weighted linear smoking methylation score

## What it does
A linear model (no hidden layer). Only `logits[1]` (current_smoker) is nonzero, so
score = sum over 34 sites of w_i * (x_i - mid_i) / span_i, scaled down by a constant.
- `mid_i` and `span_i` are the midpoint and width of the 1st–99th percentile beta range in TASK.md. They only put
  the sites on a common scale and centre them; nothing was fitted.
- Signs and sizes come from the large published blood EWAS of smoking (Zeilinger 2013, Joehanes 2016 and others).
  Most smoking CpGs lose methylation in smokers, so their weights are negative:
  - AHRR cg05575921: weight 3, the strongest marker. Other AHRR sites (cg23576855, cg21161138, cg25648203,
    cg26703534, cg14817490) get smaller weights.
  - 2q37.1 sites: cg21566642 (2), cg05951221 and cg01940273 (1.5 each), cg03329539, cg27241845.
  - F2RL3 cg03636183 (1.5) and 6p21.33 cg06126421 (1.5), plus cg24859433 and cg15342087.
  - GPR15 cg19859270 (1).
  - GFI1, four sites (0.6–0.8 each).
  - Smaller weights for PRSS23, RARA, CNTNAP2, ANPEP, LRP5, CPOX, NFE2L2 and a few others.
  - The two MYO1G sites (cg22132788, cg12803068) gain methylation in smokers, so their weights are positive.
- The age-related sites (ELOVL2, KLF14, FHL2, EDARADD, etc.) and sites I don't know well get weight 0.

## Why I expect it to work
Smoking lowers methylation at AHRR, 2q37.1, F2RL3, GPR15 and GFI1 by large amounts, and these effects have
replicated across many cohorts. Adding up many such sites makes the score robust when a single probe is noisy.
Only the ranking counts for AUROC, so a shift in beta values between cohorts (from each cohort's own processing)
mostly changes where the score > 0 cut falls, not the AUROC.

## Dev results (1 eval_dev.py call)
AUROC 0.9972, accuracy 0.8571, sensitivity 0.784, specificity 1.000, predicted smoker 51.8% (56 persons).
The cut at the range midpoint is a little conservative: it misses some smokers but has no false positives. I left the
bias as it is because the hidden cohort likely has fewer smokers than the dev set.
