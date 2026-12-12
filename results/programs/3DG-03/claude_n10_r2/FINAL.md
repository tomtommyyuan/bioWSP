# Final model: hand-set linear scorer for promoter–enhancer PCHi-C contact (monocytes)

`weights.py` builds a **linear** model (no hidden layer in the final version). Only the `detected` logit is
non-zero, so score = Σ wᵢ·xᵢ − 3.5. All weights were set by hand and nothing was fitted.

| input | weight | rationale |
|---|---|---|
| log10_distance | −1.0 | Contact frequency and CHiCAGO calls drop off with genomic distance |
| other_end_enhancer_fraction | +0.2 | More of the fragment covered by a joint K4me1/K27ac peak means a stronger enhancer |
| other_end_h3k4me1_fraction | 0 | Ambiguous: broad K4me1 can mean primed rather than active, and coverage is partly a fragment-length effect |
| other_end_h3k27ac_fraction | +0.2 | Active-enhancer coverage |
| other_end_h3k4me1_signal | +0.2 | Enhancer strength |
| other_end_h3k27ac_signal | +0.4 | Activity of the enhancer, the best single enhancer-side marker |
| bait_h3k27ac_present | +1.6 | Active promoters form many more loops and give more reads, so CHiCAGO has more power for them |
| bait_h3k27ac_signal | +0.6 | Promoter activity |
| bait_h3k27ac_fraction | +0.3 | Promoter activity |
| bait_h3k4me1_present | +0.6 | Promoter in an active or primed regulatory neighbourhood |
| bait_h3k4me1_signal | +0.3 | Same reason |
| bait_h3k4me1_fraction | 0 | |

**Why it should work:** whether a pair is detected depends on three things. Distance matters most. Next is
how active the promoter is, which reflects both how many loops it makes and how many reads its bait gets. Last
comes the strength of the enhancer. On dev, the promoter-side terms turned out to matter more than the
enhancer-side terms. That makes sense because every candidate is already a marked enhancer, so the enhancer
features vary less from pair to pair.

## Dev results (9 of 10 evaluations used; dev set 17,753 pairs, 4.28% detected)

| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | first guess: dist −1.0, light bait weights, fractions 0 | 0.1068 | 0.7478 |
| 2 | dist −1.6 | 0.1001 | 0.7475 |
| 3 | dist −1.0, enhancer fractions −0.2 | 0.0944 | 0.7300 |
| 4 | enhancer fractions +0.2 / 0 / +0.2 | 0.1090 | 0.7387 |
| 5 | bait weights ×2 | 0.1269 | 0.7534 |
| 6 | bait weights ×3 (relative to #4) | **0.1323** | **0.7558** |
| 7 | #6 with stronger enhancer signals (0.3 / 0.7) | 0.1244 | 0.7430 |
| 8 | #6 with dist −0.7 | 0.1303 | 0.7455 |
| 9 | #6 plus a ReLU hinge flattening distance below ~65 kb | 0.1226 | 0.7535 |

The final `weights.py` has exactly the weights of run 6: AUPRC 0.1323 and AUROC 0.7558 on dev, against a
random baseline of about 0.043. At score > 0, run 6 had sensitivity 0.404 and specificity 0.896, with 11.7% of
pairs predicted detected. The hinge code from run 9 is still in the file but switched off
(`USE_SHORT_HINGE = False`), so the model is again purely linear. I did not re-evaluate the final file on dev
because its weights are identical to run 6. `check.py` passes.

Caveat: I picked among these variants using dev scores, so the dev AUPRC is slightly optimistic for the test
chromosomes.
