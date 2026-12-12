# Hand-set current-smoking score from blood methylation

## What the model does
A linear model (no hidden layer). `score = sum_i w_i * (x_i - c_i)`, split symmetrically into
`logits[current_smoker] = +score/2`, `logits[never_smoker] = -score/2`.

Only 30 of the 63 sites are used, all of them CpGs that published blood EWAS of smoking have found again and again.
The other 33 sites (age clocks such as ELOVL2, FHL2, KLF14, EDARADD, and other loci with no clear smoking effect)
get weight 0.

- **Direction**: almost all of the used sites lose methylation in current smokers (negative weight). The two MYO1G
  sites gain methylation in smokers (positive weight).
- **Strength**: a prior weight from how big and how reproducible the effect is in the literature:
  AHRR cg05575921 (3.0) > 2q37.1 cg21566642 (2.0) > cg01940273, cg05951221, F2RL3 cg03636183 (1.5) >
  GPR15 cg19859270, GFI1 cg09935388, 6p21.33 cg06126421, AHRR cg23576855 (1.0) > smaller loci (0.2 to 0.7:
  other AHRR/GFI1/6p21.33 CpGs, MYO1G, PRSS23, RARA, CNTNAP2, ANPEP, LRP5, CPOX, NFE2L2).
- **Scaling**: each weight is divided by the site's 1st to 99th percentile range from TASK.md, so a site counts
  by where a sample falls within its usual range, not by its raw beta spread.
- **Offset**: each site's neutral point sits at 60% of its range (40% for the MYO1G sites, which go the other way).
  Never smokers sit near the methylated end of these sites, so a typical never smoker scores negative and a
  clearly hypomethylated smoker scores positive. The cut is kept fairly strict because current smokers are a small
  minority of the test cohort.

## Why I expect it to work
- AHRR cg05575921, the 2q37.1 CpGs, F2RL3 cg03636183 and GPR15 cg19859270 are the strongest and most replicated
  markers of smoking in blood. Each one alone separates current from never smokers with an AUROC of about 0.8 to 0.9
  or more in most cohorts, and summing several of them with fixed weights makes the result more robust.
- Fixed weights put on a scale by range don't depend on either cohort's quirks. A batch shift between GSE85210 and
  GSE50660 can move the threshold, and so the accuracy, sensitivity and specificity, but the ranking mostly
  survives, and AUROC depends only on the ranking.
- Sanity check on hand-built profiles (`sanity.py`, run with `run.py`): a never-smoker-like profile (sites at 80 to
  90% of their range) scores -2.2 to -3.2; light and heavy smoker profiles score +0.5 and +3.8.

## Caveats
- I have not seen any data, so the threshold (score > 0) is a guess. Accuracy and the share predicted to smoke may be
  off if the test cohort's betas sit higher or lower than the training cohort's. AUROC is not affected by this.
