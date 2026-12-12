# Final model: hand-weighted linear smoking score

**What it does.** `weights.py` builds a linear model. Of the 63 CpGs, 32 well-known smoking-associated
sites get a nonzero weight; the other 31 (mostly the age-clock sites such as ELOVL2, FHL2, KLF14,
EDARADD and TRIM59) get 0. For each weighted site:

- The beta value is put on a common scale: it is centred at the midpoint of the site's 1st–99th
  percentile range from TASK.md and divided by (range / 4), which is roughly one SD.
- It is multiplied by a direction: −1 for sites that lose methylation in smokers (nearly all of
  them) and +1 for the two MYO1G sites, which gain methylation.
- It is multiplied by a strength I chose from how large and how well replicated the effect is in
  blood EWAS of smoking (Zeilinger 2013, Joehanes 2016, Shenker 2013, Elliott 2014 and others).

score = Σ strength × direction × z + bias, split evenly as ±score/2 across the two logits.

**Strengths:**
- **3.0:** AHRR cg05575921, the strongest and most replicated marker.
- **2.0:** 2q37 cg21566642.
- **1.5:** cg01940273, cg05951221, F2RL3 cg03636183 and 6p21 cg06126421.
- **1.0–1.2:** GPR15 cg19859270, GFI1 cg09935388 / cg12876356 / cg18146737 and AHRR cg23576855.
- **0.2–0.8:** the remaining sites at AHRR, GFI1, PRSS23, MYO1G, 2q37 and 6p21, plus CPOX, RARA,
  CNTNAP2, NFE2L2, NOS1AP, LRP5, 12q21 and 1p36.

**Bias.** The bias puts score 0 about 45% of the way from the never-smoker end of the ranges toward
the smoker end. Never smokers cluster near the high-methylation end of these sites.

**Checks.**
- `python3 check.py` passes.
- `sanity.py` (run with `python3 run.py sanity.py`) scores made-up profiles moved from the
  never-smoker end toward the smoker end of every site. The score rose steadily, from about −44 to
  +21, before I moved the bias up by 5. That shifts every score by the same amount, so the ranking
  does not change.
- I could not test the model on real data, so how well it performs is unknown.

**Why I expect it to work.**
- Smoking lowers methylation at AHRR, 2q37, F2RL3, GPR15, GFI1 and 6p21 in blood. These are among
  the largest and most reproducible effects in methylation studies, and in many cohorts the AHRR
  site alone separates current from never smokers with an AUROC above 0.9.
- Combining several independent loci averages out noise at any single site.
- Scaling each site by its own range keeps sites with a narrow spread (GPR15, CPOX) from being
  swamped by sites with a wide one.
- Only the ranking matters for AUROC. A linear score built from strong, correctly signed markers
  should hold up even though the test cohort was processed differently from the training cohort.
- Batch offsets between the cohorts mainly affect the threshold, which only changes the accuracy,
  sensitivity and specificity figures.
- One risk: the test cohort has few current smokers (about 22 of 201) and many never smokers, so
  the accuracy-type figures depend on where the threshold falls.
