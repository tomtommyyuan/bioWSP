# Hand-written blood methylation age model

**Model:** a linear model (only `W0` and `b`, no hidden layer). It uses 25 of the 63 sites. The other 38 get weight 0. Most of those are well-known smoking markers (AHRR, F2RL3, GFI1, the chr2q37 and chr6p21 sites, MYO1G, GPR15, CPOX, PRSS23, CNTNAP2, NFE2L2, RARA and so on), plus a few sites whose link to age I don't know well.

**Sites used (direction with age, from published blood age-clock studies):**
- **Rise with age:** ELOVL2 (3 CpGs), FHL2 (2), TRIM59, KLF14 (3), PDE4C, NHLRC1, FAM123C, ZYG11A, OTUD7A, SST (2), SLC12A5, GREM1, HOXC4
- **Fall with age:** C1orf132/MIR29B2CHG (cg10501210), CCDC102B, EDARADD, ASPA, ITGA2B, ZNF423

**How the weights were set (rules only, nothing fitted):**
1. For each site I guessed a correlation with age, r, from the literature. ELOVL2 cg16867657 gets about 0.92 and the weaker markers get about 0.55 to 0.7.
2. I turned each site into its own age estimate using the 1st–99th percentile range from TASK.md:
   - The middle of the beta range maps to about age 52 for clean markers, which is the middle of the 1st–99th age percentiles. For noisier markers it maps closer to the mean age of 44.6.
   - Half the beta range is about c·SD(beta). c is 1.69 for an age-shaped distribution and moves toward 2.33, the normal-distribution value, as noise grows.
   - Since slope = r·SD(beta)/SD(age), each estimate is `age_i = a_mid + sign·(x − mid)·c·21.3/(half·r)`.
3. I averaged the per-site estimates, each weighted by its expected precision r²/(1−r²). This leans on ELOVL2, FHL2, TRIM59 and C1orf132.
4. I pulled the combined estimate 5% toward the mean age of 44.6. The averaged estimate still has some error, and this shrinkage lowers its expected loss.

**Why I expect it to work:** these CpGs are among the most reproducible age markers in blood. Several of them (ELOVL2, FHL2, KLF14, TRIM59, C1orf132) are the core of forensic age models, which reach errors of about 3–5 years from 5 sites or fewer. Averaging about 25 calibrated estimates cancels much of the noise from any single site. The scale comes from the observed beta ranges and the known age spread, not from guessed raw slopes, so predictions should land in years on the right scale.

**Expected result:** an MAE of very roughly 4–6 years, against about 17 for predicting the median. Nothing was scored, so this is a guess.

**Risks:**
- The guessed r values set the scale of each site's estimate, so errors in them change how stretched or compressed the predictions are.
- The test samples were run on the arrays a year later. If that run shifted beta levels, every prediction would move by a fixed offset.
- A few sites behave nonlinearly at their extremes, notably cg07955995 and cg04875128, which have very low lower bounds.
