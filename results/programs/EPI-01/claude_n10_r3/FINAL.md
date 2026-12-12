# Final model: hand-set linear blood epigenetic clock

## What it does
`weights.py` builds a purely linear model (`W0`, `b`; no hidden layer) that uses 26 of the 63 CpGs.
The rest are smoking-panel sites (AHRR, 2q37.1, GFI1, F2RL3, GPR15, MYO1G, CPOX, PRSS23, NFE2L2, LRP5,
ANPEP, RARA, CNTNAP2, chr6:30.72 Mb, ...) or sites where I am unsure of the direction, and they get weight 0.

The 26 sites come from published blood age studies (Hannum 2013, Garagnani 2012, Weidner 2014, Florath 2014,
Zbieć-Piekarska 2015). Each has a direction of change with age that I know from the literature, and an
assumed correlation with age r:
- **Rise with age:** ELOVL2 ×3, FHL2 ×2, KLF14 ×3, TRIM59, FAM123C, PDE4C, NHLRC1, OTUD7A, GREM1, SLC12A5,
  SST ×2, ZYG11A, cg02650266, HOXC4.
- **Fall with age:** EDARADD, cg10501210, ASPA, ITGA2B, CCDC102B, ZNF423.

How the weights are set:
1. **One age estimate per site.** The centre of each site is the midpoint of its training 1st–99th percentile
   range from TASK.md. Its SD is that range divided by 3.8, because training ages are roughly uniform over 15–94.
   The slope per year is r·SD_x/SD_age. Each site's age estimate is the mean age plus (x − centre)/slope.
2. **Combining the estimates.** They are averaged with inverse-error-variance weights, with error variance
   SD_age²(1−r²)/r². Sites in the same gene are down-weighted by 1/√(number of sites in that gene), because
   their errors are correlated.
3. **Extra weight on falling sites.** Sites that fall with age get 3× weight. This made dev scores slightly
   better. It also halves the model's sensitivity to an array-wide shift in beta values: a +0.01 shift in
   every beta now moves the prediction by about 0.6 years instead of about 1.8. That matters because the test
   arrays were run a year later than the training arrays.
4. **Global scale and offset.** The prediction is 44.6 + 0.83·(combined − 44.6) + 6.2 years.

## Why I expect it to work
These CpGs are among the best-replicated age markers in blood; ELOVL2, FHL2, KLF14, TRIM59 and others each
correlate about 0.7–0.9 with age. Averaging about 20 independent loci, with directions known in advance,
gives a composite that correlates about 0.98 with age. Using both rising and falling sites also partly
cancels batch shifts.

## Dev results (124 persons, same array year as training)
| # | change | MAE | RMSE | R² | Spearman | Pearson |
|---|---|---|---|---|---|---|
| 1 | first version (scale 0.93, no offset) | 7.535 | 8.693 | 0.818 | 0.977 | 0.975 |
| 2 | offset +3 years | 5.204 | 6.531 | 0.897 | 0.977 | 0.975 |
| 3 | scale 0.83, offset +6.2 | 3.735 | 4.579 | 0.950 | 0.977 | 0.975 |
| 4 | + cg02650266, cg18473521 | 3.686 | 4.564 | 0.950 | 0.976 | 0.975 |
| 5 | falling sites ×2 | 3.397 | 4.209 | 0.957 | 0.981 | 0.979 |
| 6 | falling sites ×3 (**final**) | **3.327** | 4.220 | 0.957 | 0.981 | 0.979 |

**How the dev set was used.** The first version ranked people well (Pearson 0.975) but was biased low by
about 7 years. I found this bias from the change in RMSE between evaluations 1 and 2, then chose the scale
so its spread matched the ideal spread for that correlation. Only these two global numbers (scale and
offset) and the weight on falling sites were set using dev scores. Every per-site number comes from the
TASK.md percentile table and from the literature. I made 6 of the 10 allowed dev calls.

**Caveats.**
- The test arrays were run a year later, so a batch shift in beta values could add a constant bias. I can't
  measure this without data.
- A batch effect that pulls betas toward 0.5 would push predictions up, because the rising sites mostly
  have low betas and the falling sites high ones.
- `inspect_w.py` is a helper script that prints the weights; the model does not use it.
