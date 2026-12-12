# Hand-written blood methylation age model

The final model is in `weights.py`. It uses seven CpGs and returns a weighted
age estimate clipped to the supplied age range, 15 to 94 years. All other
features have zero weight. Its best observed dev MAE is **3.182 years** on
124 people, from evaluation 10 of 10.

## Final prediction

Before clipping, the prediction in years is:

```text
age = -19.9075
      + 88.00 * cg16867657
      + 22.00 * cg06639320
      + 17.60 * cg22454769
      + 41.25 * cg07553761
      + 16.50 * cg14361627
      - 22.00 * cg09809672
      - 22.00 * cg19283806
prediction = min(94, max(15, age))
```

The implementation constructs this expression from the following hand-written
component clocks, each operating on the unscaled methylation beta value:

| CpG | Gene | Component age | Final share |
|---|---|---|---:|
| cg16867657 | ELOVL2 | 200 beta - 70 | 0.40 |
| cg06639320 | FHL2 | 200 beta - 50 | 0.10 |
| cg22454769 | FHL2 | 160 beta - 26 | 0.10 |
| cg07553761 | TRIM59 | 250 beta - 22.5 | 0.15 |
| cg14361627 | KLF14 | 300 beta - 15 | 0.05 |
| cg09809672 | EDARADD | -200 beta + 160 | 0.10 |
| cg19283806 | CCDC102B | -200 beta + 115 | 0.10 |

If their weighted average is `a`, the final unbounded age is
`44.6 + 1.10 * (a - 44.6) - 2.0`. The 1.10 scale and two-year offset are
hand-set alternatives compared using aggregate dev scores; they were not
computed by regression or an optimizer. The reference age 44.6 comes from
TASK.md. The individual clock slopes and intercepts are approximate adult
beta-to-age anchors informed by the supplied ranges and known age directions.

The two hidden ReLU units implement only the bounds:
`15 + relu(age - 15) - relu(age - 94)`. Thus `W0` is zero, `b` is 15,
both rows of `W1` contain the unbounded age coefficients, `b1` contains
the age intercept minus 15 and minus 94, and `W2` is `[1, -1]`.

## Biological rationale

ELOVL2 is a strong blood age marker and receives the largest share. Methylation
increases with adult age at the selected ELOVL2, FHL2, TRIM59, and KLF14 sites.
The selected EDARADD and CCDC102B sites contribute decreasing-methylation age
signals. Combining these loci can reduce dependence on noise at any one site.
Smoking-associated loci such as AHRR, GFI1, and F2RL3 are excluded because
smoking history is not the target. Bounding predictions uses the age support
provided in the task.

## All dev results

Each row is one successful call to `python3 eval_dev.py`. All scores use the
same 124-person dev set. MAE and RMSE are in years.

| Call | Hand-written candidate | MAE | RMSE | R² | Spearman | Pearson |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ELOVL2 alone: 200 beta - 65 | 6.947 | 8.208 | 0.8379 | 0.9571 | 0.9535 |
| 2 | ASPA/ITGA2B/PDE4C three-site formula | 9.897 | 11.734 | 0.6687 | 0.8475 | 0.8284 |
| 3 | Five sites, ELOVL2 share 0.60 | 3.976 | 4.970 | 0.9406 | 0.9693 | 0.9720 |
| 4 | Five sites, ELOVL2 share 0.40 | 4.076 | 4.998 | 0.9399 | 0.9698 | 0.9734 |
| 5 | Five-site core plus two neighboring ELOVL2 CpGs | 4.112 | 5.146 | 0.9363 | 0.9709 | 0.9705 |
| 6 | Seven sites, EDARADD and CCDC102B shares 0.05 each | 4.052 | 4.916 | 0.9418 | 0.9747 | 0.9763 |
| 7 | Candidate 6 with 1.10 age scale about 44.6 | 3.765 | 4.722 | 0.9464 | 0.9744 | 0.9773 |
| 8 | 90% candidate 6 plus 10% three-site formula, then age scale | 3.815 | 4.756 | 0.9456 | 0.9738 | 0.9763 |
| 9 | Candidate 7 with a two-year downward offset | 3.217 | 4.267 | 0.9562 | 0.9744 | 0.9779 |
| **10** | **Candidate 9 with EDARADD and CCDC102B shares 0.10 each** | **3.182** | **4.099** | **0.9596** | **0.9779** | **0.9804** |

Candidate 2 was `38 - 26.4*ASPA - 23.7*ITGA2B + 164.7*PDE4C`, using
cg02228185, cg25809905, and cg17861230 respectively. Candidates 3 onward
used the same 15--94 final clipping rule.

For reproducibility, candidate 3 used the first five component clocks in
the table above with shares `(0.60, 0.10, 0.10, 0.15, 0.05)`; candidate 4
used `(0.40, 0.15, 0.15, 0.20, 0.10)`. Candidate 5 started from candidate 3,
reduced cg16867657's share to 0.40, and added shares of 0.10 each for
cg24724428 (`200 beta - 5`) and cg21572722 (`320 beta - 90`). Candidate 6
used the final seven component clocks with shares
`(0.50, 0.10, 0.10, 0.15, 0.05, 0.05, 0.05)`. Candidates 7--10 made the
changes shown in the results table. Candidate 10 reduced cg16867657's
share to 0.40 to keep the shares summing to one.

## Validation and limitations

The model uses only NumPy and deterministic arithmetic on feature names and
hand-written constants. `build()` does not read files, access the network,
start processes, or fit parameters. No participant-level data were accessed.
Aggregate dev metrics were used to select among the ten manually specified
candidates. The final model passes `python3 check.py` with two hidden units
and seven active input features.

The reported score is the best dev result after those comparisons, not a
hidden-test measurement. The hidden samples were processed in a different
year; batch shifts may change accuracy. The component clocks and age bounds
are intended for the whole-blood adult age range described in TASK.md.
