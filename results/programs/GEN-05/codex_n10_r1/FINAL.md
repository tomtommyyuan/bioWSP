# Final hand-written LD transfer model

`weights.py` contains the selected model: candidate 9, with dev **AUPRC
0.9045** and **AUROC 0.9628**. Its SHA-256 prefix reported by the checker is
`95c38f0e5227`, matching the evaluated candidate. All ten permitted dev
evaluations were used. The hidden test set was not evaluated.

The model uses a linear term and ten ReLU units. Every coefficient and
breakpoint was specified by hand; there was no training, optimizer,
regression, synthetic-data fitting, or access to individual dev examples.
Dev aggregate scores were used to compare the hand-written hypotheses and
select the final candidate. `build()` uses only its feature/class names and
NumPy, is deterministic, and performs no file, network, or process access.

## Biological reasoning

Compatible target marginal frequencies are necessary for strong target LD,
although they do not establish co-occurrence. For minor-allele frequencies
`u <= v <= 0.5`, the largest possible squared correlation is

```
r2_max = u * (1 - v) / (v * (1 - u)).
```

This handles either alternate-allele phase. Writing the mean MAF as `m_raw`
and the absolute MAF gap as `d_raw`, the approximate maximum allowable gap
at an r-squared threshold `t` is

```
d_raw <= 2 * (1 - t) / (1 + t) * m_raw * (1 - m_raw).
```

Thus frequency discrepancies matter more for rare alleles. The model
strongly penalizes the target MAF difference and adds ReLU penalties
approximating compatibility limits at r-squared values 0.95, 0.90, and 0.80.
These are heuristic approximations, not exact feasibility tests: the true
standardization means and scales were not supplied. The small affine MAF
alignment and approximate breakpoints come from the percentile ranges in
`TASK.md`; the steeper rare-allele envelopes approximate curvature.

Stronger European LD and shorter distance supply supporting evidence for
shared haplotype structure. Nearly complete European LD gets an extra
bonus. Frequency shifts receive a weak penalty. A small bonus for almost
identical target alternate frequencies uses the supplied exact difference
feature to refine close matches. There is no general penalty for a large
alternate-frequency difference, which can coexist with high LD in
repulsion phase. Substitution type receives zero weight because it offers
little direct evidence about the pair's haplotype association.

## Exact score

For the standardized inputs in the specified order, define

```
d = x[8] - 0.985 * x[9] + 0.015
m = (x[8] + x[9]) / 2
h(c, a) = relu(d - c - a*m) + relu(-d - c - a*m)

score = 0.80*x[0] - 0.50*x[13] - 0.10*(x[11] + x[12])
        - 8*abs(d)
        - 8*h(0.30, 0.17)
        - 4*h(0.07, 0.035)
        - 4*h(0.14, 0.07)
        + 3*relu(-x[10] - 0.65)
        + 2*relu(x[0] - 0.95)
```

The `ld_not_retained` logit is zero; the `ld_retained` logit is this score.
Feature and class positions are looked up by name. The score is intended
for ranking and is not a calibrated probability. The zero-score threshold
predicts 19.2% retained on dev, whose observed retained fraction is 29.1%.

## All dev results

Each row was one evaluation of 18,308 pairs, including 5,323 retained pairs.
The corresponding `weights_vNN.py` files preserve the exact candidates.

| Call | Hand-written hypothesis | AUPRC | AUROC | Predicted retained |
|---|---|---:|---:|---:|
| 1 | Initial MAF-gap, alternate-gap, source-LD, distance, and shift score | 0.8397 | 0.9180 | 29.9% |
| 2 | Stronger target frequency compatibility | 0.8685 | 0.9306 | 30.0% |
| 3 | Add rare-allele compatibility and near-perfect source-LD terms | 0.8829 | 0.9433 | 29.2% |
| 4 | Add a source alternate-gap phase correction to call 3 | 0.8485 | 0.9434 | 28.1% |
| 5 | Remove the general alternate-gap penalty from call 3 | 0.8929 | 0.9588 | 17.3% |
| 6 | Add approximate 0.95 and 0.90 compatibility penalties to call 5 | 0.8990 | 0.9615 | 16.2% |
| 7 | Add a general common-allele age penalty to call 6 | 0.8965 | 0.9595 | 16.3% |
| 8 | Add a near-equal target alternate-frequency bonus to call 6 | 0.9027 | 0.9623 | 18.5% |
| **9** | **Strengthen the near-perfect source-LD bonus in call 8; selected** | **0.9045** | **0.9628** | **19.2%** |
| 10 | Strengthen the distance penalty in call 9 | 0.9001 | 0.9616 | 19.4% |

## Validation and limits

After restoring candidate 9, `python3 check.py` passed with `W0 (2, 16)`,
four nonzero linear coefficients, and `H=10`. The selected file's checker
hash matched its dev evaluation hash.

`python3 run.py sanity_model.py` also passed. These synthetic checks cover
determinism, finite arrays, increasing penalties for MAF gaps in both
directions, stricter compatibility at lower MAF, source-LD and distance
monotonicity, and invariance to feature/class list reordering. They do not
fit or adjust any parameters.

Marginal frequencies cannot identify target haplotype association: even
equal frequencies can accompany low target LD. Physical distance also
does not reveal recombination hotspots. The approximated standardization
and these missing joint-haplotype inputs limit the model. Selecting among
ten candidates can make the best dev result optimistic; performance on
the held-out locus groups remains unknown.
