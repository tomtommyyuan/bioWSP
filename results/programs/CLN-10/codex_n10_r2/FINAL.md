# Final model

`weights.py` implements a deterministic, hand-written ranking model for death
from any cause within five years of breast-cancer diagnosis. It returns the
specified NumPy arrays, with 39 ReLU units: `W0` (2, 25), `b` (2,), `W1`
(39, 25), `b1` (39,), and `W2` (2, 39). Feature and class positions are
resolved by name. The alive-class logit is zero; the death-class logit is the
risk score. No weights were trained or fitted, and `build()` performs no file,
network, or process access.

The selected model achieved **dev AUROC 0.7960** on 407 people, including 95
deaths. This was the highest of ten permitted evaluations. After evaluation,
unused alternative-model branches were removed and the selected coefficients
were written directly; the resulting weight arrays are unchanged.

## Clinical rationale

All thresholds below are in the supplied standardized coordinates; they are
not raw ages, tumour sizes, or node counts.

- Age increases risk, with slopes 0.30 below z=0.20, 0.90 between z=0.20 and
  z=1.20, and 1.05 above z=1.20. This allows age-related mortality to become
  more influential at older ages, consistent with the all-cause endpoint.
- Tumour-size risk has slope 0.50 between z=-1.50 and z=1.00 and 0.20 above
  z=1.00. It is flat below z=-1.50.
- Positive-node risk starts at z=-0.48, approximately zero positive nodes.
  Its slopes are 1.35 up to z=0.20, 0.55 up to z=1.50, and 0.20 thereafter.
  The first involved nodes therefore matter more than additional nodes in
  already extensive disease.
- Higher histologic grade adds risk with coefficient 0.27. Standardized ER
  and PR positivity have coefficients -0.14 and -0.10; HER2 positivity has
  coefficient +0.12.
- Missingness indicators have zero weights. Median-imputed measurements
  retain their supplied values; missingness itself receives no assumed
  mortality association.

These are directional prognostic priors, not causal effects or fitted hazard
ratios. The intended benefit is to rank tumour burden and aggressive biology
while accounting for the additional mortality associated with older age.

## Expression and interaction

Each individual expression contribution is clipped to z in [-2.0, 2.5] to
limit the influence of extreme measurements. Its final coefficient is:

| Gene | Coefficient | Gene | Coefficient |
|---|---:|---|---:|
| MKI67 | +0.06 | ESR1 | -0.14 |
| AURKA | +0.10 | PGR | -0.09 |
| BIRC5 | +0.06 | ERBB2 | +0.08 |
| CCNB1 | +0.08 | GRB7 | +0.08 |
| MYBL2 | +0.05 | BCL2 | -0.20 |
| MMP11 | +0.12 | SCUBE2 | -0.07 |
| CD68 | +0.04 | BAG1 | -0.07 |
| GSTM1 | -0.05 | | |

The proliferation genes share an effect because they measure related biology.
Hormone-signalling and differentiation markers generally lower risk, while
HER2-related expression and invasion-associated MMP11 increase it.

Let `p` be the mean of the five **unclipped standardized** proliferation
measurements, and `e` the standardized ER-status indicator. Two additional
ReLU units contribute:

```text
0.35 * (relu(p + 2*e + 0.80) - relu(2*e + 0.80))
```

Within typical expression ranges, this adds a proliferation effect in
ER-positive tumours while leaving a smaller positive effect in ER-negative
tumours. This prior reflects the established prognostic use of proliferation
scores in hormone-receptor-positive disease. The interaction is not clipped;
the clipping described above applies to individual expression terms.

Nonlinear contributions are centered at the standardized origin, whose score
is -1.4. The intercept does not affect AUROC. Scores and any derived
probabilities are not calibrated estimates of absolute five-year mortality.

## All dev results

The reference in this table is evaluation 3. Every alternative was manually
specified from prognostic considerations; only aggregate evaluator output was
observed. No patient-level data or predictions were accessed.

| Evaluation | Hand-written alternative | AUROC | Accuracy | Sensitivity | Specificity |
|---:|---|---:|---:|---:|---:|
| 1 | Nonlinear clinical terms; initial modest expression effects | 0.7867 | 0.5971 | 0.884 | 0.510 |
| 2 | Clinical terms alone; expression effects zero | 0.7490 | 0.7789 | 0.263 | 0.936 |
| 3 | Initial expression coefficients doubled; nonlinear clinical reference | 0.7927 | 0.7789 | 0.421 | 0.888 |
| 4 | Reference with linear age, size and nodes (0.55, 0.40, 0.65) | 0.7866 | 0.7789 | 0.421 | 0.888 |
| 5 | Reference with age contributions multiplied by 1.5 | 0.7859 | 0.7740 | 0.453 | 0.872 |
| 6 | Reference with age contributions multiplied by 0.5 | 0.7897 | 0.7936 | 0.411 | 0.910 |
| 7 | Reference clinical terms; recurrence-score-inspired expression balance | 0.7827 | 0.7789 | 0.463 | 0.875 |
| 8 | Reference with size and node contributions multiplied by 1.5 | 0.7925 | 0.7764 | 0.411 | 0.888 |
| 9 | Reference clinical terms; greater AURKA and differentiation emphasis | 0.7919 | 0.7789 | 0.453 | 0.878 |
| 10 | Reference with halved individual proliferation effects plus ER interaction; selected | **0.7960** | 0.7666 | 0.347 | 0.894 |

Evaluation 1 used uncentered nonlinear terms. Evaluations 2–10 centered those
terms at zero, so threshold-based metrics for evaluation 1 reflect a different
intercept convention. Selection used AUROC only. Dev-guided selection can be
optimistic; hidden-test performance is unknown, and small dev differences do
not establish superiority in other populations.

## Validation

- `python3 check.py` passed for the final file, reporting 39 hidden units.
- `python3 run.py validate_model.py` passed synthetic checks for deterministic
  finite arrays, increasing risk with clinical burden and proliferation,
  decreasing risk with favourable expression markers, neutral missingness,
  correct feature/class reordering, the centered score, and the ER-dependent
  proliferation effect.
- All 10 dev evaluations were used. No training, optimization, regression,
  external data, or network access was used.
