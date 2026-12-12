The final model is in `weights.py`. It uses 34 hand-written ReLU units to
approximate a statistical-power score. Its coefficients match dev evaluation 8:
**AUPRC 0.6717, AUROC 0.9889**. All 10 permitted dev evaluations were used.

For a shared per-allele effect, expected target signal is approximately

    |Z_target| ≈ |Z_discovery| × sqrt(N_target / N_discovery)
                               × sqrt(H_target / H_discovery),
    H = 2 × MAF × (1 − MAF).

The model works on the logarithm of this relationship. Strong discovery
evidence, a larger effective target sample, and a favorable target-to-discovery
genotype-variance ratio increase the ranking score. Stronger target signal
supports both the same-direction and corrected-significance requirements.

Because raw training means and standard deviations are unavailable, the model
uses explicit approximations from the task's summary and statistical reasoning:

- Discovery signal: a linear spline through
  `0.5 * log((x_abs_z + 1.6)**2 - 0.5)`. The offset approximates the missing
  raw Z scale. Subtracting 0.5 inside the square is a heuristic that shrinks
  weaker selected signals more, accounting approximately for winner's curse.
  The spline holds constant below −0.75 and above 80 standardized units.
- Frequency: approximate discovery MAF as `0.5 * (x_maf_discovery + 1.18) / 3.19`
  and target MAF as `0.5 * (x_maf_target + 1.13) / 3.13`. Clamp each to
  `[0.01, 0.5]`, and approximate `log(2*f*(1-f))` by a spline. Add half the
  target value and subtract half the discovery value. The 1% floor limits
  sensitivity to uncertain reconstruction near zero frequency.
- Sample size: add `0.25 * x_log_effective_n_ratio`, corresponding to an assumed
  standard deviation of 0.5 in the unstandardized natural-log ratio.

The other features have zero influence. Signed effects should not affect
replication power; the model uses absolute Z. European LD does not establish
South Asian tagging, and the tested LD penalties reduced dev performance.
Absolute effect sizes also depend on trait scale; their tested contribution
did not improve the selected model.

Every coefficient and spline knot was specified by hand, or calculated directly
from these fixed formulas. No optimizer, regression, gradient updates, training
data, or target association outcomes were used. `build()` uses NumPy only,
performs no I/O, and looks up features and classes by name.

The dev set has 5 positives among 2,402 leads, a prevalence of approximately
0.00208. Results below are exactly the rounded metrics printed by the evaluator.
The sample coefficient is the weight on standardized log effective N ratio;
the full frequency correction uses coefficients −0.5 and +0.5.

| Evaluation | Hand-written candidate | AUPRC | AUROC |
|---|---|---:|---:|
| 1 | Absolute discovery Z alone | 0.4861 | 0.9819 |
| 2 | Log power; sample coefficient 0.10; MAF floor 0.002 | 0.6449 | 0.9860 |
| 3 | Evaluation 2 plus LD and frequency-divergence penalties | 0.5997 | 0.9832 |
| 4 | Evaluation 3 with sample coefficient 0.25 | 0.5872 | 0.9846 |
| 5 | Log power; sample coefficient 0.25; MAF floor 0.002 | 0.6708 | 0.9873 |
| 6 | Evaluation 5 with frequency correction halved | 0.5655 | 0.9877 |
| 7 | Evaluation 5 with MAF floor 0.01 | 0.6711 | 0.9878 |
| **8** | **Evaluation 7 plus discovery-signal shrinkage; final choice** | **0.6717** | **0.9889** |
| 9 | Evaluation 8 with sample coefficient 0.50 | 0.2342 | 0.9844 |
| 10 | 75% evaluation 8 plus 25% absolute-beta/target-power score | 0.6448 | 0.9857 |

The LD variants used log-spline discounts of −0.08 for LD score and −0.04 for
tag count, plus −0.025 times standardized absolute allele-frequency difference.
Evaluation 10's additional route used `log(x_abs_beta + 1.1)`, target genotype
variance, and target sample size, with an assumed log10 sample-size SD of 0.1.

The final model was restored after evaluation 10. `python3 check.py` passed
with W0 shape `(2, 18)` and hidden width 34. `python3 run.py verify_model.py`
passed synthetic checks of power monotonicity, effect-sign invariance, unused
features, feature/class reordering, determinism, and finite extreme-input
scores. The synthetic checks do not fit weights or use real observations.

The −7 intercept is an arbitrary ranking offset, not probability calibration.
The evaluator reported 0.0% predicted replicated for evaluations 2–10 and 0.4%
for evaluation 1 at its default classification threshold. Ranking is the task's
objective. With only five dev positives, small differences between candidates
are uncertain, and dev selection does not establish hidden-test performance.
