The model in `weights.py` is a manually specified blood methylation clock.
`build(features, classes)` returns NumPy arrays for a linear age estimate plus
two ReLU units that bound the final prediction to 15–94 years.

Nine CpGs contribute, with the following fixed weights in the average:

| Marker | CpG | Change with age | Weight |
|---|---|---|---:|
| ELOVL2 | cg16867657 | Increasing | 42% |
| FHL2 | cg06639320 | Increasing | 12% |
| FHL2 | cg22454769 | Increasing | 10% |
| TRIM59 | cg07553761 | Increasing | 12% |
| C1orf132 / MIR29B2CHG | cg10501210 | Decreasing | 8% |
| KLF14 | cg14361627 | Increasing | 6% |
| PDE4C | cg17861230 | Increasing | 4% |
| EDARADD | cg09809672 | Decreasing | 4% |
| ASPA | cg02228185 | Decreasing | 2% |

For each marker, the supplied beta-range endpoints are oriented from younger
to older and assigned ages 15 and 90. Its provisional age is
`15 + 75 * (beta - young_beta) / (old_beta - young_beta)`.
The weighted average is then bounded to the known age limits. Age 90 is a
hand-chosen upper anchor for the supplied 99th-percentile beta values, slightly
below the maximum age of 94; it is not an observed age quantile. The methylation
percentiles are likewise only approximate age anchors, not paired age measurements.

ELOVL2 receives the largest weight because cg16867657 is a particularly strong
blood chronological-age marker. FHL2, TRIM59, C1orf132, and KLF14 provide signals
from additional loci; PDE4C, EDARADD, and ASPA contribute smaller supporting
signals. The two FHL2 sites share a 22% allocation. Extra neighboring ELOVL2 and
KLF14 sites are omitted to limit redundant contributions. The remaining 54
features, including prominent smoking markers in AHRR, F2RL3, and GFI1, have zero
weight. C1orf132 is a literature-associated locus name for the probe annotated
as intergenic in the task table.

The established directions should provide age information, while the supplied
beta ranges give a plausible scale in years. Averaging several loci may reduce
site-specific noise. This is a biological heuristic, not a published calibrated
clock: percentile-to-age mapping, nonlinear methylation changes, blood-cell
composition, and the later assay batch can affect accuracy. No real-data MAE or
other predictive performance is known.

All numbers are explicit constants or arithmetic consequences of those
constants. There is no training, optimization, regression, data access, network
access, randomness, or process creation inside `build()`.

Validation passed with both permitted commands:

- `python3 check.py`: accepted all shapes and values; nine nonzero linear
  coefficients and two hidden units.
- `python3 run.py validate_model.py`: verified the synthetic anchor ages,
  monotonic directions, 15–94 bounds, zero influence of unused features,
  feature-order independence, determinism, and agreement with explicit clipping
  on 100 random synthetic inputs. These are implementation checks, not accuracy
  measurements, and were not used to fit or tune any weights.
