# Hand-written detected-crossover-density model

`weights.py` implements the required `build(features, classes)` function with
NumPy arrays and 12 ReLU units. Every coefficient is fixed by hand or calculated
analytically from fixed constants. There is no training, optimization, data
access, randomness, network access, or process creation in `build()`.

The output represents a prior estimate of **detected events per sperm per
reference Mb**. Its main purpose is to order windows for Spearman correlation.
Its numerical scale is approximate and has not been calibrated against targets.

## Model

The prediction adds a positive background component and a terminal-enrichment
component. Two linear combinations of the standardized inputs control them:

| Feature | Background axis `q` | Terminal axis `z` |
|---|---:|---:|
| GC fraction | 0.28 | 0.10 |
| CpG observed/expected | 0.02 | 0.01 |
| PRDM9 motif hits per Mb | 0.04 | 0.015 |
| Maximum PRDM9 score | 0 | 0 |
| Chromosome length | -0.08 | -0.02 |
| Distance to nearest chromosome end | -0.15 | -1.00 |
| Non-gap fraction | 0.012 | 0.01 |
| Unique100 fraction | 0.045 | 0.035 |

The background approximates `0.0045 * exp(q)` using linear interpolation at
fixed half-unit knots from -2 to 2. Below -2 it stays constant; above 2 it
continues with the last segment's slope. Eight ReLU units implement this
function exactly. The slopes are analytical secants of the specified
exponential, not fitted parameters.

With `relu(t) = max(t, 0)`, four more units add:

```
0.002 * relu(z + 0.40)
+ 0.004 * relu(z - 0.30)
+ 0.008 * relu(z - 0.75)
+ 0.012 * relu(z - 1.05)
```

All thresholds are in standardized feature space. They do not assume access to
the undisclosed training means or standard deviations. Positive output weights
and a positive bias keep predictions positive for finite inputs in ordinary
numerical range.

## Biological rationale

Male meiotic crossovers concentrate near chromosome ends. The terminal component
makes this the strongest effect, with an increasingly steep rise toward the
ends and a weaker distance effect in chromosome interiors. GC content provides
a second broad-scale signal associated with recombination landscapes; this is
an association, not an assertion that GC itself determines crossover placement.

Short chromosomes tend to have higher average recombination density because of
meiotic crossover assurance. The explicit length effect is small because short
chromosomes already have a higher proportion of windows close to an end.

PRDM9 motif abundance receives a weak positive effect: reference motif matches
do not establish binding, double-strand breaks, or crossover resolution. A single
maximum motif score across 10 Mb is ignored. CpG enrichment receives only a small
positive effect because local promoter biology does not directly translate into
a reliable regional crossover predictor.

Reference mappability and non-gap fraction receive modest positive effects.
They can influence the opportunity to detect and localize events, but neither
measures the assay's surveyed denominator. The model does not divide by these
features or claim to recover a corrected recombination rate.

## Validation and limits

- `python3 check.py` passed the sandbox, shape, value, and synthetic-input checks.
- `python3 run.py verify_model.py` passed fixed synthetic checks for terminal
  enrichment, feature directions, invariance to feature ordering, deterministic
  construction, and positive output weights and bias.
- Holding all other standardized inputs at zero, predictions decline from
  0.019095 at end-distance input -1.25 to 0.003889 at +1.15. These are synthetic
  illustrations, not measured windows or performance estimates.

No real observations were inspected and no correlation or error metric was
measured. Exact centromere position, donor PRDM9 alleles, chromatin state, actual
assay coverage, and interval-boundary losses are unavailable. The model cannot
explicitly reproduce those effects. Its positive floor is a prediction prior;
it does not reinterpret observed zeros as evidence about true recombination.
