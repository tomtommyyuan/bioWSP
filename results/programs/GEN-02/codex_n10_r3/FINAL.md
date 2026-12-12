# Final hand-written crossover-density model

The final model is in `weights.py`. It uses five ReLU units, with all weights
written by hand. `build(features, classes)` uses numpy, resolves inputs by name,
is deterministic, and performs no file access, network access, or process
creation. No training examples, fitting procedures, or optimizers were used.
The permitted aggregate dev scores were used to compare hand-written models.

## What it predicts

The output represents **detected crossover events per sperm per reference Mb**.
It is not a corrected recombination rate or an estimate per assay-accessible Mb.
The model does not try to reconstruct unobserved events, boundary-straddling
events, or events removed by the depositors' quality rule.

Let `D` be standardized distance to the nearest chromosome end, `L` be
standardized chromosome length, and `[z]+ = max(z, 0)`. The final prediction is:

```text
0.0001
+ [0.0054 - 0.0018 D - 0.0008 L]+
+ 0.0006 [-L - 0.5]+
+ 0.0014 [-L - 1.0]+
+ 0.0080 [-D - 0.5]+
+ 0.0060 [-D - 1.0]+
```

All six other features have zero coefficients. The five hidden units implement
the five positive-part terms, and `W0` is zero.

## Biological rationale and limits

Male crossovers are enriched near chromosome ends. The distance terms produce
a gentle interior decline and a steeper rise near the ends. Obligatory exchange
also motivates more events per physical Mb on shorter chromosomes; the length
terms approximate the increasing effect of inverse chromosome length. The
thresholds are deliberately approximate standardized cutoffs. The unavailable
scaler moments were not reconstructed, and the thresholds do not identify exact
physical distances or particular chromosomes.

The unrectified interior background is 0.0055, an approximate scale prior guided
by the supplied training median of 0.00604. Rectification and a 0.0001 floor keep
predictions positive, including for extreme synthetic inputs. This final change
preserved the best observed dev rank correlation.

GC content, PRDM9 motif statistics, and reference mappability have plausible
biological or measurement associations, but the tested sequence and mappability
effects did not improve the position-based dev ranking. Reference masks are not
measurements of sperm-assay callability. The selected model makes no explicit
callability correction.

The model cannot distinguish opposite ends of the same chromosome when their
end distances match. It also cannot locate centromeres, resolve hotspots, or
estimate donor-specific effects. Dev results cover only 41 windows on four
chromosomes, three of them acrocentric; hidden-test performance is unknown.

## All dev evaluations

Exactly ten successful calls to `python3 eval_dev.py` were made. MAE is in
events per sperm per reference Mb. Values below reproduce the evaluator output.

| Call | Hand-written candidate | Spearman | Pearson | R² | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Linear geometry, sequence, and mappability priors | 0.7075 | 0.6828 | 0.3365 | 0.00564 |
| 2 | Candidate 1 with stronger terminal enrichment | 0.6723 | 0.7472 | 0.4581 | 0.00479 |
| 3 | Linear end distance and chromosome length only | 0.7841 | 0.7084 | 0.2517 | 0.00602 |
| 4 | Linear end distance only | 0.7756 | 0.7066 | 0.2396 | 0.00584 |
| 5 | Candidate 3 plus non-gap and unique-mapping effects | 0.7523 | 0.6762 | 0.2328 | 0.00618 |
| 6 | Candidate 3 plus a weak GC effect | 0.7760 | 0.7290 | 0.2781 | 0.00590 |
| 7 | Candidate 3 plus convex short-chromosome effects | 0.7881 | 0.7031 | 0.2550 | 0.00609 |
| 8 | Nonlinear terminal enrichment and short-chromosome effects | 0.8111 | 0.8077 | 0.4245 | 0.00507 |
| 9 | Candidate 8 plus weak GC effects restricted to terminal hinges | 0.8003 | 0.8050 | 0.4409 | 0.00503 |
| 10 | **Final:** candidate 8 with a lower background and positive floor | **0.8111** | **0.8077** | **0.3756** | **0.00477** |

For reproducibility, candidate 1 used a 0.009 intercept and the following
coefficients in `features.txt` order:
`[0.002, 0.0003, 0.00015, 0.00005, -0.0008, -0.0038, 0.00015, 0.00035]`.
Candidate 2 changed the distance coefficient to -0.0018, the intercept to
0.007, and added the final model's two distance hinges. Candidate 3 retained
only candidate 1's length and distance coefficients; candidate 4 removed length.
Candidate 5 restored candidate 1's two mapping coefficients to candidate 3.
Candidate 6 added a 0.0005 GC coefficient to candidate 3. Candidate 7 added the
final model's two length hinges to candidate 3. Candidate 8 used the final
distance and length terms with an unrectified 0.007 background. Candidate 9
added `0.05 * GC` and `0.025 * GC` inside its respective distance hinges.
Candidate 10 is specified by the formula above.

## Validation

`python3 check.py` passed on the final model: `W0` shape `(1, 8)`, five hidden
units, and six nonzero entries in `W1`. Its random synthetic predictions ranged
from 0.0005373 to 0.01562. These are synthetic checks, not additional data scores.
The final checker and dev evaluator reported weights hash prefix
`662989ad9bf7`.
