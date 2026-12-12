# Hand-written CTCF occupancy model

The final model is `weights.py`, evaluation 10, SHA-256 prefix
`aadfecaf14f1`. It achieved **dev AUPRC 0.8688 and AUROC 0.9675**.
At score > 0, sensitivity was 0.752, specificity 0.9749, and 11.81% of
sites were predicted occupied. The dev set contains 14,470 sites with
12.80% occupied. The hidden test set was not evaluated.

## What the model does

`build(features, classes)` returns deterministic NumPy arrays with a linear
branch and 17 ReLU units. The `not_occupied` logit is zero; the `occupied`
logit is the ranking score. Features and classes are located by name.

Let `L = 0.35 * dnase_motif + 0.65 * dnase_100bp`, `B = dnase_1kb`,
`P = dnase_peak`, `D = dnase_peak_distance`, and `R(t) = max(t, 0)`.
The accessibility contribution is:

```
-2.5 + 5*L - 3*R(L - 0.6) - R(L - 1.6)
     - 0.55*B + P - 0.30*D + 0.6*R(L - B)
```

Local accessibility increases the score with diminishing returns, DNase
peak overlap supports occupancy, and distance from a peak lowers the score.
Local signal above the regional background earns additional support.
This favors accessible individual elements over broadly open regions.

The other 14 ReLU units implement an approximate CTCF affinity model.
The hand-written core preference is `CCACCAGGGGGCGC`; each position has
explicit A/C/G/T preferences. Core weights are the natural logarithm of
each preference divided by the largest preference at that position.
Thus, mismatches at highly specific positions receive larger penalties.
Five weaker surrounding positions use log odds against a uniform base
background. These preferences approximate the familiar CTCF motif; they
are not the unavailable HOCOMOCO matrix.

For each of seven possible core starts, offsets -10 through -4, both the
canonical template and its reverse complement are considered. This avoids
assuming the exact orientation and trimming of the supplied 20-base motif
model. If `q` is the sequence score for an alignment, its contribution is:

```
0.75 * R(q + 8*P + 4)
```

Without a DNase peak, only close sequence matches contribute (`q > -4`).
Within a peak, weaker matches can contribute (`q > -12`). The 14
contributions are summed. Only sequence offsets -13 through 12 are used.

The rationale is that CTCF occupancy requires both sequence recognition
and access to DNA. A motif match alone is common in the genome; accessibility
alone can identify elements bound by other proteins. Combining these two
sources of evidence improved the observed ranking. An explicit motif
footprint rule and weaker signal saturation did not improve the comparisons
in which they were tested, so neither is in the final model.

All preferences, thresholds, and coefficients were specified by hand.
Ten manual variants were compared using aggregate dev metrics. No training
examples, labels, external files, network resources, optimizers, regression,
or synthetic fitting were used to construct weights. `build()` performs no
file access, network access, or process launches. The score is not a
calibrated probability; selection targeted AUPRC.

## All dev evaluations

Rows describe changes relative to the stated preceding candidate. Metrics
are recorded at the precision printed by the evaluator.

| Run | Model | SHA-256 prefix | AUPRC | AUROC | Sensitivity | Specificity | Predicted occupied |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | Accessibility only | a35c25053085 | 0.8024 | 0.9622 | 0.702 | 0.9796 | 10.77% |
| 2 | Run 1 + core affinity, `0.18 R(q+12)` | 52a2a0787ff9 | 0.8307 | 0.9581 | 0.764 | 0.9741 | 12.04% |
| 3 | Run 2 with peak support, `0.30 R(q+4P+8)` | 7b2f2a8a1a2a | 0.8399 | 0.9587 | 0.756 | 0.9747 | 11.88% |
| 4 | Run 3 with 100 bp local signal and explicit footprint terms | a29f369cd443 | 0.8383 | 0.9585 | 0.757 | 0.9746 | 11.90% |
| 5 | Run 4 + five outer motif positions | e29b298898f7 | 0.8494 | 0.9645 | 0.756 | 0.9745 | 11.90% |
| 6 | Run 5 restoring mixed local signal and removing footprint terms | 70f66bae5fca | 0.8509 | 0.9647 | 0.756 | 0.9748 | 11.87% |
| 7 | Run 6 with sequence coefficient 0.50 | c930934dc97a | 0.8513 | 0.9591 | 0.767 | 0.9741 | 12.07% |
| 8 | Run 7 with stronger peak support, `0.50 R(q+8P+4)` | 26c57361614c | 0.8635 | 0.9671 | 0.751 | 0.9750 | 11.78% |
| 9 | Run 8 with weaker signal saturation: hinge coefficients -2 and -0.5 | 37a44c382626 | 0.8461 | 0.9663 | 0.754 | 0.9750 | 11.83% |
| 10 | Run 8 with sequence coefficient 0.75; final | aadfecaf14f1 | **0.8688** | **0.9675** | 0.752 | 0.9749 | 11.81% |

All 10 permitted dev evaluations were used. The final model had the highest
observed dev AUPRC; its performance on unseen genomic blocks remains unknown.

## Validation

The final `python3 check.py` passed: `W0` has shape (2, 409), and the hidden
layer has 17 units. Its reported hash matches evaluation 10.

`python3 run.py validate_model.py` also passed on the final model. It checks
deterministic finite weights, the hidden-unit limit, loss of score after a
conserved core mutation, accessibility monotonicity, peak support, distance
and regional-background effects, reverse-complement consistency about the
motif center, and feature/class reordering. These checks use only manually
constructed inputs and do not fit weights.
