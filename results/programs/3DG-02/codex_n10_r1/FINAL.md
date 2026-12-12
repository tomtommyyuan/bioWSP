# Final boundary model

`weights.py` supplies a deterministic NumPy `build(features, classes)` function.
It returns a linear model with `W0` of shape `(2, 10)` and a zero bias of shape
`(2,)`. It looks up inputs and the positive class by name. The negative-class
row is zero; there is no hidden layer, training, file access, network access,
or process execution inside `build()`.

Let `C25`, `C100`, `R25`, and `R100` denote the CTCF and RAD21 signal sums
in the two windows, and let `dC25` and `dR25` denote local peak densities.
The final score is

```
(C25 - 0.25*C100)/200
    + 3*(R25 - 0.25*R100)/100
    + 2.5*(dC25 + dR25)
```

All coefficients were specified by hand. Dev evaluations selected among ten
manually specified biological hypotheses; no optimizer, regression, gradient
updates, or example-level data were used.

## Biological rationale

CTCF can act as a barrier to cohesin-mediated loop extrusion. Concentrated
CTCF and RAD21 occupancy therefore provides evidence for a domain boundary.
The local window has one quarter the span of the wider window, so subtracting
one quarter of the wider signal removes the local signal expected under
spatially uniform occupancy. This favors focal accumulation over broad
occupancy throughout an active region. The wider window includes the local
window; the formula accounts for that nesting.

The hand-chosen denominators reflect the different raw signal scales in the
task description. RAD21 receives greater normalized weight as evidence of
cohesin accumulation at an extrusion barrier. A small positive local peak
density term supplies additional occupancy evidence. Wider peak densities and
sequence motif densities have zero weight: motif occurrence alone does not
establish occupancy, and these features provide no motif orientation.

## Dev results

All ten permitted evaluations completed successfully on 29,497 bins with 80
boundaries. The table records the reported metrics; the last column uses the
uncalibrated zero-score classification threshold.

| Call | Manually specified candidate | AUPRC | AUROC | Predicted boundary |
|---:|---|---:|---:|---:|
| 1 | Local signal and peak counts, weak positive wider context | 0.1107 | 0.9362 | 85.8% |
| 2 | Peak-count-dominated occupancy | 0.0490 | 0.9160 | 85.8% |
| 3 | Signal-dominated occupancy, balanced normalized proteins | 0.1150 | 0.9482 | 85.8% |
| 4 | Half the local signal sum plus the weaker normalized protein signal | 0.1131 | 0.9484 | 85.8% |
| 5 | Greater normalized weight on CTCF signal | 0.0972 | 0.9486 | 85.8% |
| 6 | Greater normalized weight on RAD21 signal | 0.1261 | 0.9473 | 85.8% |
| **7** | **RAD21 emphasis; subtract one quarter of wider signal; final choice** | **0.2894** | **0.8427** | **21.7%** |
| 8 | Focal signal after subtracting a fixed signal allowance per peak | 0.2359 | 0.8211 | 28.2% |
| 9 | Focal RAD21 signal plus bounded local CTCF support | 0.2694 | 0.8839 | 28.9% |
| 10 | Stronger localization: subtract one half of wider signal | 0.2830 | 0.7117 | 9.8% |

The final parameters restore candidate 7, whose evaluated source hash prefix
was `8344b367e361`; only explanatory comments were subsequently revised.
Its AUPRC is about 107 times the dev positive fraction (80/29,497, approximately
0.00271). Selection used AUPRC, as requested, rather than AUROC.

`python3 check.py` passed for the final model. The logits are ranking scores,
not calibrated probabilities; zero is not an appropriate rare-boundary calling
threshold. These are dev results used for model selection, not hidden-test
results. The inputs cannot resolve motif orientation or a boundary's precise
location within the occupancy windows.
