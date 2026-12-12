# Hand-written peptide retention model

The final model is in `weights.py`. It implements `build(features, classes)`
using deterministic NumPy arrays, a linear term, and eight ReLU units. All
coefficients are manually specified. The builder reads no files, starts no
processes, accesses no network, and performs no training or numerical fitting.
Ten aggregate dev evaluations were used to compare manually chosen variants.

## Model and rationale

The model first forms a residue-additive retention score `s`. Its approximate
acidic reversed-phase retention coefficients give large positive contributions
to W, F, L, I, M, V, and Y; modest contributions to A and P; and small or negative
contributions to polar and basic residues. Carbamidomethylated cysteine receives
a small contribution. Aspartate and glutamate are treated as largely protonated
under the acidic mobile-phase conditions. These coefficients are inspired by
classic residue retention scales; this is not a full implementation of SSRCalc.

N- and C-terminal indicators adjust the corresponding residue contributions.
For example, an N-terminal leucine contributes less than an interior leucine
because of the nearby protonated amino group. Additional score penalties of
1.5 for each R and H account approximately for weaker ion pairing with formate.
An extra penalty for basic residues beyond the first accounts for additional
positive charge relative to an ordinary tryptic peptide.

With `R(z) = max(0, z)`, length `L`, and basic-residue count `B`, the final
prediction in minutes is

```text
7 + 1.10*s
  - 0.330*R(s - 18) - 0.132*R(s - 30) - 0.088*R(s - 45)
  + 1.100*R(3 - s)  - 0.330*R(s - 75)
  - 0.600*R(L - 15) - 1.100*R(9 - L)
  - 1.200*R(B - 1).
```

The concave score response approximates diminishing retention increments as
the organic solvent concentration increases. The low-score and high-score
hinges flatten the response near the weak-retention and gradient-end regimes;
they do not impose hard bounds on the complete prediction. Length corrections
approximate reduced additivity for longer peptides and weaker retention of
very short peptides. The offset and scale express predictions in gradient
minutes, rather than iRT units.

Mass, Kyte–Doolittle hydropathy, and the acidic/aromatic aggregate counts have
zero weights: the residue counts already supply the composition information,
and membrane hydropathy is a less direct guide to acidic C18 retention.

## Development evaluations

All evaluations used the 17,774-peptide dev set. No peptide-level data or
residuals were available. Changes below are relative to the preceding trial
unless another reference is given.

| Trial | Manually chosen variant | MAE (min) | RMSE (min) | R² | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial model; offset 5; length penalties 0.40 above 20 and 0.80 below 9 | 3.452 | 4.803 | 0.8384 | 0.9352 | 0.9187 |
| 2 | Length penalties increased to 0.85 and 1.10 | 3.437 | 4.812 | 0.8378 | 0.9352 | 0.9203 |
| 3 | Offset reduced to 3 | 3.988 | 5.519 | 0.7866 | 0.9352 | 0.9203 |
| 4 | Additional R/H score penalties of 1.50 each; offset 7 | 3.241 | 4.511 | 0.8574 | 0.9417 | 0.9267 |
| 5 | R/H penalties increased to 3.00 each; offset 8.5 | 3.309 | 4.559 | 0.8544 | 0.9402 | 0.9245 |
| 6 | Trial 4 plus low-score and high-score hinges at 3 and 75 | 3.218 | 4.460 | 0.8606 | 0.9417 | 0.9288 |
| **7** | **Long-peptide penalty changed to 0.60 above length 15; selected final model** | **3.193** | **4.479** | **0.8595** | **0.9439** | **0.9308** |
| 8 | Offset increased to 8 | 3.299 | 4.471 | 0.8600 | 0.9439 | 0.9308 |
| 9 | Trial 7 with N-terminal adjustments multiplied by 1.50 | 3.277 | 4.569 | 0.8537 | 0.9415 | 0.9291 |
| 10 | Trial 7 with N-terminal adjustments multiplied by 0.50 | 3.247 | 4.515 | 0.8572 | 0.9423 | 0.9284 |

Trial 7 was restored because MAE is the stated objective. Its evaluated source
hash prefix is `ac5067426078`, matching the restored final file. Both the initial
and final models passed `python3 check.py`. The final check confirmed `W0` shape
`(1, 66)`, eight hidden units, and finite synthetic predictions.

These are development results, not hidden-test results. The model cannot
represent internal residue order, hydrophobic clustering, or sequence-dependent
conformation beyond the two terminal residues, and its minute scale is specific
to the described chromatography.
