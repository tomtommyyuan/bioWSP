The final model is in `weights.py`. It uses 20 hand-specified convolutional
filters and was selected by the highest observed dev AUPRC: **0.8993**
(evaluation 9). Its AUROC was **0.9059**, sensitivity **0.7684**, and specificity
**0.9577**, over 14,846 residues with known labels. All 10 permitted dev
evaluations were used.

The main filter averages a hand-written amino-acid propensity scale over 31
residues and then applies mean pooling over 65 positions, giving a maximum
sequence context of 95 residues. Bulky hydrophobic side chains favor order;
solvated charges, proline, and polar residues favor disorder. Broad context
helps distinguish a polar surface loop from an extended disordered region.

Additional filters encode these physical considerations:

- Excess positive or negative net charge disfavors compact folding.
- High local fractions of individual small, polar, or charged residues indicate
  low complexity. These filters exclude hydrophobic repeats.
- Cysteine enrichment suggests disulfide or metal-stabilized structures.
- Persistent short hydrophobic patches support a packed core; depletion of
  core-forming residues supports disorder. Both signals are averaged broadly.
- Hydrophobic heptad patterns provide evidence for ordered coiled-coils despite
  their charged composition. Proline and glycine weaken this evidence.
- A regular glycine-every-third-residue pattern with proline enrichment
  provides evidence for collagen-like order. Glycine outside that phase
  suppresses the detector, distinguishing it from general glycine richness.

All scales, thresholds, and coefficients were specified manually from these
considerations. The code uses only deterministic NumPy calculations and does
not read files, access the network, start processes, or fit parameters.
The output is an ordering score, not a calibrated probability. Row 0 is zero;
row 1 combines the filter activations. Its constant offset and positive scale
do not affect AUPRC or AUROC.

The dev comparisons were:

| Evaluation | Design | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | TOP-IDP composition at three context scales | 0.8519 | 0.8739 | 0.8533 | 0.6748 |
| 2 | 1 + charge, low complexity, cysteine, hydrophobic patches | 0.8801 | 0.8984 | 0.8634 | 0.7398 |
| 3 | 2 + nearby hydrophobic anchors and core depletion | 0.8809 | 0.8959 | 0.8075 | 0.8792 |
| 4 | 3 with the hand-written physical propensity scale | 0.8874 | 0.9013 | 0.6862 | 0.9629 |
| 5 | 4 + an initial heptad detector | 0.8874 | 0.9004 | 0.6860 | 0.9631 |
| 6 | 4 with broad context throughout the composition filters | 0.8957 | 0.9023 | 0.7115 | 0.9774 |
| 7 | 6 + revised heptad and collagen detectors | 0.8960 | 0.9018 | 0.7115 | 0.9774 |
| 8 | 7 with equally averaged physical and TOP-IDP scales | 0.8942 | 0.9003 | 0.7621 | 0.9545 |
| **9** | **7 without the nearby hydrophobic-anchor penalty; selected** | **0.8993** | **0.9059** | **0.7684** | **0.9577** |
| 10 | 9 + a modest terminal-disorder prior | 0.8988 | 0.9090 | 0.7757 | 0.9466 |

Evaluation 10 improved AUROC but reduced the requested objective, AUPRC, so
the final model restores the numerical design from evaluation 9. Removing
the short-range anchor penalty lets isolated hydrophobic motifs coexist with
otherwise disordered sequence.

Both final validation commands passed: `python3 check.py` and
`python3 run.py synthetic_checks.py`. The synthetic script checks deterministic
construction, finite per-residue outputs for very short sequences, expected
relative scores for invented core-like and disordered sequences, and a
domain/linker junction. It performs no fitting and uses no experimental data.

These results describe the dev set used for model selection. The model cannot
observe binding partners, modifications, or contacts beyond its local context;
conditionally folded regions remain a limitation.
