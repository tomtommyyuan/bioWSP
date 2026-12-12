The final model is in `weights.py`. Its best dev macro AUPRC is **0.4439**
(macro AUROC **0.7711**), from evaluation 10. The evaluated file has SHA-256
prefix `0d98bc388d82` and uses 64 filters, with widths from 1 to 32.

All weights are specified by hand using biochemical rules. There is no
training, regression, optimizer, sequence lookup, or access to biological
data. `build(features, classes)` uses only NumPy and deterministic arithmetic;
it returns the six independent score heads in the supplied class order.
The ten permitted dev evaluations were used to compare manual hypotheses.

The filters recognize hydrophobic membrane helices, their approximate length
and position, signal peptides, tail anchors, and positively charged flanks.
Nuclear evidence includes basic and bipartite localization signals, RGG/RS
regions, low-complexity domains, C2H2 zinc fingers, and PIP-box patterns.
Mitochondrial evidence combines arginine-rich, acid-poor presequences,
amphipathic helices, composition, and mitochondrial-carrier signatures.
ER evidence includes terminal retrieval motifs, PDI and P450 motifs, and
chaperone-like composition. Cysteine-rich extracellular cargo is penalized
for ER residence. Golgi evidence includes compact early membrane anchors,
coiled coils, Rab/Arf motifs, and cysteine-containing lipidation tails.
Cytoplasmic scoring favors soluble folded domains and cytosolic chaperone
tails, with penalties for membrane, mitochondrial, and strong nuclear signals.

Global composition is centered using a fixed, approximate amino-acid
background specified in the source. This removes a background contribution
that otherwise grows with observed record length. Composition and motif-count
features generally use one window; max-pooled detectors can use both ends.
Terminal signals provide finite evidence rather than mandatory conditions,
and internal motifs provide some support when a record omits a targeting end.

These are coarse sequence-based rankings, not calibrated probabilities.
Missing termini, omitted middle regions, nonclassical targeting, and localization
through binding partners remain limitations. The HPA labels and partial records
differ from the dev setting, so the dev result is not a measured test result.
Some global filters can also span the artificial join between the two windows.
The fixed output biases are not calibrated to an operating threshold; the
task's AUPRC criterion depends on rankings.

Every observed dev result is recorded below. Compartment AUPRC values are
reported to the three decimals printed by the evaluator.

| Evaluation | Macro AUPRC | Macro AUROC | Cytoplasm | Nucleus | Cell membrane | ER | Mitochondrion | Golgi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.4073 | 0.7571 | 0.530 | 0.629 | 0.598 | 0.232 | 0.347 | 0.108 |
| 2 | 0.4133 | 0.7584 | 0.533 | 0.627 | 0.594 | 0.256 | 0.362 | 0.109 |
| 3 | 0.4148 | 0.7590 | 0.537 | 0.636 | 0.597 | 0.249 | 0.365 | 0.105 |
| 4 | 0.4095 | 0.7510 | 0.537 | 0.636 | 0.597 | 0.249 | 0.333 | 0.105 |
| 5 | 0.4169 | 0.7600 | 0.536 | 0.652 | 0.601 | 0.254 | 0.352 | 0.105 |
| 6 | 0.4184 | 0.7626 | 0.537 | 0.653 | 0.600 | 0.254 | 0.352 | 0.114 |
| 7 | 0.4299 | 0.7622 | 0.538 | 0.653 | 0.600 | 0.301 | 0.369 | 0.117 |
| 8 | 0.4372 | 0.7666 | 0.589 | 0.653 | 0.600 | 0.301 | 0.362 | 0.118 |
| 9 | 0.4432 | 0.7695 | 0.617 | 0.653 | 0.600 | 0.301 | 0.371 | 0.117 |
| 10 | **0.4439** | **0.7711** | **0.620** | **0.653** | **0.600** | **0.301** | **0.371** | **0.118** |

The main improvements came from centering composition, distinguishing ER
residents from extracellular cargo, and penalizing strong nuclear signals
in the cytoplasmic score. Simplifying the mitochondrial score in evaluation
4 reduced performance; the later models retain the broader evidence.

Validation: `python3 check.py` passed for the final evaluated model.
`python3 run.py test_synthetic.py` also passed. It checks the expected direction of invented
sorting-signal substitutions, retrieval-motif specificity, empty and short
inputs, window-length boundaries, determinism, and class reordering. These
synthetic inputs are used only for verification, never for fitting weights.
