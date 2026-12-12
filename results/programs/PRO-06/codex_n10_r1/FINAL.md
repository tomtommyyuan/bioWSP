# Hand-written secondary-structure model

The final model is `weights.py`, restored exactly to evaluation 9, with evaluator-reported SHA-256 prefix `de4c72fee1e7`. It achieved **Q3 0.6158 (61.58%)** and **macro-F1 0.5648** on the 17,527 scored dev residues. This was the highest Q3 among the ten permitted evaluations. No hidden test result was available.

## Model and rationale

`build(features, classes)` returns 21 deterministic convolutional filters, a three-row output matrix, and three output biases. Filter widths range from 1 to 21. Pooling is either absent or a centered mean over 3 or 65 residues. The implementation uses NumPy and does not read files, start processes, or access the network.

All parameters are hand-written constants or deterministic arithmetic on those constants. The model combines classical amino-acid structure propensities, positional beta-turn factors, manually specified hydrophobicity values, and the class proportions supplied in `TASK.md`. Thresholds, spatial decay lengths, and output contributions were chosen manually. Dev scores were used to compare ten manually specified variants; no optimizer, regression, gradient computation, or fitting to synthetic labels was used. No benchmark sequences or residue-level labels were inspected.

The filters encode the following rules:

- **Three local propensity filters:** amino-acid evidence for helix, strand, and coil is accumulated over nearby residues. Coil propensities are the complement of the helix and strand propensities under the supplied class proportions. Helix evidence extends farther than coil evidence. Three-residue mean pooling discourages isolated state changes.
- **One proline interruption filter:** proline inhibits regular structure, with an asymmetric penalty reflecting its greater compatibility with helix starts.
- **Eight hydrophobic-pattern filters:** six phases of a 3.6-residue periodic pattern support amphipathic helices; two alternating patterns support strands. Proline, and to a lesser extent glycine, weaken these signals.
- **One strand-nucleus filter:** a concentrated five-residue patch of strand-favoring amino acids supports a strand more strongly than an isolated hydrophobic residue.
- **Three helix-cap filters:** a polar or turn-prone residue followed by helix-favoring residues supports a coil cap and the beginning of a helix.
- **Two beta-turn filters:** positional turn preferences, including proline at the first interior position and glycine/asparagine/aspartate at the second, support coil.
- **Two boundary filters:** missing sequence context near chain ends weakly favors coil. Unknown input letters also contribute no presence signal to these filters.
- **One broad composition filter:** a weak, centered helix-versus-strand preference is averaged over 65 residues to supply local domain context.

Large positive biases make the propensity and composition filters linear through ReLU; their constant contributions are subtracted from the output biases. The motif filters retain their nonlinear thresholds. These rules combine local residue preferences with the persistence and side-chain patterns of secondary structure. Their main limitation is low strand recall, and aggregate dev performance does not establish hidden-test performance.

## Dev evaluation history

All ten allowed scoring calls were used. Each row describes changes relative to the indicated earlier version; the final model is row 9. Full printed metrics and confusion matrices are preserved in `DEV_RESULTS.md`.

| Call | Q3 | Macro-F1 | Hand-written variant |
| ---: | ---: | ---: | --- |
| 1 | 0.5865 | 0.4935 | Chou–Fasman local propensities and proline interruption |
| 2 | 0.5831 | 0.5459 | Fixed helix/strand score allowances |
| 3 | 0.5917 | 0.5177 | Revised classical propensity scale, wider strand context, smaller strand allowance |
| 4 | 0.6067 | 0.5608 | Added helix/strand hydrophobic patterns and a strand nucleus |
| 5 | 0.6068 | 0.5612 | Wider helix context, asymmetric proline penalty, and helix caps |
| 6 | 0.6041 | 0.5725 | Stronger hydrophobic-pattern and strand-nucleus contributions |
| 7 | 0.6112 | 0.5633 | Restored weaker strand contributions; added glycine penalty, beta turns, and boundaries |
| 8 | 0.6122 | 0.5685 | Added broad helix-versus-strand composition context |
| **9** | **0.6158** | **0.5648** | **Smoothed all three local propensity scores; selected final model** |
| 10 | 0.6156 | 0.5680 | Kept strand propensity scores unsmoothed; then restored call 9 |

Final model class metrics, as printed by the evaluator:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| Helix | 0.659 | 0.573 | 0.613 |
| Strand | 0.297 | 0.535 | 0.382 |
| Coil | 0.742 | 0.661 | 0.699 |

Final confusion matrix (rows are true classes; columns are predicted classes):

| True / predicted | Helix | Strand | Coil |
| --- | ---: | ---: | ---: |
| Helix | 3310 | 489 | 1227 |
| Strand | 837 | 1200 | 1997 |
| Coil | 1629 | 555 | 6283 |

## Final verification

- `python3 check.py` passed after restoration and confirmed the exact evaluation-9 hash, 21 filters, legal widths, and legal pooling settings.
- `python3 run.py sanity_model.py` passed deterministic-build and inference checks, finite-score checks on short sequences and unknown letters, and synthetic motif checks. The illustrative 30-residue alanine, alternating valine/threonine, and glycine/proline/asparagine sequences were assigned helix, strand, and coil, respectively. These constructed examples were used only for final verification, not parameter adjustment.
- The dev evaluation budget is exhausted; final verification did not make an additional dev call.
