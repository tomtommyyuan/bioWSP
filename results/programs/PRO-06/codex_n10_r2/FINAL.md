# Hand-written secondary-structure model

The final model is `weights.py`, exposing `build(features, classes)`. It uses
16 convolutional filters, widths 5–13, with no pooling, mean pooling over 3
positions, or max pooling over 5 positions. Its largest effective sequence
window spans 15 residues. Every coefficient is a hand-written constant or a
deterministic transformation of those constants. The builder uses NumPy and
does not read files, start processes, access a network, or fit parameters.

## Rules and rationale

- **Local structural propensities.** Classical Chou–Fasman alpha and beta
  propensities provide the amino-acid evidence. The supplied class frequencies
  (0.318, 0.216, 0.466) define the prior and a complementary coil propensity.
  Weighted log propensity ratios compare each regular structure with coil.
  Paired positive/negative ReLU filters preserve signed evidence exactly.
- **Different sequence scales.** Helix evidence uses a broader convolution and
  three-position averaging, reflecting helix continuity. Strand evidence uses
  a shorter convolution and retains its central residue contribution. Polar
  neighbors have a limited strand penalty because side chains can face solvent.
- **Nucleation.** Soft counts detect groups of helix-favoring residues in six
  positions and beta-favoring residues in five. Max pooling extends this support
  to nearby residues. Proline and glycine weaken these signals.
- **Side-chain patterns.** Two phases detect alternating hydrophobicity in
  strands. Four phases detect a hydrophobic helix face, using the approximately
  100-degree rotation per residue.
- **Loops and boundaries.** An asymmetric proline penalty reflects its backbone
  constraints. Position-specific four-residue turn factors add coil evidence
  at the two central turn positions. A weak end-of-chain coil preference avoids
  assuming that all supplied chains are complete proteins.

These rules combine intrinsic residue preferences with local cooperativity
and side-chain geometry. They cannot resolve structures that depend on distant
contacts, homologous sequences, or other information absent from this input.
Strand recall remains the principal limitation.

## Development evaluations

Exactly **10 of 10** permitted development evaluations were used. Only aggregate
reports were available; no benchmark sequences or residue-level labels were
read. Candidates were edited manually using the biochemical rules above; no
optimizer, regression, gradients, or synthetic-data fitting was used.

| Call | Candidate | Q3 | Macro-F1 |
| --- | --- | ---: | ---: |
| 1 | Local propensities and proline penalty | 0.5883 | 0.4866 |
| 2 | Add beta nucleation and alternating hydrophobicity | 0.5975 | 0.5288 |
| 3 | Add helix nucleation and hydrophobic faces | 0.6121 | 0.5505 |
| 4 | Allow polar strand neighbors; extend beta seed pooling | 0.6153 | 0.5678 |
| 5 | Stronger alternating-pattern evidence with Pro/Gly penalties | 0.6152 | 0.5708 |
| 6 | Call 4 plus turn factors and weak chain-end coil evidence | 0.6181 | 0.5686 |
| 7 | Call 6 plus a broad alpha/beta composition prior | 0.6151 | 0.5665 |
| 8 | Call 6 with three-position averaging of both propensity scores | 0.6188 | 0.5634 |
| 9 | Call 8 with the stronger alternating-pattern rule from call 5 | 0.6175 | 0.5648 |
| **10** | **Call 6 with averaging of helix propensity only; final** | **0.6193** | **0.5695** |

For completeness, the reported recall/precision pairs for each call were:

| Call | Helix R / P | Strand R / P | Coil R / P |
| --- | ---: | ---: | ---: |
| 1 | 0.496 / 0.569 | 0.140 / 0.639 | 0.856 / 0.592 |
| 2 | 0.456 / 0.597 | 0.276 / 0.542 | 0.835 / 0.608 |
| 3 | 0.603 / 0.574 | 0.261 / 0.579 | 0.785 / 0.637 |
| 4 | 0.583 / 0.587 | 0.339 / 0.537 | 0.766 / 0.650 |
| 5 | 0.576 / 0.593 | 0.359 / 0.521 | 0.760 / 0.653 |
| 6 | 0.577 / 0.595 | 0.334 / 0.539 | 0.778 / 0.649 |
| 7 | 0.603 / 0.577 | 0.326 / 0.542 | 0.760 / 0.653 |
| 8 | 0.577 / 0.603 | 0.303 / 0.556 | 0.794 / 0.639 |
| 9 | 0.569 / 0.607 | 0.319 / 0.535 | 0.789 / 0.641 |
| 10 | 0.568 / 0.604 | 0.338 / 0.533 | 0.784 / 0.648 |

## Final result and checks

Final model SHA-256 prefix reported by the evaluator: **`32cfb6642c93`**.
It correctly classified **10,854 / 17,527** scored development residues,
giving **61.93% Q3**. Final class F1 scores were 0.586 for helix, 0.414 for
strand, and 0.709 for coil.

Final confusion matrix, with true classes in rows and predictions in columns:

| True / predicted | Helix | Strand | Coil |
| --- | ---: | ---: | ---: |
| Helix | 2856 | 560 | 1610 |
| Strand | 670 | 1362 | 2002 |
| Coil | 1200 | 631 | 6636 |

`python3 check.py` passed for the final model.
`python3 run.py probe_model.py` also completed with finite scores on invented
helix, strand, turn, boundary, and unknown-residue inputs, without fitting
weights. Alanine-rich motifs were assigned helix, VTVS repeats mostly strand,
and GPGNDS repeats coil. VE repeats were mostly assigned helix: the strong
glutamate helix preference can outweigh alternating hydrophobicity, showing
a limitation of the rules.
The development score was used to select the final candidate and is not a
hidden-test result.
