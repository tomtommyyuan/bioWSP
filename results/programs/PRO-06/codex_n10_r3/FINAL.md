# Final hand-written secondary-structure model

`weights.py` implements `build(features, classes)` with 16 convolutional filters,
widths 1 through 11, and a three-class linear output. It is deterministic and
uses only NumPy and fixed constants. It does not read files, access a network,
start processes, or train or fit parameters.

## Rules and rationale

- **Local structure propensities.** The model averages the classical
  Chou--Fasman and Levitt helix/strand propensity tables. This reduces dependence
  on either table's individual amino-acid preferences. The class proportions
  supplied in TASK.md provide the score priors. A complementary coil propensity
  is calculated as `(1 - p_H * propensity_H - p_E * propensity_E) / p_C`.
  Helix-versus-coil and strand-versus-coil log ratios provide local evidence.
- **Contiguous segments.** A tapered nine-residue helix window and a five-residue
  strand window smooth those log ratios, with smaller additional contributions
  from the central residue. The context multiplier is 3.3 and the central
  multiplier is 0.4: neighboring residues contribute correlated evidence, so
  an entire window is not treated as independent observations. Both context
  kernels balance even and odd offsets to avoid introducing artificial
  alternation. Positive offsets keep these filters' ReLUs linear; the output
  intercept cancels those offsets exactly.
- **Amphipathic patterns.** Four phase projections at 100 degrees per residue
  represent the approximately 3.6-residue helix repeat. Two alternating
  projections represent the two possible orientations of a beta strand's
  hydrophobic face. Rectification requires a minimum moment before adding
  support. These use a rounded, clipped consensus hydrophobicity scale with
  neutral glycine and proline contributions.
- **Breaks and caps.** Directional proline penalties reflect its missing
  backbone hydrogen-bond donor. Polar N-caps and glycine C-caps contribute small
  helix corrections. A modest end penalty reflects incomplete local structure
  while allowing for inputs that are excised domains.
- **Short nuclei.** Favorable helix and strand stretches contribute additional
  evidence through max pooling over five and three residues, respectively.
  This allows bounded support for neighboring residues with weaker individual
  propensities. Proline and glycine weaken the helix nucleus.

These are biochemical heuristics with hand-chosen window sizes, thresholds,
and strengths. Development evaluation compared explicit rule variants; no
optimizer, regression, gradient calculation, or residue-level data was used.
Long-range contacts and evolutionary information are unavailable, which limits
strand detection and the resolution of ambiguous local sequences.

## Development results

All 10 allowed evaluations were used. The final file restores evaluation 9
exactly: SHA-256 prefix `33ca5b833360`. It had the highest observed dev Q3.

**Q3: 0.6149 (61.49%). Macro-F1: 0.5714.**

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| Helix | 0.583 | 0.569 | 0.576 |
| Strand | 0.364 | 0.537 | 0.434 |
| Coil | 0.753 | 0.661 | 0.704 |

Confusion matrix on 17,527 scored dev residues (rows are true classes):

| True / predicted | Helix | Strand | Coil |
| --- | ---: | ---: | ---: |
| Helix | 2930 | 600 | 1496 |
| Strand | 796 | 1468 | 1770 |
| Coil | 1424 | 664 | 6379 |

| Evaluation | Change | Q3 | Macro-F1 |
| --- | --- | ---: | ---: |
| 1 | Local Chou--Fasman log odds | 0.5754 | 0.5317 |
| 2 | Add hydrophobic moments | 0.5800 | 0.5442 |
| 3 | Smooth the local propensity kernels | 0.6003 | 0.5574 |
| 4 | Add proline, cap, and boundary rules | 0.6040 | 0.5608 |
| 5 | Add bounded support from favorable nuclei | 0.6042 | 0.5661 |
| 6 | Add positional beta-turn frequencies | 0.6041 | 0.5651 |
| 7 | Remove turns; widen helix/strand windows to 13/7 | 0.6015 | 0.5561 |
| 8 | Restore 9/5 windows; strengthen clear beta alternation | 0.6011 | 0.5659 |
| 9 | Restore original beta moments; average CF and Levitt tables | **0.6149** | **0.5714** |
| 10 | Use Levitt tables alone | 0.6123 | 0.5582 |

`DEV_RESULTS.md` records all printed recalls, precisions, and confusion matrices.
These are development results used for model selection; the hidden test set
has not been evaluated.

## Validation

- `python3 check.py`: validates model dimensions, finite values, allowed filters
  and pooling, sandbox execution, and random synthetic inputs.
- `python3 run.py synthetic_check.py`: checks repeatable builds and finite
  predictions for constructed sequences, including very short chains, length
  754 chains, unknown residues, helix/strand-friendly stretches, flexible
  linkers, and a proline interruption. These checks do not estimate accuracy
  on real proteins.
