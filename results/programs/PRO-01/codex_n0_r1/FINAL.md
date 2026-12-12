# Hand-written secretory signal-peptide model

The final model is in `weights.py`. Its `build(features, classes)` function
returns 64 convolutional filters, a `(2, 64)` output matrix, and two biases.
Filter widths range from 5 to 28 residues. All filters use max pooling, with
explicit position ranges. Construction uses only deterministic Python and
NumPy operations; it does not read files, access the network, or start processes.

Every scale, threshold, positional range, and output coefficient was specified
by hand before validation. No data, training, parameter search, optimization,
regression, or fitting to synthetic examples was used.

## What the model recognizes

- **An early hydrophobic core.** Several window lengths recognize a continuous,
  helix-compatible hydrophobic segment. Leucine and other hydrophobic residues
  contribute positively; buried charges and proline are unfavorable. Alanine
  contributes moderately so that alanine-rich sequences alone provide weaker
  evidence. Early cores get more weight than later ones.
- **A core followed by a plausible cleavage region.** Joint filters combine
  8-, 11-, 14-, or 17-residue core windows with 3-, 5-, or 7-residue c-regions.
  They favor small neutral residues at cleavage positions -3 and -1, with a
  stricter preference at -1, and disfavor proline at +1. The four residues
  following a candidate cleavage provide a small contextual contribution.
  This couples cleavage evidence to a nearby hydrophobic core.
- **Position and length.** The main cleavage scans cover boundaries after
  14–33 residues. Weaker additional scans cover longer leaders, through
  46 residues. Separate core-to-polar-transition filters give some support to
  less canonical cleavage motifs.
- **Evidence against an uncleaved anchor.** Long hydrophobic stretches and
  hydrophobic cores followed by clusters of basic residues receive soft
  penalties. Weak terminal composition features reward a little initial basic
  charge, penalize initial acidic residues, and penalize numerous arginines,
  which can occur in mitochondrial targeting sequences.

Positive core and joint-cleavage features are capped using paired ReLU
filters: `relu(s - threshold) - relu(s - threshold - cap)`. With identical
max-pooling ranges, this bounds each contribution. Extremely high
hydrophobicity therefore cannot increase these contributions indefinitely.

The `no_signal_peptide` score is zero. The `signal_peptide` score is the
weighted feature sum minus 3.20. This intercept is a heuristic operating
point, not a calibrated probability; it does not affect AUROC or ranking.

## Validation

`python3 check.py` passed the sandbox, shape, value, and random-input checks:
64 filters, widths 5–28; model hash prefix `e3492b0559f3`.

`python3 run.py synthetic_check.py` passed mechanism checks on deliberately
invented sequences. The resulting signal-versus-no-signal score differences
were:

| Invented input | Score difference |
| --- | ---: |
| Cleavable leader | 6.260209 |
| Same general leader with a charged core | -2.233747 |
| Bulky/basic cleavage-region variant | 4.206537 |
| Long membrane anchor with basic tail | -1.604501 |
| Amphipathic basic leader | -3.450000 |
| Polar soluble N terminus | -3.480000 |
| Long cleavable leader | 2.586743 |
| Short padded input | -3.150000 |

These checks establish legal model construction and a few intended behaviors.
They do not measure predictive accuracy. In particular, the disrupted
cleavage-region example retains substantial hydrophobic evidence and still
scores positively, illustrating that these are soft sequence preferences.

## Expected strengths and limitations

The model combines the principal sequence features of a classical signal
peptide: an early hydrophobic h-region, a less hydrophobic c-region, and
signal-peptidase cleavage preferences. Joint filters and membrane-anchor
penalties should improve discrimination beyond hydrophobicity alone.

Cleavable signals and uncleaved signal anchors can nevertheless have very
similar N termini. Atypical cleavage motifs, weak cores, and unusually long
leaders may also be difficult. The weights and decision threshold are
uncalibrated. No real-data AUROC, AUPRC, sensitivity, or specificity is
available in this setting.
