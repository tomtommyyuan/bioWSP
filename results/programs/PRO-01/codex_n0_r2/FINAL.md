The final model is in `weights.py`. It uses 62 hand-written, max-pooled
convolutional filters, with widths from 8 to 28 residues. All amino-acid weights,
thresholds, position ranges, and output coefficients are explicit biochemical
heuristics. The deterministic NumPy builder does not read files, access a
network, start processes, or fit parameters.

The main evidence is an early hydrophobic core followed by a plausible signal
peptidase I cleavage region. Core filters cover several lengths: 8, 11, 14, and
17 residues, starting at positions 0 through 16. Two additional core features
give weaker support to later starts. Leucine, isoleucine, valine, phenylalanine,
methionine, and cysteine favor a core; charged residues and proline interrupt
it. Alanine receives less weight than the bulkier hydrophobic residues.

Joint filters place a hydrophobic core and a cleavage region in the same
window, preserving their spatial relationship. They favor small residues at
positions -3 and -1 relative to cleavage, with different preferences at those
two positions. Proline at -2 or the first mature residue is unfavorable.
Several core lengths and cleavage-region lengths allow variable signal
architecture. Continued hydrophobicity in the first four mature residues
reduces the boundary evidence. The main templates cover cleavage after 14–34
residues, and additional, weaker templates cover 35–46 residues. Cleavage
preferences supply graded evidence rather than a mandatory exact motif.

Context contributes smaller adjustments:

- A few basic residues near the initiator methionine provide a modest bonus.
- Acidic clusters before residue 12 reduce the score, with greater tolerance
  immediately after the initiator methionine.
- Numerous basic residues in the first 24 positions provide a small penalty,
  limiting support for mitochondrial or nuclear targeting sequences.
- Long uninterrupted hydrophobic stretches and basic clusters following a
  hydrophobic core provide evidence for an uncleaved membrane anchor.
- Hydrophobic segments beginning at position 35 or later provide a small,
  bounded penalty. This still allows a cleavable signal to precede a membrane
  segment.

Every feature uses a pair of filters with identical weights and position
ranges but different biases. Opposite output coefficients implement
`relu(s) - relu(s - cap)`, after max pooling. This bounds both bonuses and
penalties, so extremely hydrophobic or compositionally repetitive sequences
cannot increase a single contribution indefinitely. There are 31 such paired
features, for 62 filters in total.

The negative-class score is zero. The positive-class score is the weighted
sum of these features minus a fixed intercept of 2.40. This intercept is a
heuristic operating point and does not affect AUROC. The scores are not
calibrated probabilities.

Validation completed using only the permitted commands:

- `python3 check.py` passed: 62 filters, widths 8–28, valid synthetic execution.
- `python3 run.py validate_model.py` passed the shape, range, finiteness,
  deterministic-build, padding, and paired-filter clipping checks. It also
  printed scores for a fixed panel of invented motif combinations.

The model was not adjusted using those synthetic outputs. No natural protein
data, fitting, or performance feedback was used. The expected discrimination
comes from combining membrane-compatible composition, N-terminal position,
and aligned cleavage evidence. Strong membrane anchors remain a possible
confounder, while atypical or delayed signals may receive weaker scores.
AUROC, AUPRC, sensitivity, and specificity remain unknown until hidden testing.
