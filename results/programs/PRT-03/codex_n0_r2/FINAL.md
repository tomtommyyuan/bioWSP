# Hand-written fragment-intensity model

`weights.py` defines `build(features, classes)` and returns the specified NumPy
arrays. The model uses 64 ReLU units, with zero linear weights and zero output
bias. Every coefficient is a hand-chosen constant; there is no training,
optimization, measured-spectrum feedback, or fitted synthetic target.
`build()` is deterministic and performs no file, network, or process access.

## What it does

There are six branches, one for each combination of y/b series and fragment
charge 1/2/3. Each branch uses ten hidden units: one rectified baseline with
local cleavage preferences, followed by nine subtractive penalties. One-hot
gates select the branch. Their magnitude also covers the unscaled mass feature
throughout the stated physical input range.

- **Ion series:** y ions receive higher baseline intensity, reflecting retention
  of charge by the C-terminal basic residue of typical tryptic peptides.
  Basic residues inside b fragments increase their predicted intensity.
- **Charge partition:** larger fragments, additional basic residues, and higher
  precursor charge favor multiply charged products. Basic sites in the
  complementary fragment compete for charge. Retaining all precursor charges
  is penalized, particularly when the complementary fragment is substantial.
- **Fragment size:** very short fragments and low-mass ions are suppressed;
  b1 ions vanish. Small multiply charged fragments incur an additional charge
  capacity penalty. Large singly charged ions and long b ions taper, as do
  products formed by losing only one residue from the other terminus.
- **Cleavage sequence:** cleavage before proline receives the largest boost;
  cleavage after proline is suppressed. Smaller preferences describe aromatic,
  aliphatic, acidic, and basic neighboring residues. Four additional units give
  a bounded boost to cleavage after aspartate when basic-site counts suggest
  proton sequestration, for singly charged b and y products.

The evaluator clips negative outputs to zero. Positive outputs are relative
scores and may exceed one: overall scale does not affect spectrum cosine.

## Why it should help

These rules concentrate predicted intensity on plausible charge states and
fragment sizes while retaining strong, established sequence preferences.
They should improve on a uniform prediction by accounting for both charge
conservation and the chemistry of peptide-bond cleavage. The penalties are
soft because fragmentation and charge partition vary between sequences.

This remains a qualitative approximation. It cannot fully represent secondary
fragmentation, neutral losses, proton mobility, or interactions among distant
residues. No accuracy or optimality claim can be made without measured spectra.

## Validation

- `python3 check.py` validates the array shapes and finite values with H = 64.
- `python3 run.py probe_model.py` checks deterministic construction, feature
  reordering, zero predictions for invalid ions, isolation of the gated
  branches, suppression of b1, and the direction of the proline effect.
  Constructed examples cover precursor charges 1–4 and 6, carbamidomethylated
  cysteine, and extreme fragment masses and basic-residue counts.

These are implementation and qualitative checks only. No real spectra were
accessed and no cosine score was measured.
