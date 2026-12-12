# Hand-written intrinsic-disorder model

`weights.py` implements `build(features, classes)` and returns 29 convolutional
filters, a two-row output matrix, and an output bias. Row 0 scores ordered
residues; row 1 scores disordered residues. The implementation uses only NumPy,
is deterministic, and performs no file access, network access, or process
creation. Every weight is a fixed biochemical prior or an arithmetic expansion
of one. No training, parameter search, or fitting was performed, including on
the synthetic examples.

## What the model does

The main signal is a hand-written amino-acid propensity averaged over 9, 31, and
65 residues. Most weight goes to the longer windows: a short solvent-exposed
loop should retain evidence from the surrounding folded domain, while a long
polar region should score consistently as disordered. Proline, polar residues,
and charged residues favor disorder; bulky hydrophobic residues and cysteine
favor order.

Additional filters express complementary biochemical rules:

- Normalized Kyte–Doolittle hydropathy and absolute net charge supply a weak
  charge–hydropathy prior. Separate positive and negative charge filters treat
  acidic and basic regions symmetrically.
- A shortage of packing-capable side chains supports disorder. Enrichment and
  nearby clusters of those side chains support a folded domain.
- Enrichment in G/S/P, Q/N/S/T, or charged residues supports flexible, polar, or
  highly charged regions. Individual residue enrichment supplies a simple
  low-complexity signal. Hydrophobic homopolymers receive no complexity bonus;
  alanine receives only a small one.
- Cysteine clusters and sustained hydrophobic runs support order, accounting
  for disulfide/metal-stabilized domains and membrane helices.
- A four-heptad filter detects hydrophobic spacing compatible with a coiled
  coil, with penalties for helix-breaking residues. A separate filter detects
  proline-containing G-X-Y collagen-like repeats. These address two cases where
  composition alone can suggest disorder despite organized structure.
- A small terminal bonus reflects the greater flexibility often found at
  protein ends.

Linear composition features use width-one embeddings followed by mean pooling,
so terminal means use exactly the residues that exist. Rectified composition
thresholds are encoded in the per-residue weights, preventing zero padding
from creating spurious enrichment. Pooling over complete motif phases makes
the repeat filters insensitive to their alignment with the residue center.

The ordered score is zero. The disordered score is the weighted sum of these
features plus a fixed bias. Its magnitude and zero crossing are not calibrated
probabilities; the primary objective is a useful ranking across proteins.
All supplied sequence residues provide context, without assuming that an
unlabelled residue is ordered.

## Validation

- `python3 check.py` passed: 29 valid filters, widths 1–31, and valid pooling
  and output arrays. The checker also evaluated random synthetic inputs.
- `python3 run.py sanity.py` passed determinism, output-shape, and finite-value
  checks, including one-residue inputs and truncated terminal windows.
- Invented polar/proline-rich, Q/N-rich, and R/G-rich sequences scored above
  invented packing-rich and hydrophobic sequences. Invented coiled-coil and
  collagen repeats received lower average scores from their motif filters.
  In a synthetic packing-rich / polar / packing-rich sequence, mean score
  differences were approximately −1.84 / +2.42 / −1.84.

These examples check the intended behavior, not prediction accuracy. They were
not used to adjust the weights. No real sequences or labels were accessed, and
no AUPRC, AUROC, sensitivity, or specificity was measured.

## Expected strengths and limits

The model should recognize extended, compositionally biased IDRs because their
solvent preference, charge, low packing potential, and low complexity reinforce
one another. Broader context should reduce false positives in ordinary loops.

It cannot infer tertiary contacts, binding partners, modifications, or cellular
conditions. Short IDRs and disordered binding motifs can be diluted by nearby
folded sequence. Some charged folded proteins and unusual hydrophobic IDRs will
violate the priors. The repeat filters describe structural possibilities, not
proof of folding; they also lose evidence near sequence ends. In the synthetic
checks, coiled-coil and collagen termini consequently scored higher than their
interiors. Hidden-test performance remains unknown.
