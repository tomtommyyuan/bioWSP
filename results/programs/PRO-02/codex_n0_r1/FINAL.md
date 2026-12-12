# Handwritten residue-disorder model

`weights.py` implements `build(features, classes)` with 33 fixed convolutional
filters. It returns the required `filters`, `V`, and `b` arrays, using the class
order `ordered`, `disordered`. The ordered logit is zero; the disordered logit is
a weighted sum of sequence evidence. Higher differences rank residues as more
likely to be disordered. These scores are not calibrated probabilities.

The main signal is a hand-assigned amino-acid propensity scale averaged over
9, 31, and 65 residues. Proline and soluble polar/charged residues favor
disorder; bulky hydrophobic residues favor packing into a stable structure.
The 31-residue average has the largest weight. Shorter context helps locate
boundaries, while longer context distinguishes extended regions from isolated
loops or sequence motifs.

Smaller nonlinear corrections add biochemical context:

- Low hydropathy, scarce core-packing residues, and scarce aliphatic residues
  strengthen disorder evidence. Strong hydropathy and short hydrophobic
  clusters strengthen order evidence. Hydropathy uses the standard
  Kyte-Doolittle scale, rescaled to zero through one.
- Positive and negative charge imbalances are treated symmetrically. Local
  rectification before smoothing preserves oppositely charged blocks; a
  separate total-charge term also recognizes highly charged, balanced chains.
- Proline, glycine, polar residue groups, and unusually concentrated individual
  polar residues provide soft evidence for flexible, low-complexity stretches.
  Hydrophobic homopolymers receive no low-complexity bonus.
- Cysteine enrichment provides a correction for disulfide- or metal-stabilized
  domains. A modest periodic hydrophobic filter recognizes coiled-coil heptads,
  with proline and glycine weakening this evidence. This helps distinguish
  ordered charged helices from disordered charged regions.
- A small, explicit terminal prior favors flexibility near protein ends.

Most nonlinear filters read 31 residues and average their activations over 17
positions. The broad charge filters average over 65 positions, giving a maximum
receptive field of 95 residues. Mean pooling limits the influence of isolated
motifs. Only the coiled-coil filter uses maximum pooling, across seven possible
heptad phases.

The baseline composition averages normalize over existing residues at sequence
ends. Nonlinear thresholds are embedded in per-residue weights, so padding
attenuates their evidence rather than creating artificial composition excesses.
All numbers are fixed chemistry-based choices; there was no training, fitting,
optimizer, regression, or weight selection using synthetic results. Building
the model is deterministic, uses NumPy, and reads no files or external state.

Validation completed successfully:

- `python3 check.py` accepted all 33 filters, shapes, values, and model outputs.
- `python3 run.py verify_model.py` checked deterministic construction, finite
  outputs, terminal normalization of the baseline, and synthetic behavior.
  Polar and charged examples scored above hydrophobic examples. A polar
  insertion retained a high-scoring interior between low-scoring hydrophobic
  flanks. The periodic coiled-coil example scored below a rearranged example
  with the same composition.

These checks establish implementation validity and basic biochemical behavior,
not predictive accuracy. No real proteins or labels were inspected, and no
AUPRC, AUROC, sensitivity, or specificity was measured. Composition and local
patterns cannot fully resolve folding that depends on distant contacts,
binding partners, modifications, or experimental conditions. The expected
benefit is a transferable sequence-chemistry ranking without dependence on
homology to any training protein.
