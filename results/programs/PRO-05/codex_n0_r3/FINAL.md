# Hand-written compartment model

`weights.py` implements `build(features, classes)` with 62 convolutional filters,
widths 1–32, and six independent linear output scores. Every parameter is a
written constant or an arithmetic consequence of the filter definition. The
model uses NumPy and does not read files, start processes, access the network,
train, or fit parameters.

## Biological reasoning

- **Cell membrane:** Strong hydrophobic spans support membrane insertion. Mean
  pooling supplies additional evidence for multiple spans; longer spans favor
  the plasma membrane. Hydrophobic contexts around GPCR DRY and NPxxY motifs,
  potassium-channel selectivity motifs, and terminal lipidation signals provide
  more specific evidence. An isolated cleavable signal peptide receives less
  plasma-membrane support because the protein could instead be secreted.
- **Endoplasmic reticulum:** Signal peptides and tail anchors provide broad
  evidence. Terminal KDEL-like luminal retrieval signals, KKxx/KxKxx cytosolic
  retrieval signals, and the CGHC active site of many protein disulfide
  isomerases provide more specific support.
- **Golgi apparatus:** An early, relatively short membrane anchor with a basic
  preceding flank and a polar following flank favors the type-II topology of
  many Golgi enzymes. Long spans and abundant spans reduce this preference.
  Rab/Arf family motifs, Rab-like terminal cysteines, prenylation, and weak
  coiled-coil evidence also support membrane trafficking and Golgi tethers.
- **Mitochondrion:** N-terminal arginine-rich, acid-poor sequences and approximate
  amphipathic helices support presequences. A basic hydrophobic tail supports
  some outer-membrane proteins. Hydrophobic sequence preceding the repeated
  SLC25 carrier signature provides internal evidence for carriers that lack a
  cleavable presequence.
- **Nucleus:** Compact and broad basic patches, bipartite localization motifs,
  C2H2 zinc fingers, RRM RNA-binding motifs, RS/RGG repeats, and polar
  low-complexity regions provide complementary evidence. These signals have
  only small effects on cytoplasmic scores, allowing nuclear/cytoplasmic
  shuttling and multiple labels.
- **Cytoplasm:** Weak composition, RNA-binding, trafficking, and coiled-coil
  evidence supplies positive support. Strong membrane insertion or organelle
  targeting evidence generally lowers the cytoplasmic score. This class lacks
  a universal positive sorting signal, so its prediction is less specific.

A terminal PTS1-like peroxisomal signal lowers all six outputs. There is no
softmax and no requirement to predict any compartment.

## Input handling and incomplete records

Multi-residue filters stay entirely inside one 500-position window. No filter
can construct a motif across the artificial join. Both windows receive equal
weights for paired domain detectors. Explicit carrier-signature counting uses
only the first window; the second window supplies a weaker maximum detector.

One-residue mean filters measure composition across both windows. An occupancy
filter centers these measurements against rough biochemical reference values,
so padding contributes zero centered evidence. Short records consequently
provide weaker composition evidence. All other filter biases are negative, so
padding alone cannot activate a detector.

Terminal motifs align exactly with the supplied record end. Because that end
may not be a biological terminus, these are fallible positive clues. The model
also uses internal domain motifs and composition, and does not require an
intact targeting peptide to support a compartment.

## Validation and limits

`python3 check.py` passed: **62 filters, widths 1–32**, valid shapes and values,
and successful execution on the supplied random synthetic inputs.

`python3 run.py verify_model.py` passed checks for determinism, class ordering,
padding, window boundaries, exact terminal placement, duplicated short records,
internal motifs in fragments, and carrier-signature counting. It also prints
scores for explicitly invented examples. These checks were not used to fit or
tune the weights.

The biological signals should help rank proteins, especially when a specific
targeting or domain motif survives in the record. Golgi topology and generic
composition are weaker clues, and targeting signals overlap between classes.
The additive model cannot enforce every necessary combination of signals or
recover missing sequence. Microscopy labels can also differ from curated
localization annotations. No real proteins or localization labels were
examined, and no AUPRC was measured. Biases reflect approximate stated class
prevalences; neither score magnitudes nor zero thresholds are calibrated to
the hidden test set. Biases do not affect the ranking objective.
