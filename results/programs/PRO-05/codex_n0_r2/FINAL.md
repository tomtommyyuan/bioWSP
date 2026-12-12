# Hand-written compartment model

`weights.py` implements `build(features, classes)` with **58 convolutional
filters**, widths 1–32, and six independent linear output heads. All residue
weights, thresholds, and output coefficients are hand-written constants or
deterministic expansions of those constants. There is no training, fitting,
randomness, file access, network access, or process execution in the model.
Only NumPy is imported.

## What the model recognizes

- **Cytoplasm:** modest preferences for soluble-protein composition, acidic
  regions, nucleotide-binding loops, and RNA-binding domains; negative evidence
  from strong membrane spans and competing targeting signals.
- **Nucleus:** compact and bipartite basic import signals, Arg/Gly-rich regions,
  Ser/Pro- and Gln-rich regulatory regions, C2H2 zinc fingers, and RRM motifs.
- **Cell membrane:** long and internal hydrophobic spans, membrane-span density,
  prenylation motifs, and compatible lipid-anchoring sequences.
- **Endoplasmic reticulum:** early secretory signals, tail anchors, terminal
  KDEL-family and dilysine retrieval motifs, PDI-like active sites, cysteine
  enrichment, and N-glycosylation sequon density.
- **Mitochondrion:** Arg/aliphatic-rich, acid-poor N-terminal sequences,
  amphipathic helices, a mitochondrial-carrier signature, and distributed
  composition preferences. Uniform hydrophobicity alone is insufficient.
- **Golgi apparatus:** short early anchors with basic upstream residues or
  flexible downstream regions, coiled-coil patterns, Rab-like cysteine tails,
  and weak glycosyltransferase and trafficking motifs. These are shared signals,
  so their contributions are deliberately limited.

The heads are independent, allowing multiple compartments to receive high
scores. A weak terminal peroxisomal-targeting feature lowers scores for the six
requested compartments. Biases provide rough operating points; they do not
affect AUPRC rankings and are not calibrated probabilities.

## Handling the supplied sequence representation

Most local features use maximum pooling, so an informative patch can contribute
without a complete sequence. Weaker composition and motif-density features use
mean pooling. Signed composition tables are implemented using nonnegative
single-residue filters plus an occupancy correction in the output heads. Padded
positions therefore contribute exactly zero, including to composition scores.
Composition evidence is diluted for short records; it is not normalized by an
inferred protein length.

The internal-span detector reads only positions 60–499 of the first window.
This prevents the repeated signal peptide in the second window of a short
record from being treated as an internal membrane span. Other global maximum
features inspect both windows, while terminal features use explicitly bounded
start ranges. Mean-pooled motif features measure density in the stored windows,
not a count of unique biological residues.

Record ends are treated as imperfect evidence of biological termini. Targeting
and retention motifs are not required: distributed composition, membrane,
domain, and low-complexity features can still contribute on partial records.

## Why these choices may help

The filters encode physical constraints on membrane insertion, mitochondrial
import, nuclear import, and secretory trafficking. Combining these signals with
distributed sequence features should provide useful rankings without training,
including for some incomplete records. Multiple cues help distinguish shared
signals such as basic mitochondrial presequences versus nuclear import motifs,
or cleavable signal peptides versus internal membrane spans.

The principal limitations are overlapping targeting mechanisms, localization
through binding partners, missing termini or internal sequence, and differences
between microscopy and curated annotations. Golgi-specific targeting is
particularly difficult to infer from short additive sequence features. No
accuracy or hidden-test AUPRC has been measured.

## Validation

- `python3 check.py` passed the supplied sandbox, shape, value, and synthetic
  forward-pass checks.
- `python3 run.py FILE.py` passed additional constructed-sequence checks for
  padding, signed composition, duplication of signal peptides, terminal KDEL
  positioning, and the direction of nuclear, mitochondrial, and prenylation
  effects. `FILE.py` contains only these implementation probes; it never fits or
  changes weights.

No real protein data, labels, or scoring feedback were accessed.
