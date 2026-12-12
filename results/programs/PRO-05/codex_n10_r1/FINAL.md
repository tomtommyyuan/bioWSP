# Hand-written protein compartment model

The final model is `weights.py`, exposing `build(features, classes)`. It uses
64 convolutional filters of widths 1–32, a six-row linear output matrix, and
constant intercepts. All weights are hand-specified from biochemical rules.
The function is deterministic, uses NumPy, and performs no file access,
network access, process creation, training, or fitting.

## What the model measures

- **Membrane insertion and secretory targeting:** short, long, and very long
  hydrophobic cores; hydrophobic-segment abundance; early signal peptides;
  internal membrane spans; and C-terminal anchors. Charged residues and
  proline interrupt a core. Longer cores favor plasma membrane over the
  thinner membranes of the early secretory pathway. Signal-peptide evidence
  alone contributes negatively to the cell-membrane ranking because it also
  occurs in secreted proteins.
- **Mitochondrial targeting:** N-terminal Arg/Ala/Leu/Ser enrichment, depletion
  of acidic residues, and an approximately 3.6-residue amphipathic helix.
  Lysine-rich nuclear signals and hydrophobic secretory signals receive
  different weights. An internal mitochondrial-carrier signature and its
  repeat count provide evidence for carriers without a cleavable presequence.
- **Nuclear targeting:** compact and extended basic patches, bipartite import
  signals, Arg/Gly and Arg/Ser enrichment, C2H2 zinc fingers, nuclear-receptor
  DNA-binding motifs, and an RNA-recognition motif.
- **ER residence:** C-terminal KDEL-like and dilysine retrieval signals,
  protein-disulfide-isomerase, cytochrome-P450, and UGT motifs, plus membrane
  and signal-peptide features.
- **Golgi residence and trafficking:** short type-II N-terminal anchors,
  coiled coils and their abundance, Rab and ARF motifs, and prenylation signals.
  Myristoylation supplies weaker membrane and Golgi evidence.
- **Broad composition:** basic, acidic, disordered, cysteine, and aliphatic
  content provide weak evidence independent of terminal targeting signals.
  Aliphatic enrichment supports folded cytoplasmic and mitochondrial proteins.
  A terminal peroxisomal targeting signal lowers all six scores.

These features reflect established targeting mechanisms and family-associated
sequence patterns. Their linear combination allows several compartments to
receive high scores simultaneously. Intercepts are hand-set and do not affect
AUPRC; the scores are not calibrated probabilities.

## Windows and incomplete records

Hydrophobic and composition features examine the two 500-residue windows
separately. Motif counts for RGG, glycosylation, and mitochondrial-carrier
repeats use only the first window to avoid counting a short protein twice.
Terminal retention motifs align to position 999.

Composition contributions are centered using approximate background amino-acid
proportions and a residue-occupancy filter. This removes the background offset
that otherwise changes with padding in short records. Broad composition and
internal motifs remain available when biological termini are missing.
End-specific filters still describe the supplied record's ends; they cannot
establish whether those ends are biological termini.

## Development evaluations

Seven of the ten permitted dev evaluations were used. Only aggregate metrics
were observed; no real sequences, individual labels, or individual predictions
were inspected. Candidate changes were manual biological rules, with no
optimizer, regression, parameter sweep, or fitting on synthetic examples.

All values below are evaluator output. Per-compartment columns are AUPRC;
the evaluator computes macro AUPRC before rounding those columns.

| Run | Macro AUPRC | Macro AUROC | Cytoplasm | Nucleus | Cell membrane | ER | Mitochondrion | Golgi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.4152 | 0.7628 | 0.549 | 0.630 | 0.603 | 0.237 | 0.361 | 0.110 |
| 2 | 0.4328 | 0.7716 | 0.549 | 0.630 | 0.604 | 0.260 | 0.417 | 0.136 |
| 3 | 0.4357 | 0.7725 | 0.547 | 0.647 | 0.609 | 0.267 | 0.408 | 0.136 |
| 4 | 0.4372 | 0.7756 | 0.562 | 0.650 | 0.599 | 0.268 | 0.408 | 0.136 |
| 5 | 0.4458 | 0.7782 | 0.599 | 0.652 | 0.599 | 0.268 | 0.422 | 0.136 |
| 6 | 0.4545 | 0.7788 | 0.598 | 0.652 | 0.607 | 0.288 | 0.437 | 0.145 |
| **7 (final)** | **0.4556** | **0.7796** | **0.598** | **0.652** | **0.607** | **0.288** | **0.443** | **0.145** |

1. Initial 48-filter sorting-signal model.
2. Distinguished mitochondrial presequences from secretory signals and added
   P450, ARF, mitochondrial-carrier, and type-II Golgi-anchor features.
3. Centered broad composition to reduce padding-dependent offsets.
4. Refined secreted-versus-membrane and cytoplasmic-versus-targeted evidence;
   added nuclear-receptor and UGT motifs and broadened ER retention variants.
5. Added centered aliphatic composition and coiled-coil abundance.
6. Added very long hydrophobic cores, acid-depleted presequences, and
   myristoylation; removed an insufficiently specific short SNARE-like motif.
7. Added mitochondrial-carrier repeat density, reaching 64 filters.

The final candidate had the highest observed macro AUPRC. Dev labels follow
UniProt conventions; the hidden HPA labels and incomplete records differ.
Consequently these dev results are not estimates of guaranteed test performance.
Golgi remains the weakest compartment: many residents lack a distinctive short
sequence signal, and trafficking, interactions, and topology cannot be fully
represented by this model.

## Validation

`python3 check.py` passed with 64 filters, widths 1–32, valid shapes and values,
and successful synthetic execution.

`python3 run.py probe_model.py` passed deterministic, constructed signal-response
checks: adding an NLS raises nuclear score; a membrane span raises membrane
score; KDEL raises ER score; a presequence raises mitochondrial score; a Rab
prenylation tail raises Golgi score; and three carrier signatures provide more
mitochondrial evidence than one. Empty padding produces only the intercepts,
and repeated builds return identical weights. These examples were used for
verification only, not fitting.
