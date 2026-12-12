# Final model

`weights.py` contains the selected model: **63 hand-written convolutional
filters**, with widths from 1 to 32, a `(6, 63)` output matrix, and six
intercepts. It implements `build(features, classes)` using NumPy only.
The build is deterministic and performs no file access, network access,
process execution, training, optimization, or regression.

The final model was candidate 10, with evaluator-reported SHA-256 prefix
`b5c07ffe5cfb`. It achieved **0.4792 macro AUPRC** and **0.7855 macro AUROC**
on the 1,392-protein dev set, the highest macro AUPRC among the ten candidates.

## Biological reasoning

- **Cell membrane:** hydrophobic helices, longer membrane-spanning segments,
  their abundance, terminal anchors, and lipidation motifs support membrane
  association. Alanine receives less hydrophobic weight than Ile/Leu/Val/Phe,
  reducing confusion with alanine-rich soluble regions.
- **Endoplasmic reticulum:** signal peptides, shorter membrane helices,
  short C-terminal anchors, KDEL-like retrieval sequences, KKxx/KxKxx tails,
  protein-disulfide-isomerase active sites, and cytochrome-P450 motifs provide
  complementary evidence. Long hydrophobic spans and abundant cysteine
  modestly counter evidence that could instead describe surface or secreted
  proteins.
- **Golgi apparatus:** a basic N-tail followed by a type-II signal anchor,
  delayed N-terminal helices, Rab/ARF family motifs, Rab prenylation tails,
  and coiled-coil regions support Golgi residence or trafficking. Signal
  cleavage patterns and nuclear basic clusters reduce this score.
- **Mitochondrion:** N-terminal arginine enrichment, acid depletion, and
  amphipathic helices support import presequences. One detector requires an
  initial methionine, while a separate permissive detector retains evidence
  for incomplete records. Carrier-family motifs and basic tail anchors
  provide evidence independent of an import presequence. Strong nuclear
  basic clusters and secretory signals reduce confusion.
- **Nucleus:** compact and extended basic clusters, bipartite import signals,
  serine/arginine and arginine/glycine-rich regions, homeodomains, C2H2 zinc
  fingers, and RNA-recognition motifs support nuclear localization.
- **Cytoplasm:** globular-protein composition and aspartate provide weak
  support; membrane, secretory, mitochondrial, and strong nuclear signals
  reduce the score. These are additive scores, so multiple compartments can
  receive support simultaneously.

A terminal peroxisomal PTS1-like motif reduces several scores because
peroxisomes are outside the six requested compartments. Every coefficient
and motif was supplied by hand from biochemical reasoning. Dev feedback
was used to compare manually designed hypotheses; no protein sequences,
per-protein labels, or per-protein predictions were inspected.

## Window handling and partial records

Every convolution lies wholly within one 500-position window. No filter
crosses the artificial join at position 500. Composition and membrane
abundance means use the first window only, preventing double counting of
short sequences. Selected max-pooled signals also inspect the last window
to recover motifs outside the first 500 residues.

Composition contributions are centered against a fixed, hand-specified
amino-acid background using an occupancy channel. Padding therefore tends
toward neutral composition evidence. Terminal motifs are supporting clues:
their absence does not exclude a compartment. An initial methionine supports,
but cannot establish, a biological N-terminus.

## All dev evaluations

Exactly ten successful dev evaluations were made. Values below reproduce
the evaluator's displayed precision; macro AUPRC was the selection criterion.

| Run | Macro AUPRC | Macro AUROC | Cytoplasm | Nucleus | Cell membrane | ER | Mitochondrion | Golgi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4384 | 0.7486 | 0.588 | 0.667 | 0.588 | 0.350 | 0.346 | 0.091 |
| 2 | 0.4565 | 0.7546 | 0.588 | 0.669 | 0.586 | 0.345 | 0.457 | 0.093 |
| 3 | 0.4629 | 0.7743 | 0.589 | 0.669 | 0.587 | 0.354 | 0.457 | 0.122 |
| 4 | 0.4663 | 0.7739 | 0.591 | 0.664 | 0.587 | 0.371 | 0.456 | 0.129 |
| 5 | 0.4671 | 0.7764 | 0.590 | 0.664 | 0.586 | 0.374 | 0.458 | 0.131 |
| 6 | 0.4766 | 0.7793 | 0.637 | 0.674 | 0.586 | 0.374 | 0.458 | 0.131 |
| 7 | 0.4744 | 0.7845 | 0.637 | 0.674 | 0.586 | 0.374 | 0.437 | 0.139 |
| 8 | 0.4772 | 0.7844 | 0.636 | 0.678 | 0.589 | 0.375 | 0.447 | 0.138 |
| 9 | 0.4787 | 0.7850 | 0.635 | 0.678 | 0.589 | 0.376 | 0.454 | 0.139 |
| **10, final** | **0.4792** | **0.7855** | **0.635** | **0.678** | **0.589** | **0.379** | **0.454** | **0.139** |

The manual revisions tested, in order, were: an initial sorting-signal model;
more specific mitochondrial presequences; ER/Golgi trafficking features;
revised hydrophobicity; carrier-consensus refinement; globular/disordered
composition and distal zinc fingers; stronger Golgi anchor evidence and a
longer mitochondrial detector; removal of that longer detector plus
composition centering; initiator-supported mitochondrial evidence; and
local comparison of short versus long C-terminal membrane spans.

## Validation and limits

`python3 check.py` passed on the final model, confirming 63 valid filters
and widths 1–32. `python3 run.py synthetic_checks.py` also passed. The latter
uses invented sequences to check determinism, finite scores, window bounds,
padding, single-copy composition, terminal retrieval specificity, initiator
gating, and expected responses to nuclear, mitochondrial, membrane, and Rab
signals. It includes short and empty padded inputs and a sequence longer
than 1,000 residues. No synthetic inputs were used to fit weights.

The model cannot infer a missing targeting signal or represent all long-range
interactions. Golgi remains the weakest compartment. The hidden HPA set has
different labels and includes partial records, so these dev scores do not
establish hidden-test performance. The outputs are ranking scores, not
calibrated probabilities; intercepts do not affect AUPRC.
