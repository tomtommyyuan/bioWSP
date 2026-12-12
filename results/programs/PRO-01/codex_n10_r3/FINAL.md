The final model is in `weights.py`. Its `build(features, classes)` function
returns 39 hand-specified convolutional filters, widths 7–24, and a two-class
linear output. It uses only NumPy, is deterministic, and performs no file reads,
network access, process creation, training, or parameter fitting. The class order
is `no_signal_peptide`, then `signal_peptide`, as specified in TASK.md.

The final dev results on 2,089 proteins are **AUROC 0.9806**, **AUPRC 0.8874**,
**sensitivity 0.9482**, and **specificity 0.9562**. This was the highest observed
dev AUROC among the ten evaluated versions. The evaluated and checked final
`weights.py` has SHA-256 prefix `e6088db7ad95`. Hidden-test performance has not
been measured.

The model recognizes the N-terminal architecture expected for a cleaved Sec
signal peptide:

- Twelve filters detect hydrophobic cores of 8, 11, 14, or 17 residues. A
  qualitative amino-acid scale rewards leucine, cysteine, and other hydrophobic
  residues, gives alanine a moderate reward, and penalizes charged residues and
  proline. Overlapping pooling ranges favor early cores while accommodating
  longer N-terminal regions.
- Nineteen filters combine a hydrophobic core with a less hydrophobic cleavage
  region. They favor small residues at cleavage positions −3 and −1, penalize
  proline immediately after cleavage, and allow several core and cleavage-region
  lengths. One weak additional filter accommodates cleavage through residue 46.
  Each filter evaluates the core and cleavage pattern together before pooling.
- Three filters describe the initial charge pattern: a small reward for positive
  net charge and penalties for early acidic residues.
- One permissive hydrophobic-core filter supplies weak evidence for sequences
  that do not activate the more selective detectors.
- Four negative filters penalize unusually long hydrophobic helices, later
  membrane helices, and hydrophobic cores followed by basic residues. These
  features help distinguish cleaved signals from uncleaved membrane anchors.

All filters use ReLU and max pooling. The negative-class score is zero; the
positive-class score is the weighted sum of activations minus 3.1. This offset
sets the classification threshold and does not affect AUROC or AUPRC. Scores
are ranking scores, not calibrated probabilities. Padded residues contribute
no amino-acid weight under the supplied model evaluator.

The biological rationale is that secretory signals contain a contiguous early
hydrophobic segment followed by a compatible cleavage site. Soluble and
mitochondrial targeting sequences usually lack that combination; uncleaved
membrane anchors often have longer helices or a different adjacent charge
pattern. These are approximate sequence rules, so some membrane anchors and
unusual signal peptides remain difficult to distinguish from only 70 residues.

All ten permitted dev evaluations were used. Revisions were written manually
from these biological considerations and compared using the reported aggregate
metrics. No protein sequences, labels, or per-protein dev predictions were
inspected, and no optimizer, regression, or gradient procedure was used.

| Evaluation | Manually specified revision | AUROC | AUPRC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Initial core, cleavage, charge, and membrane-helix filters | 0.9748 | 0.8103 | 0.9288 | 0.9584 |
| 2 | More cleavage weight; basic residues after a helix penalized | 0.9754 | 0.8211 | 0.9515 | 0.9506 |
| 3 | Stricter cleavage preferences and stronger anchor penalties | 0.9767 | 0.8454 | 0.9482 | 0.9506 |
| 4 | Signal-peptide-oriented hydrophobicity scale | 0.9767 | 0.8537 | 0.9515 | 0.9438 |
| 5 | Stronger early-acidity penalties and permissive core detector | 0.9777 | 0.8585 | 0.9547 | 0.9354 |
| 6 | Further increase in cleavage weight; subsequently reverted | 0.9775 | 0.8600 | 0.9676 | 0.9258 |
| 7 | Overlapping position ranges; cleavage weight restored to evaluation 5 | 0.9795 | 0.8829 | 0.9709 | 0.9124 |
| 8 | Moderate alanine reward to reduce low-complexity responses | 0.9804 | 0.8873 | 0.9709 | 0.9258 |
| 9 | Excess-basic-residue penalty; output offset changed to −3.1 | 0.9781 | 0.8858 | 0.9482 | 0.9573 |
| 10 | Basic-count penalty removed; long-signal cleavage extension; final model | **0.9806** | **0.8874** | **0.9482** | **0.9562** |

Final validation passed with `python3 check.py`: 39 filters, valid shapes and
values, and successful synthetic inference in the sandbox. The constructed
sequence checks in `synthetic_checks.py`, run with
`python3 run.py synthetic_checks.py`, also passed. They verify finite scores and
that a typical cleavable signal outranks versions with acidic or basic core
interruptions and a later membrane anchor; a short cleavable signal also
outranks an amphipathic targeting sequence. The printed final examples include
11.112 for a typical signal, 2.343 for an N-terminal membrane anchor, −5.095 for
a later membrane anchor, and −2.011 for an alanine-rich low-complexity sequence.
These artificial examples are behavior checks, not estimates of accuracy.
