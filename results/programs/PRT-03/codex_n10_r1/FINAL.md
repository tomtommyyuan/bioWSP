The final model is `weights.py`, with a linear term and 43 ReLU hidden units.
It implements `build(features, classes)` using deterministic NumPy arrays and
feature-name lookup. Every coefficient was written by hand. The function does
not read files, access the network, or start processes. No training examples,
optimizers, gradient steps, or regression were used.

The model gives each candidate ion a relative intensity score. The evaluator
clips negative scores to zero. Positive scores can exceed one: the objective
depends on the pattern within a spectrum, not its absolute scale.

The main chemical assumptions are:

- Tryptic peptides favor y ions because the basic C-terminal residue retains
  charge. Arginine, lysine, and histidine in either complementary piece also
  influence charge partitioning. Their general intensity bonuses saturate.
- Fragment charge should agree with precursor charge, relative fragment size,
  and the distribution of basic residues. Very short multiply charged ions are
  suppressed. Keeping all precursor charges is penalized more when the other
  fragment has basic residues.
- Cleavage before proline is enhanced, especially with a hydrophobic neighbor
  and a compatible y-ion charge. Cleavage after proline is suppressed.
  Aspartate/glutamate cleavage is enhanced when arginine sequesters protons;
  histidine and other local residues have additional hand-set effects.
- Medium-mass y ions receive a broad preference. Very low-mass ions, very
  high-mass ions, and fragments close to the entire peptide are reduced.
  Ordinary b1 ions are suppressed, b2 receives a stability bonus, and long
  singly charged b products are reduced to reflect secondary fragmentation.

These rules capture charge retention, preferred bonds, and product stability
using the supplied descriptors. They are approximate chemical priors, not a
complete mechanistic model or calibrated absolute intensities.

All ten permitted dev evaluations were used. Each scored 10,150 spectra and
644,484 candidate ions that can exist. The last two candidates did not improve
the mean, so the exact source from evaluation 8 was restored as the final model.
Its reported SHA-256 prefix is `91e63026b144`.

| Evaluation | Hand-written change | Mean cosine | Median cosine | Predictions below zero |
|---|---|---:|---:|---:|
| 1 | Initial charge, size, and cleavage rules | 0.6164 | 0.6323 | 57.4% |
| 2 | Correct short singly charged ions; refine proline, termini, and acidic cleavage | 0.6270 | 0.6418 | 59.6% |
| 3 | Prefer shorter b ions; relax low-mass penalty | 0.6312 | 0.6465 | 57.4% |
| 4 | Strengthen basic-residue charge retention and terminal-arginine effects | 0.6341 | 0.6441 | 57.5% |
| 5 | Add medium-mass y-ion preference | 0.6394 | 0.6501 | 58.2% |
| 6 | Strengthen local cleavage preferences and acidic-cleavage conditions | 0.6531 | 0.6642 | 57.6% |
| 7 | Allow a neutral complementary fragment when retaining all charges | 0.6570 | 0.6670 | 56.3% |
| **8 (final)** | Add hydrophobic/proline and histidine interactions; harden charge gate | **0.6593** | **0.6706** | **56.6%** |
| 9 | Extra low-charge mobile-proton proline enhancement | 0.6591 | 0.6699 | 56.6% |
| 10 | Starting from 8, reduce nonbasic b products of 2+ tryptic peptides | 0.6577 | 0.6684 | 57.7% |

Validation: `python3 check.py` passed for the restored final model.
`python3 run.py sanity.py` passed checks on explicitly invented peptide spectra
and verified that reversing the feature order preserves the weights' meaning.
The synthetic examples were used only to inspect behavior, never to fit weights.
No hidden-test results were available.
