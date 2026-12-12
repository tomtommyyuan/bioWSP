# Hand-written HCD intensity model

The final `weights.py` is candidate 09, the best of ten manually designed
candidates by mean dev spectrum cosine. Its evaluated SHA-256 prefix is
`269bbba4fbc0`.

It implements the specified linear-plus-ReLU model with 60 inputs, one output,
and 58 hidden units. Every coefficient is a hand-written constant or a simple
derivation of those constants. `build(features, classes)` uses NumPy, is
deterministic, and performs no file access, network access, process creation,
training, optimization, or regression. Dev feedback was used to choose among
manually reasoned variants; no measured spectra were inspected.

## Model behavior and rationale

- Separate piecewise-linear fragment-length envelopes favor singly charged y
  ions and short b ions. Doubly and triply charged ions favor longer fragments.
  The singly charged y envelope moves toward smaller fragments as precursor
  charge increases.
- Charge-allocation penalties account for precursor charge, relative fragment
  length, and fragment arginine, lysine, and histidine counts. Competition from
  basic residues in the complementary fragment reduces proton retention;
  internal basic sites can strengthen singly charged b ions.
- Cleavage before proline is enhanced within plausible size windows. Cleavage
  after proline is suppressed, including a correction for consecutive prolines.
  Extra charge penalties prevent the proline enhancement from overwhelming
  charge-state preferences.
- Smaller local effects favor cleavage after aspartate and selected other
  residues, and before glycine. Aspartate-directed cleavage receives an
  additional boost when arginine can sequester available protons. Minor positive
  effects are reduced for weaker ion channels.
- Low and high m/z penalties model observability. b1 ions are suppressed, while
  singly charged terminal y1 arginine and lysine ions receive specific terms.

ReLU hinges express these rules within the permitted architecture. Large gating
constants select ion series and charge using the supplied indicator features.
The evaluator clips negative outputs to zero. Absolute scale is immaterial to
the spectrum cosine.

These rules capture common tryptic HCD fragmentation and charge-retention
preferences. They remain approximations: the model lacks detailed sequence
context, explicit neutral-loss pathways, and interactions beyond its hand-set
basis functions. Hidden-test performance has not been measured.

## Development evaluations

All ten permitted evaluations completed successfully. Each scored 10,150 dev
spectra and 644,484 candidate ions that can exist. Negative percentages describe
raw predictions before clipping. Source snapshots are `candidate_01.py` through
`candidate_10.py`; variant descriptions identify their parent where needed.

| Call | Hand-written variant | Mean cosine | Median cosine | Negative |
|---|---|---:|---:|---:|
| 1 | Initial physical rules | 0.6230 | 0.6293 | 57.5% |
| 2 | Revised singly charged y size envelope; terminal arginine ion | 0.6450 | 0.6615 | 56.5% |
| 3 | Stronger proline and local cleavage effects | 0.6489 | 0.6657 | 55.9% |
| 4 | Stricter charge allocation and charge-dependent size shifts | 0.6377 | 0.6575 | 60.1% |
| 5 | Broader singly charged y envelope, based on 3 | 0.6456 | 0.6638 | 55.1% |
| 6 | Short b-ion preference and internal basic-site retention, based on 3 | 0.6597 | 0.6769 | 55.0% |
| 7 | Low-mass observability and terminal y1 lysine/arginine terms | 0.6640 | 0.6813 | 54.3% |
| 8 | Proline charge compatibility and consecutive-proline correction | 0.6649 | 0.6818 | 54.6% |
| **9** | **Scale minor residue effects by ion channel; refine basic-residue effects** | **0.6669** | **0.6847** | **55.3%** |
| 10 | Blend fragment mass with length for size envelopes | 0.6666 | 0.6825 | 55.2% |

Candidate 09 was restored unchanged after evaluation 10. No evaluations beyond
the ten-call allowance were requested.

## Validation

Both final validation commands passed:

- `python3 check.py` confirmed the required interface, array shapes, finite
  weights, and synthetic execution. It reported 58 hidden units and SHA-256
  prefix `269bbba4fbc0`, matching the selected evaluated candidate.
- `python3 run.py inspect_model.py` checked constructed peptides spanning
  lengths 7–30 and precursor charges 2, 3, 4, and 6. Predictions were finite,
  every constructed spectrum had positive signal, and b1 ions were suppressed.
  This check uses no measured data and does not fit parameters.
