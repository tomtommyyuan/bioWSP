# Hand-written CTCF occupancy model

`weights.py` supplies `build(features, classes)` and returns the required NumPy
arrays, with 32 ReLU hidden units. Every coefficient, threshold, and sequence
preference was chosen by hand. There was no training, fitting, data inspection,
or external lookup. `build()` is deterministic and does not read files, access
the network, or start processes. It respects feature and class names rather
than assuming their ordering.

## What the model scores

- **Local accessibility is the main evidence.** A continuous, increasing curve
  scores `0.85 * dnase_100bp + 0.15 * dnase_motif`. The curve gives substantial
  weight to increases above near-zero signal, then progressively smaller
  rewards for higher values. The broader window receives more weight because
  occupied CTCF can protect the motif itself from cleavage.
- **The surrounding chromatin contributes weaker evidence.** A separate
  increasing, saturating curve scores `dnase_1kb`. DNase peak overlap adds
  1.35. Increasing distance to the nearest peak lowers the score, with the
  penalty leveling off around 32 kb. The signal and distance inputs are used
  in their supplied logarithmic units.
- **Two bounded contrasts refine accessibility.** More signal in the 101 bp
  window than over the motif earns a small footprint-like bonus, capped at
  0.36. More local than 1 kb signal earns a concentration bonus, capped at
  0.45. These remain weak terms because regional averages cannot establish
  a nucleotide-resolution footprint.
- **Conserved CTCF sequence contacts supply additional evidence.** Fourteen
  soft detectors recognize the core `CCACCAGGGGGCGC`, allowing known base
  alternatives and penalizing changes at more conserved contacts more heavily.
  They cover all seven placements of this 14 bp core within the 20 bp match,
  in both orientations. The mismatch costs are qualitative hand-written
  preferences, not the unavailable HOCOMOCO matrix. A detector contributes
  `0.28 * max(0, 10 - mismatch_cost)`, at most 2.8 for valid one-hot DNA.
  Detector contributions are summed. Sequence outside the candidate is unused.

Accessible chromatin makes binding possible, and a stronger CTCF recognition
sequence makes binding more plausible within accessible chromatin. Combining
these signals should help separate occupied sites from incidental motif
matches. The emphasis on local accessibility also accommodates the label's
definition: any candidate overlapping a reproducible CTCF peak is positive.

The occupied logit has an intercept of -5; the other logit is zero. This
intercept is a heuristic decision threshold and has no effect on ranking.
Scores are not calibrated probabilities. Methylation, cofactors, and the exact
motif score are unavailable, and the model makes no claim to reconstruct them.

## Verification

- `python3 check.py` passed the supplied sandbox, shape, value, and synthetic
  execution checks: `W0` is `(2, 409)` and the hidden width is 32.
- `python3 run.py verify_model.py` passed behavioral checks on invented inputs:
  accessibility ordering and diminishing returns, damage to conserved motif
  contacts, recognition across placements and orientations, peak and distance
  effects, deterministic weights, and feature/class reordering.

These checks were used only for verification, not fitting. No real examples
were accessed, and no AUPRC, AUROC, or other predictive performance was measured.
