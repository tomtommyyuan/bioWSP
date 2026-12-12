# Hand-written CTCF occupancy model

`weights.py` implements a deterministic NumPy `build(features, classes)` with
36 ReLU hidden units. Every preference, coefficient, and threshold is specified
by hand. It performs no file access, network access, process execution, training,
or fitting.

## What it scores

- **Local chromatin accessibility is the main evidence.** A weighted average of
  the supplied log-scale DNase signals uses 85% of the 101-bp window signal and
  15% of the motif signal. The surrounding window captures cleavage beside a
  protected binding site. A continuous increasing curve emphasizes differences
  at low signal and gradually reduces its slope at higher signal.
- **Accessibility context adds support.** Overlap with a DNase peak contributes
  one score unit. The 1-kb signal contributes a smaller, saturating-in-slope
  term. Log distance to a peak receives a modest penalty, capped at about 32 kb.
- **Possible protection adds limited evidence.** Higher window signal than
  motif signal earns a small bonus, capped at 0.444 score units. The opposite
  pattern has a smaller capped penalty. These coarse averages cannot establish
  a true DNase footprint, so the contribution is deliberately limited.
- **CTCF sequence affinity refines the ranking.** A hand-written 15-position
  preference table describes the approximate `CCACCAGGGGGCGCT` core, including
  its degenerate positions. Preferences become natural-log odds against a
  uniform base background. The model considers six placements entirely within
  the candidate's 20 bases, in both orientations, to accommodate uncertainty
  about the supplied database motif's alignment and orientation. Only scores
  above six natural-log units contribute. This table is an approximation from
  biological knowledge, not a reconstruction of the HOCOMOCO matrix.
- **Affinity and accessibility interact.** For each placement, let `q` be its
  log-odds score minus six and `a` the local accessibility signal. Its contribution
  is `0.22 * relu(q) + 0.10 * min(relu(q), 8*a)`. Two ReLU units implement this
  exactly for the nonnegative supplied accessibility features. Strong sequence
  therefore helps at silent sites and contributes slightly more at open sites.

The not-occupied logit is zero; the occupied logit is the combined score with an
intercept of -5. The intercept supplies only a rough classification threshold:
it does not affect ranking and does not imply calibrated probabilities. Feature
and class indices are resolved by name. Flanking sequence outside the candidate
receives zero weight.

## Why this should help

All candidates already pass a CTCF motif threshold, so motif presence alone
cannot identify occupancy. DNase accessibility measured in the same cell line
provides independent evidence that a candidate is exposed to binding. CTCF core
quality can then distinguish stronger recognition sites among similarly open
candidates. Diminishing returns on signal and bounded protection contributions
limit the influence of extreme read depth and noisy coarse footprint estimates.

The key uncertainties are the approximate motif preferences and the manually
chosen balance between accessibility and affinity. Multiple motif placements
are summed after thresholding, rather than reduced to an exact maximum. No
methylation measurements or base-resolution cleavage profiles are available.

## Validation

- `python3 check.py` passed: valid finite arrays, `W0` shape `(2, 409)`, and
  36 hidden units.
- `python3 run.py verify_model.py` passed deterministic construction, array
  shapes, feature/class reordering, and synthetic biological sanity checks.
  Stronger accessibility increased scores; core damage reduced a score at
  fixed accessibility; distance penalties saturated as intended; reversing
  and complementing the candidate preserved its sequence contribution.

These checks used constructed inputs only, without optimization or adjustment
to labels. No real data were accessed and no AUPRC, AUROC, or empirical operating
point was measured. Hidden-test performance remains unknown.
