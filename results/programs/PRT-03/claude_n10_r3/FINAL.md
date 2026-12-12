# Hand-written fragment-intensity model (HCD, NCE 28)

## What the model does
`weights.py` builds a one-hidden-layer ReLU model (H = 18, W0 = 0, b = 0). Every weight is set by hand. No fitting.

**Gating.** Each hidden unit belongs to one ion series and one fragment charge (y¹⁺, b¹⁺, y²⁺, b²⁺, y³⁺, b³⁺).
Its pre-activation is `score(x) + 50·(is_type + is_charge − 2)`. For its own series the gate adds 0, and for every
other series it adds −50 or less, so the ReLU outputs zero. This gives each series its own additive model inside one
weight set. Ions that cannot exist (all descriptors 0) are pushed to −100 and come out as 0.

**Score of each series (chemistry used):**
- *Bond preferences* (one table for the residues on each side of the cleaved bond, shared by all series and scaled down
  for the weaker ones):
  - Cleavage N-terminal to proline is strongly increased (cside_P +0.6 on the y¹⁺ scale).
  - Cleavage C-terminal to proline is suppressed (nside_P −0.42).
  - The aspartate effect: cleavage C-terminal to D is increased (+0.24); E and H somewhat less.
  - Cleavage next to glycine is reduced.
  - Small positive effects after I, L and V.
- *Mobile protons and basic residues*:
  - y ions lose intensity when the rest of the peptide holds an extra R, H or K, because that residue keeps a proton
    on the N-terminal piece.
  - b ions gain when they contain R, H or K.
  - Multiply charged fragments gain from extra basic residues. The C-terminal K or R is not counted as extra, via
    the cterm flags.
- *Precursor charge*:
  - 2+ and 3+ fragments rise with precursor charge and with relative fragment length.
  - Singly charged y ions at high m/z are penalised once the precursor charge is 3 or more. This is a soft AND, built
    as relu(0.0012·mz + 0.8·z − 3.52).
- *Position*:
  - b1 is suppressed, and b2 gets a small bonus (oxazolone b2).
  - b ions decay with length and m/z, because large b ions fragment further in HCD.
  - y1 gets a bonus when the C-terminal residue is R.
  - Ions whose complement would be one residue (y(n−1)), or b²⁺ ions whose complement is one or two residues, are
    penalised.
  - y¹⁺ has a flat baseline over length and m/z.
- y¹⁺ is the strongest series (baseline 0.36), b¹⁺ comes next (0.26), and the multiply charged series start below
  zero and only rise above it for long fragments of highly charged precursors.

## Why I expect it to work
- These are the main known rules of HCD fragmentation for tryptic peptides: y ions dominate, the proline and
  aspartate effects hold, protons sit on R, K and H, fragment charge grows with precursor charge and fragment size,
  and there are almost no b1 ions.
- Cosine only depends on the pattern within a spectrum, so the model only has to rank and space the ions sensibly
  inside each spectrum.
- Dev protein groups are disjoint from the test groups, but the model has no peptide-specific parameters, so the dev
  score should carry over.

## Dev results (all 10 evaluations used, mean / median spectrum cosine)
| # | change | mean | median |
|---|---|---|---|
| 1 | initial model | 0.6393 | 0.6656 |
| 2 | lower y baseline (0.30), much lower b baseline (0.12) | 0.6172 | 0.6464 |
| 3 | b baseline raised to 0.36 | 0.6246 | 0.6469 |
| 4 | b back to 0.26; y¹⁺ m/z slope +0.00015 | 0.6267 | 0.6482 |
| 5 | y¹⁺ m/z slope −0.0002 | 0.6107 | 0.6343 |
| 6 | m/z slope 0; bond effects ×1.5 | 0.6403 | 0.6648 |
| 7 | y(n−1) penalty also for y²⁺/y³⁺; b²⁺/b³⁺ weaker for long fragments | 0.6447 | 0.6711 |
| 8 | removed the extra penalty on y1/y2 | **0.6477** | **0.6715** |
| 9 | small bonus for y1/y2 instead | 0.6434 | 0.6639 |
| 10 | slower b-ion length decay (−0.01 per residue) | 0.6422 | 0.6652 |

The final `weights.py` is configuration 8: changes 9 and 10 were reverted. Dev score: mean 0.6477, median 0.6715,
10.4% of predictions below zero. A constant prediction scores 0.392 on the training spectra. I could not re-score the
reverted file, because no evaluations were left.

I tuned a few knobs (b/y balance, m/z slope, bond scale, short-y term, b decay) by hand from these dev scores, one or
two at a time. That is mild selection on dev, so the test score may be slightly below 0.648.
