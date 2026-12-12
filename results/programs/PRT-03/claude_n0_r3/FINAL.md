# Hand-written HCD fragment-intensity model

`weights.py` builds a ReLU network with one hidden layer of 18 units. The linear part W0 is all zeros. Every weight
was set by hand from what is known about how protonated tryptic peptides fragment. Nothing was fitted, and the
model was never run on real data.

## Structure
- **Gated class units.** Each candidate ion falls into one of six classes: y or b, at fragment charge 1, 2 or 3.
  Each class has a main unit `relu(score + M*(ion_is_t + frag_charge_is_c - 2))` with M = 10. Inside its own class
  the unit gives a hand-set additive score; for every other ion it gives exactly 0. This lets each class have its
  own weights on length, precursor charge, residues and basic sites.
- **Gated hinge units**, with negative output weights, change the shape of the score:
  - weaker y1 and y2;
  - weaker y(n-1), whose partner is the unstable b1;
  - b1 removed entirely, and the drop in b-ion intensity with length levels off after b5;
  - for 3+ and higher precursors, long y and b ions move from 1+ to 2+. This uses a soft AND,
    `relu(a*(rel_len - t) + a*(1-t)*(z-3))`. It is exactly 0 for 2+ precursors and grows with both the fragment's
    relative length and the precursor charge;
  - for 4+ and higher precursors, the longest y ions move on from 2+ to 3+;
  - multiply charged fragments need enough residues to carry the charges.
- **One ungated unit** removes ions below about m/z 115, the low end of the scan.
- **Scores below zero are clipped to 0.** So strong negative effects, such as cleavage C-terminal to proline or a
  b1 ion, remove the ion instead of only lowering it.

## Chemistry encoded
- **y ions dominate** HCD spectra of tryptic peptides, because the C-terminal K or R holds a proton. y 1+ ions are
  flat to strong from y3 to y(n-2). b ions are weaker: b2 is strongest and longer b ions fall off, since b ions
  break down further in HCD.
- **Bond residue effects**, shared by all classes and scaled by class:
  - the proline effect: cleavage N-terminal to P is strongly enhanced, and C-terminal to P is suppressed;
  - the aspartate effect, and a weaker one for E;
  - I, V and L favour cleavage after them;
  - cleavage next to G is reduced.
- **Mobile protons and basic residues:**
  - when R, K or H sit in the b part of the peptide, y ions get weaker;
  - b ions containing R, K or H get stronger, and so do their 2+ forms;
  - an H inside a y fragment favours y 2+;
  - b ions are a little stronger in K-terminated peptides.
- **How fragment charge depends on precursor charge:**
  - 2+ precursors give almost only 1+ fragments;
  - 3+ precursors give short y 1+ and long y 2+ ions (and the same pattern for b ions, at lower intensity);
  - 4+ and higher give mostly 2+ fragments, with some 3+ for the longest.

## Why I expect it to work
The score is a cosine within each spectrum, so it rewards getting the relative pattern right. That pattern is
mostly set by which y-ion series and charge state dominate, plus the very strong proline-directed cleavages. The
model encodes both, and predicts close to 0 for ion types that are rarely seen (b1, multiply charged fragments
from 2+ precursors, very short multiply charged fragments). It should therefore clearly beat the constant
baseline (0.392).

I checked this only by eye: `demo.py` (run with `python3 run.py demo.py`) prints predicted spectra for a few peptides
I built myself. Limitations:
- effects that multiply together are only approximated by sums;
- the residue effects are rough values from the literature;
- the 4+ and higher regime is coarse.
