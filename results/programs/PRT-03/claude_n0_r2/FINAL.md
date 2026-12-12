# Hand-set HCD fragment-intensity model

`weights.py` builds a model with one hidden layer of 62 ReLU units (W0 = 0, b = 0). No weight was fitted to anything.
Every constant comes from what is generally known about how protonated tryptic peptides fragment under HCD.

## How it works
- **Class gating.** Every hidden unit is `relu(L(x) + 50*(sum of its gate indicators - number of gates))`. The
  gates are `ion_is_y`/`ion_is_b` and `frag_charge_is_c`, so a unit fires only for its own ion class (y1+, y2+, y3+,
  b1+, b2+, b3+). Each class therefore gets its own piecewise-linear score, and the six scores add up without
  getting in each other's way. Ions that cannot exist have all-zero descriptors, so every unit is off for them.
- **Multiplicative strong bond effects.** For the big classes (y1+, b1+) the whole set of units is copied with an
  extra gate on `cside_P`, `nside_P` or `nside_D`, and the copy's output weight is (factor − 1) times the original.
  When that residue flanks the bond, the class score is multiplied exactly by the factor: ×2.5 for cleavage
  N-terminal to Pro, ×0.4 for cleavage C-terminal to Pro, ×1.5 for cleavage C-terminal to Asp. For the 2+ classes
  only the main unit and its cap are copied for the Pro effect. Weaker effects are added to the score: C-terminal
  to His, Glu, Asn, Ile, Leu or Val raises it; Gly on either side of the bond lowers it.
- **y1+ (the dominant class).** A plateau near 1 that rises a little with fragment length, because cleavage near
  the N-terminus gives strong long y ions. y1 is held to about 0.3 and y2 to about 0.55, and y(n−1) is lowered
  because b1 does not form. The score drops above m/z 1200 and drops for y fragments that carry extra internal
  basic residues. At higher precursor charge, long y fragments lose 1+ intensity (`-2*relu(r + 0.5z - 2)`), because
  the short complement cannot hold the remaining charges.
- **b1+.** About 0.4–0.5 of the y scale. b2 is enhanced, b1 is removed, and the score falls with length. It is
  raised by basic residues inside the b fragment (they keep the proton on the N-terminal piece) and slightly for
  peptides that end in Lys. Long b ions are suppressed at high precursor charge.
- **2+ and 3+ fragments.** The score uses a linearised "charge share" `a*r + b*k + c*z + d*(internal basic
  residues)`, minus a threshold. It is about zero for 2+ precursors unless the fragment is long and contains an
  extra H/K/R, and it grows with precursor charge and fragment length. Very short multiply charged fragments are
  penalised, a cap saturates each class, and y2+ is passed on to y3+ at very high charge.

## Why I expect it to work
The score is a per-spectrum cosine, so it is dominated by the largest peaks. In HCD spectra of tryptic peptides
these are mostly mid-to-long singly charged y ions, with the y ion N-terminal to proline often the base peak. Then
come b2/b3 and, for 3+ and higher precursors, doubly charged long y ions. The model ranks the ions in that order,
gives near-zero scores to ions that are almost never seen (b1, short 2+/3+ fragments, 2+ fragments of plain 2+
precursors), and models the proline and aspartate effects as factors rather than offsets. I checked it only on
synthetic peptides I built myself, using `run.py demo.py`. The spectra looked qualitatively like HCD spectra, and
`check.py` passes. I have no measured score: nothing can be scored before the hidden test.
