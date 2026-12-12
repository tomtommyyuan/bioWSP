# Final model: hand-set gated ReLU model of HCD fragment intensities

`weights.py` (sha256 a9e2a163ae5c) has a hidden layer with H = 12 units, and W0 = 0. No weight was fitted. Every number
was set by hand from known HCD fragmentation behaviour. I then changed a few of them by hand, one dev evaluation at a
time (log below).

## How it works
Each hidden unit is **gated** to one ion family. Its input gets a large offset, M·(sum of the required one-hot
descriptors − their count) with M = 100, so the unit is silent unless the ion is, for example, a y ion with fragment
charge 1. Inside the gate the unit adds up a score:

- **Singly charged y ions** (the main family): the score rises 0.10 per residue up to y6 and stays flat after it.
  Gated hinge units bend this profile. One makes y1 slightly weaker. Another makes y ions fade above 0.7 of the
  peptide length, with slope −2.5 per unit of relative length, because the complementary b1/b2 cleavages are poor.
  y ions get a bit stronger when the C-terminus is R, and weaker when the rest of the peptide holds R/H/K (that rest
  keeps the proton).
  For precursors of charge 3+ and above, a pair of units, relu(x + 10·(z−3)) − relu(10·(z−3)), applies a penalty
  that grows with fragment m/z. This shifts heavy y ions from 1+ to 2+.
- **Residue effects at the cleaved bond**, shared by all families with a different scale for each:
  - cleavage N-terminal to proline (cside_P): +0.9, the strongest effect;
  - C-terminal to Asp: +0.3;
  - C-terminal to I/V/L and His: small positive effects;
  - C-terminal to Pro: −0.35;
  - C-terminal to Gly or K/R: small negative effects.
- **Doubly and triply charged y ions** need a long fragment and a high precursor charge. Their score is linear in
  relative fragment length and precursor charge, with a bonus for extra basic residues in the fragment.
- **b ions:**
  - b2 and b3 are the strongest, and the score falls with length and faster past half the peptide.
  - b1 is suppressed.
  - The score goes up when the fragment holds R/H/K.
  - Doubly charged b ions are allowed only for long fragments at high precursor charge.
- Outputs below 0 are clipped, so most impossible or unlikely ions are predicted to be exactly 0.

I expect it to work because cosine within a spectrum is dominated by the few strongest peaks. In tryptic HCD spectra
these are mid-length singly charged y ions, especially those formed N-terminal to proline. The model ranks these
highest and keeps b ions and multiply charged ions at secondary levels.

## Dev results (mean / median spectrum cosine, all 10 evaluations used)
| # | change | mean | median |
|---|---|---|---|
| 1 | first hand-set model (y plateau after y5) | 0.6562 | 0.6858 |
| 2 | y plateau after y8, weaker y1 | 0.6336 | 0.6625 |
| 3 | plateau after y4 with a slow decline | 0.6500 | 0.6768 |
| 4 | residue effects ×1.5 | 0.6537 | 0.6815 |
| 5 | b ions ×0.6 | 0.6501 | 0.6801 |
| 6 | b ions ×1.3 | 0.6540 | 0.6837 |
| 7 | long-y fade from rel. length 0.70, slope −2.5 (was 0.75, −1.5) | 0.6618 | 0.6893 |
| 8 | fade from 0.60, slope −3.0 | 0.6434 | 0.6620 |
| 9 | weaker y++ at 2+ precursors | 0.6610 | 0.6891 |
| 10 | run 7 settings plus plateau after y6: **final** | **0.6622** | **0.6910** |

The final model has 9.0% of its predictions below zero. Changes that didn't help were reverted. The scores from run 7
onwards differ only by about 0.001, so the last step is within noise. The fixed-value baseline on the training
spectra is 0.392.
