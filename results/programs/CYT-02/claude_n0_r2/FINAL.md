# Hand-written classifier for Levine_13dim (23 populations)

## What the model does
It treats each population as an independent Gaussian on each marker (diagonal QDA), with every number set by hand:

- **Prototypes** (`PROTO` in `weights.py`): for each population, the expected `asinh(v/5)` level of each of the 13
  markers. Negative is about 0.2, dim about 1.5–2, positive about 3–3.5, bright about 4.5–5. These come from the
  standard gating scheme for this marrow (Bendall 2011 / Levine 2015):
  - HSC is CD34+ CD38lo CD90+ CD45RA−. MPP is the same but CD90−.
  - CMP is CD34+ CD38+ CD123mid CD45RA−. GMP is CD34+ CD38+ CD123+ CD45RA+. MEP is CD34+ CD38+ CD123− CD45RA−.
  - Pre-B I is CD34+ CD19+ CD20− CD38hi. Pre-B II is the same but CD34−.
  - Immature B is CD20 intermediate and CD38+. The two mature B classes are CD20+ and split on CD38 (mid vs low).
  - Plasma cells are CD38 very bright, CD45 dim, CD19 dim/variable and CD20−.
  - T cells are CD3+, then CD4+ or CD8+. Naive cells are CD45RA+ with more CD38, mature cells CD45RA−.
  - NK cells are CD3− CD45RA+ CD38+ CD11b+, with CD8 dim on some.
  - pDCs are CD123 bright, CD45RA+ and CD4 dim.
  - Monocytes are CD33 bright and CD4 dim, then split by CD11b (− / mid / hi). Myelocytes are CD33mid CD11b+ CD45
    moderate.
  - Erythroblasts are CD45 low/negative and negative for everything else. Megakaryocytes are guessed to be CD45 dim
    with low, broad background on many channels (big, sticky cells).
- **Spreads**: the standard deviation grows with the level (0.45 + 0.08·μ). Populations I'm less sure of
  (megakaryocyte, erythroblast, myelocyte, plasma, NK) get wider spreads, and a few known-variable class/marker pairs
  have their own spreads, e.g. CD45RA on mature CD8 (it includes TEMRA cells) and CD8 on NK.
- **Prior**: 0.5 × log of the class frequencies given in TASK.md. This is half the Bayes prior because macro-F1 rewards
  rare classes more than accuracy does.

The Gaussian log-likelihood is linear in `x_m` plus a class-specific multiple of `x_m²`. `x_m²` is the same for every
class, so the hidden layer computes it once per marker: a piecewise-linear interpolant with 4 ReLU hinges per marker
(at 0.75, 2, 3.25 and 4.5), so H = 52. The linear part of the interpolant is folded into `W0`/`b`. Nothing is fitted.
Every weight follows in closed form from the prototypes, spreads and counts.

## Why I expect it to work
The labels come from hand-drawn gates on these same markers, and most gates are a high/low decision on one or two
markers that the prototypes encode directly (CD3, CD19/CD20, CD34, CD33, CD123, CD38, CD45RA). QDA with per-class
spreads can represent both "one marker decides" and "split this axis into lo/mid/hi" (CD38 for B cells, CD11b for
monocytes).

## Checks and known risks
`python3 check.py` passes. `selftest.py` confirms that every prototype is classified as its own class. On synthetic
cells sampled from my own prototypes it gets macro-F1 0.88. That only shows the network computes the intended rule;
it says nothing about accuracy on real cells.

The main risks:
- **Megakaryocyte vs erythroblast**: their defining markers (CD61, CD235) are not in this panel, so the megakaryocyte
  prototype is a guess.
- **Absolute marker levels**: the levels are calibrated only from the pooled percentiles in TASK.md.
- **Classes split on a continuous axis**: CD38mid B and CD11bmid monocytes will be confused with their neighbours.
