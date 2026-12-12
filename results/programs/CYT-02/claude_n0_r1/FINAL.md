# Final model: a hand-written naive-Bayes classifier with robust tails

## What it does
- For each of the 23 populations I typed in an expected level (on the asinh(v/5) scale) for each of the
  13 markers (`PROTO` in `weights.py`), plus a spread (`SPREAD`). By default the spread is 0.6 for
  negative markers and 0.9 for positive ones, and wider where I'm less sure or the population varies a lot.
- Each marker's log-likelihood is a Gaussian with an outlier floor:
  `log(exp(-(x-mu)^2/2s^2) + e^-5) - log s`. That caps how much any one marker can count against a class
  at about 5 log units, so a single odd or spilled-over channel can't override the other markers.
- Class score = sum of the per-marker log-likelihoods + 0.5 · log(class frequency). I used half the prior
  as a compromise for macro-F1: enough to help the large classes' precision without wiping out the small
  progenitor classes.
- How this fits the required architecture: each per-marker curve depends on one input only, so it can be
  written exactly as a piecewise-linear function on fixed knots. The hidden layer has 63 units of the form
  `relu(x_m − knot)`: 5 knots (0.5, 1.25, 2, 3, 4) for 11 markers and 4 knots for CD90 and CD3. `W2`
  holds the slope changes at each knot, `W0` the slope left of the first knot, and `b` the intercepts
  plus the prior. Every number is either a typed constant or comes from this fixed interpolation rule.
  Nothing was fitted.

## Main phenotypes encoded
- **Stem and progenitor cells** (CD34+, CD45 dim, lineage−):
  - HSC: CD38−, CD90+
  - MPP: CD38−, CD90−
  - CMP: CD38+, CD45RA−, CD123 mid
  - GMP: CD38+, CD45RA+, CD123+, CD33+
  - MEP: CD38+, CD45RA−, CD123−
- **B lineage** (CD19+):
  - Pre-B I: CD34+, CD38 high
  - Pre-B II: CD34−, CD20−, CD38 high
  - Immature B: CD20 mid, CD38 high
  - Mature B, CD38 mid and CD38 low: CD20 high, told apart by CD38 level
  - Plasma cells: brightest CD38, CD19 low, CD20−, CD45 lower
- **T cells** (CD3+): CD4 vs CD8 splits the lineage. Naive cells are CD45RA+ (with slightly higher
  CD38); mature cells are CD45RA low.
- **NK cells**: CD3−, CD45RA+, CD38+, CD11b variable, CD8 dim.
- **pDC**: CD123 very high, CD45RA+, CD4+, CD38+.
- **Myeloid**:
  - Monocytes: CD33 high, CD4 dim, CD45 high. The three monocyte classes differ only in CD11b
    (low / about 2.3 / about 3.8).
  - Myelocytes: CD33 mid, CD11b+, CD45 lower, CD4−.
- **Erythroblasts**: CD45 negative, all other markers negative.
- **Megakaryocytes**: CD45 dim, all other markers negative.

## Why I expect it to work, and where it may fail
The labels come from hand-drawn gates on these same kinds of protein levels. Most populations are
defined by a few markers being clearly on or off (CD3/CD4/CD8, CD19/CD20, CD34, CD33/CD11b, CD123,
CD45), and summing robust per-marker evidence handles exactly that.

Checks I ran: `check.py` passes, and every prototype is classified as its own class. On cells I simulated
from my own prototypes (noise sd 0.5), macro-F1 was 0.97. That only shows the piecewise-linear encoding
is right. It says nothing about real data.

The biggest risks are classes where I had to guess the gate boundaries or the true levels:
- **Erythroblast vs Megakaryocyte.** The markers that really define these (CD235, CD61) aren't in the
  panel, so I separate them only by assuming megakaryocyte events are CD45-dim and erythroblasts are
  CD45-negative.
- **Naive vs mature T cells** (CD45RA cut-off).
- **The three monocyte classes and the two mature B classes** (cut-offs on CD11b and CD38).
- **CMP vs MEP** (CD123 and CD33 levels).

Mistakes in these cut-offs will mostly cause confusion between neighbouring classes rather than between
lineages.

`selftest.py` is the sanity check described above. It isn't needed to use the model.
