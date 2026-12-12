# Final model: hand-set Gaussian naive-Bayes on 13 CyTOF markers

## What the model does
- Every one of the 23 populations has a hand-written **prototype**: an expected `asinh(v/5)` level for each marker, plus
  a spread (sd). Unlisted markers default to "negative" (0.3, sd 0.6). The prototypes are in `PROTO` in `weights.py`.
  Examples: T cells are CD45-very-high, CD3+, CD4+ or CD8+, and the naive/mature split is CD45RA; B cells are
  CD19+, with CD34 (Pre-B I), CD20 and CD38 level separating the stages; plasma cells are CD38-very-high, CD20-,
  CD19 dim; monocytes are CD33-high, CD4-dim, split by CD11b level; pDC are CD123-high, CD45RA+, CD4 dim;
  progenitors are CD34+, CD45 dim, split by CD38, CD90, CD45RA and CD123; erythroblasts and megakaryocytes are
  CD45-negative.
- The score for a class is the Gaussian log-likelihood summed over markers, with a class-specific sd:
  `sum_m -(x_m-mu_cm)^2/(2 s_cm^2) - log s_cm`. To this I add `0.3 * log(class frequency)`, using the published
  test-set counts, and a few hand-set offsets (`BIAS`).
- This maps exactly onto the required architecture. The parts that are linear in x go into `W0`/`b`. The `x_m^2`
  term, which is weighted per class by `1/s_cm^2`, is computed by the hidden layer: 4 ReLU knots per marker
  (H = 52) build a piecewise-linear interpolant of `x^2` on the points -0.8, 0.5, 1.75, 3.0, 4.25, 5.6.
  `W2` gives each class its `-1/(2 s^2)` weight. All the numbers come from the prototype table by these closed-form
  rules. Nothing is fitted.

## Why I expect it to work
The manual gates are boxes drawn on these same marker levels. So a per-class prototype with per-class tolerance
works like a soft version of a gate. Classes defined by clearly positive or negative markers are separated almost
perfectly: T-cell subsets, CD11bhi monocytes and CD38lo B cells all have F1 > 0.93.

## How the prototypes were revised (dev evaluations used: 8 of 10)
I started from textbook phenotypes. Then I used the dev confusion matrices to correct the intensity levels by hand:
- CD38 runs higher than I assumed, and CD11b lower.
- Myelocytes are CD45/CD33-dim.
- With CMP given the higher CD123, CMP and MEP were swapped every time, so I flipped the CD123 order.
- One evaluation (#3) was a deliberate probe. I temporarily turned the poorly-scored classes into
  "erythroblast + one elevated marker" prototypes, to find which marker separates megakaryocytes from erythroblasts.
  Answer: almost none. Both are strongly CD45-negative. Erythroblasts are only slightly more CD38+, and
  megakaryocytes slightly more CD33+.

| eval | change | macro-F1 | accuracy |
|---|---|---|---|
| 1 | textbook prototypes | 0.468 | 0.774 |
| 2 | CD38 up, CD11b down, myelocyte CD45 down | 0.550 | 0.836 |
| 3 | probe experiment (not a candidate model) | 0.517 | 0.778 |
| 4 | progenitor fix (CD123 swap, dimmer CD34), Ery/Mk from probe, B-cell levels | 0.665 | 0.861 |
| 5 | Pre-B II/plasma CD38, HSC/MPP, GMP | 0.674 | 0.865 |
| 6 | mid/lo B CD38 boundary, pDC sd | 0.681 | 0.869 |
| 7 | GMP reverted, Immature B / MEP offsets | 0.688 | 0.873 |
| 8 | **final**: mid/lo B CD38 boundary again | **0.693** | **0.874** |

Final per-class dev F1:
- Near perfect: T subsets ~0.99–1.0, CD11bhi monocytes 0.99, CD38lo B 0.94, NK 0.89.
- Good to moderate: CD11b-/mid monocytes 0.86/0.83, Pre-B I 0.82, CMP 0.79, Pre-B II 0.75, plasma 0.74, erythroblasts 0.75.
- Weak: MEP 0.65, pDC 0.64, myelocytes 0.61, CD38mid B 0.58, HSC 0.47.
- Poor: megakaryocytes 0.27, MPP 0.18, immature B 0.16, GMP 0.07.

## Known weaknesses
- **Megakaryocytes vs erythroblasts.** The 13 markers carry almost no signal here; the gates must rely on markers
  not in this panel. The model sends about a fifth of the CD45-negative cells to Megakaryocyte. That is close to the
  split that maximises the summed F1 of the two classes when they can't be told apart.
- **GMP and immature B.** In these data, most GMP cells look NK-like and most immature B cells look myelocyte-like.
  Covering them would cost far more false positives than it gains, so they get small negative offsets.
- **Some NK cells look like pDC.** About 30 NK cells are predicted pDC, apparently because they really are
  CD123/CD4-positive.
- **Overfitting.** The offsets and the small-class settings were chosen by looking at dev confusion matrices,
  so expect the test macro-F1 to come out a little below the dev 0.693.

Files: `weights.py` (final model) and `test_protos.py` (checks that each prototype classifies as its own class;
runs with `python3 run.py test_protos.py`). `proto_block.txt` is an unused placeholder left by mistake; it can be deleted.
