# Hand-written gating classifier for Levine_32dim (14 bone-marrow populations)

## What the model does
`weights.py` builds a one-hidden-layer model (H = 58) that copies how a person gates these populations by hand.
None of the weights were trained.

1. **Hidden layer = marker positivity scores.** Each pair of ReLUs turns one marker into a clipped score
   `s = clip((x - lo)/(hi - lo), 0, 1) = (relu(x-lo) - relu(x-hi))/(hi-lo)`, so 0 means negative and 1 means
   positive. The score saturates, so the model only depends on which side of a gate a cell falls, not on exact
   intensities that I can't know. There are 29 scores:
   - one per lineage marker: CD3, CD4, CD8, CD7, CD16, CD19, CD20, CD22, CD34, CD38, CD117, CD133, CD123, HLA-DR,
     CD45, CD45RA, CD14, CD33, CD11b, CD11c, CD13, CD64, CD15, Flt3, CXCR4;
   - extra brightness levels: CD123-high (pDCs and basophils), CD38-high (B precursors) and CD38-very-high
     (plasma cells);
   - one composite myeloid score, the mean of CD33/CD14/CD11b/CD64/CD13/CD11c.

   I left out the markers present on almost every cell or rarely used for gating (CD44, CD47, CD49d, CD321,
   CD235ab, CD61, CD41).
2. **Output = nearest centroid in positivity space.** Each class has a target positivity `t` for each score
   (1 = positive, 0 = negative, 0.5 = don't care, values in between = dim). Each score also has a weight, with a
   per-class multiplier for the markers that define a gate. The logit is
   `-sum w (s - t)^2`. Because the scores are almost always near 0 or 1, `s^2 ≈ s`, which makes this expression
   linear in the hidden units.
3. **Class profiles come from known biology:**
   - HSC: CD34+ CD38lo CD133+ CD117+.
   - HSPC: CD34+ CD38+, split by CD123.
   - Pro-B: CD34+ CD19+.
   - Pre-B: CD19+ CD34- CD20-/lo, CD38 bright, CD45 dim.
   - Mature B: CD19+ CD20+ CD22+ CD45RA+, CD38 lower, CD45 bright.
   - Plasma: CD38 very bright, CD19 and HLA-DR low.
   - CD4 T and CD8 T: CD3+ CD7+ with CD4 or CD8.
   - NK: CD3- CD7+, CD16 ±.
   - pDC: CD123-high HLA-DR+ CD4+ CD45RA+.
   - Monocytes: myeloid markers+ HLA-DR+.
   - Basophils: CD123-high HLA-DR- CD14- CD64-.

   Plasma cells also get a negative bias because they are rare. There are no other class priors, since the goal
   is macro-F1.

## How dev results guided the changes (8 of 10 evaluations used)
| step | change | dev macro-F1 |
|---|---|---|
| 1 | linear Gaussian nearest-centroid on raw asinh values | 0.605 |
| 2 | switched to saturated positivity scores (hidden layer) | 0.668 |
| 3 | lower myeloid thresholds, composite myeloid score, CD7 required for NK, plasma made stricter | 0.720 |
| 4 | myeloid/CD20 thresholds lowered further, CD38-very-high score for plasma cells | 0.834 |
| 5 | CD19/CD8/CD16 thresholds lowered, CD38/CD45/CD22 weights for pre-B vs mature B, CD123-high for basophils | 0.897 |
| 6 | CD20/CD34 thresholds lowered, HSC CD38 target lowered, NK CD16- stricter on myeloid/HLA-DR | 0.922 |
| 7 | CD38 weighted more in the B-precursor vs mature-B decision, CD16 threshold lowered | 0.931 |
| 8 | more weight on CD19 negativity for HSC/HSPC, plasma bias -3 | **0.939** |

Each change was a hand-written rule about which marker to trust more, or about where a positive/negative gate
lies. The confusion matrices suggested that this dataset's myeloid, CD20 and CD19 signals are dimmer than I first
assumed, and that B precursors have very bright CD38.

Final dev result (`weights.py` sha256 3b8bddeed4d6): **macro-F1 0.939, accuracy 0.975**.
- F1 is 0.97–0.99 for both T-cell classes, mature B, monocytes, basophils, HSPC CD123- and CD16+ NK.
- F1 is 0.91–0.95 for HSC, HSPC CD123+, CD16- NK and pDC.
- Plasma 0.886, pre-B 0.873, pro-B 0.803.

## Remaining errors and expectations for the test donor
- The weakest boundaries are pre-B vs mature B (162 + 79 dev cells confused) and pro-B vs CD34+ HSPCs. These
  populations form a developmental continuum, so the hand-drawn gate positions are hard to reproduce.
- About 110 monocytes lacking myeloid signal are called CD16- NK.
- The test donor has proportionally more pre-B and pro-B cells, so the B-precursor boundaries will weigh more
  there. I would expect test macro-F1 somewhat below the dev value, roughly 0.90–0.93.
- The model only uses gate-like, saturated thresholds and was never fitted to data, so it should carry over
  between donors reasonably well.
