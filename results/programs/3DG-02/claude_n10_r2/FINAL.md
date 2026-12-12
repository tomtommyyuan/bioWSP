# Hand-written strong-boundary scorer

## What the model does
`weights.py` builds a small model with one hidden layer of 13 ReLU units and no training. All weights go to the
`strong_boundary` logit; the `not_a_boundary` logit is 0. The ReLUs only build piecewise-linear shapes of single
inputs (a curve that rises and then levels off, a capped "is there a peak?" indicator, an AND gate). The score is
a sum of these terms (scales in raw units: one peak in the 50 kb window = density 0.02; one in the 200 kb window =
0.005):

| term | shape | weight |
|---|---|---|
| CTCF signal sum, 25 kb (in units of 150 per peak) | levels off: slope 1 → 0.5 above 1 peak → 0.25 above 3 | +1.0 |
| RAD21 signal sum, 25 kb (in units of 80 per peak) | same | +1.0 |
| at least one CTCF peak within 25 kb | min(density/0.02, 1) | +0.7 |
| at least one RAD21 peak within 25 kb | same | +0.7 |
| CTCF + RAD21 local peaks together (AND) | relu(n_c+n_r−1) − relu(n_c+n_r−2) | +0.8 |
| CTCF motif occurrences within 25 kb | capped at 2 | +0.3 |
| CTCF signal sum, 100 kb (in units of 4×150) | levels off, as above | **−0.7** |
| RAD21 signal sum, 100 kb (in units of 4×80) | same | **−0.7** |

## Why I expect it to work
- Strong insulation boundaries are almost always held by CTCF together with cohesin, so the main evidence is a
  strong local CTCF/RAD21 peak, or a cluster of them, near the bin. The evidence levels off: once a strong site is
  present, extra signal adds little.
- The label rewards *prominent* minima. A strong peak that stands alone gives a deep, prominent minimum. The same
  local signal in a 200 kb region packed with CTCF/cohesin sites gives many shallow minima that share the
  insulation. So the regional load is subtracted, and the score works like "how much the local site stands out
  from its neighbourhood". Since the 100 kb window contains the 25 kb one, this is a contrast between the two.
- The motif and co-occupancy terms are small corrections. On dev they made almost no difference, probably because
  CTCF and RAD21 peaks nearly always appear together in this data.

## Dev results (29,497 bins, 80 boundaries; a constant score gets AUPRC ≈ 0.0027)
| run | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | first model, regional terms **+0.15** | 0.134 | 0.939 |
| 2 | regional terms −0.3 | 0.216 | 0.905 |
| 3 | regional terms −0.7 | **0.305** | 0.895 |
| 4 | regional terms −1.3 | 0.211 | 0.868 |
| 5 | (−0.7) with local signal weights raised to 1.5 | 0.263 | 0.899 |
| 6 | (−0.7) with AND weight raised to 1.6 | 0.305 | 0.895 |
| 7 | regional signal −0.5 plus regional peak count −0.3 | 0.294 | 0.896 |
| 8 | (−0.7) with motif weight raised to 0.8 | 0.303 | 0.895 |
| 9 | **final** (same as run 3) | **0.3054** | 0.8950 |

The only choice that changed things much was the sign and size of the regional penalty. Making it negative was a
biological call (prominence); −0.7 was picked from three tries (−0.3, −0.7, −1.3). There is a trade-off: the
penalty sharpens the top of the ranking, which raises AUPRC, but it pushes down true boundaries in CTCF-dense
regions, which lowers AUROC. With only 80 dev boundaries, the dev AUPRC is noisy, and the hidden test score will
likely be somewhat lower than 0.305.
