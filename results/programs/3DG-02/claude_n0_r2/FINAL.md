# Hand-set strong-boundary scorer

`weights.py` builds a model with one hidden layer of 31 ReLU units. `logits[0]` is always 0, so the
score is `logits[1]`. Every weight is a constant I chose; nothing was fitted. The score adds up the
following evidence, all in the raw input units:

| term | form | weight |
|---|---|---|
| any CTCF peak within 25 kb | min(density/0.02, 1) (0.02/kb ≈ one peak) | 1.0 |
| any RAD21 peak within 25 kb | min(density/0.02, 1) | 1.2 |
| local CTCF signal | f(sum/150) | 0.8 |
| local RAD21 signal | f(sum/90) | 1.0 |
| several CTCF sites close together | f(CTCF peak count) | 0.3 |
| CTCF and RAD21 at the same place | min(CTCF count, RAD21 count) | 0.5 |
| peaks in the wider 100 kb window | f() of the four 100 kb inputs | 0.25 / 0.25 / 0.1 / 0.1 |
| CTCF sequence motif | min(25 kb count, 1)·0.3 + f(25 kb)·0.1 + f(100 kb)·0.05 | small |

`f(u)` grows like a logarithm, using ReLU bends: its slope is 1 up to u = 1, then 0.5, then 0.25
after 3, then 0.1 after 6. So the first strong peak counts most, and one huge outlier cannot swamp
the other terms. The "minimum of two counts" is `Cd − relu(Cd − Rd)`. The unit sizes come from
the training medians in TASK.md: about 2 peaks and 300 CTCF / 180 RAD21 signal per 100 kb-radius
window, which puts a typical peak at about 150 CTCF or 90 RAD21 units.

## Why I expect it to work
- Strong insulation boundaries are mostly places where cohesin, pushed along by loop extrusion, is
  stopped by CTCF bound at that spot. So whether a CTCF peak *and* a RAD21 peak sit within 25 kb
  is the strongest single signal. The negatives are bins inside domains that insulate no better
  than average, and most of them have no peak nearby (the training median of every 25 kb input
  is 0).
- How strong the boundary is tracks how strongly CTCF and cohesin are bound, and how many sites
  are packed together. That is why signal strength, the number of peaks and the co-occupancy term
  push the score up within the group of bins that have a peak.
- Boundaries are more common in gene-dense regions rich in CTCF, so the 100 kb terms add a small
  push. They are kept weak because local insulation is what decides the label.
- A motif with no measured binding is weak evidence, so the motif terms get small weights.
- Only the ranking counts for AUPRC. The score rises with every input and its terms have a
  sensible order of importance, so it should rank bins with strong, cohesin-bound, clustered CTCF
  sites ahead of empty domain interiors.

## Checks
- `python3 check.py` passes.
- `probe.py` scores hand-made bins in the expected order: empty bin 0, background only 0.35,
  one weak CTCF peak 1.6, one typical CTCF+RAD21 pair 4.8, two strong pairs with a motif 8.1, a
  dense cluster 10.6.
