# Hand-set model for strong insulation boundaries

## What it does
`score = sum_f w_f * h_f(x_f)`, where `h_f(x) ≈ log2(1 + x / c_f)`. Each `h_f` is built exactly as a
piecewise-linear function: the slope `1/c` sits in `W0`, and 4–5 ReLU hinges per feature (H = 45) sit at
`c*(2^k - 1)`. At each hinge the slope halves, so `h` matches `log2(1 + x/c)` at every knot. `c_f` is about
"one peak's worth" of the feature in its raw units. For example, 0.02/kb means one peak in the ±25 kb window,
100 means one typical CTCF peak's signal and 50 means one RAD21 peak's signal. Only the `strong_boundary`
logit carries weight, and the biases are 0 because only the ranking matters.

| evidence | weight on its log term |
|---|---|
| RAD21 signal sum, ±25 kb | 1.2 |
| CTCF signal sum, ±25 kb | 1.0 |
| CTCF and RAD21 peak density, ±25 kb | 0.8 each |
| ±100 kb CTCF/RAD21 density and signal | 0.2–0.3 |
| CTCF motif density (25 kb / 100 kb) | 0.2 / 0.1 |

## Why I expect it to work
- **Strong boundaries sit on clusters of cohesin-bound CTCF.** Loop extrusion stops at CTCF sites, and
  boundaries with several strong sites have the deepest insulation minima. Most bins have no peak within
  ±25 kb (the median is 0), so the local CTCF and RAD21 terms do most of the separating.
- **Adding logs works like multiplying.** A bin with both CTCF and RAD21 outranks a bin with a lot of only one.
  The log also stops one very large signal value from swamping everything else, and it makes the jump from
  zero peaks to one peak the biggest single step.
- **RAD21 gets the most weight.** Cohesin piles up at the CTCF sites that actually block extrusion, so how much
  RAD21 is present should track boundary strength better than CTCF binding alone.
- **The ±100 kb context gets a small positive weight.** The negatives are bins with average or weaker
  insulation that are far from any minimum, so they are mostly long domain interiors and sparse, inactive
  regions. A neighbourhood rich in CTCF and cohesin is mildly in favour of a boundary. The weight stays small
  because the 100 kb window contains the 25 kb window, and a crowded region spreads its insulation across many
  shallower minima.
- **The sequence motif counts for little.** Most motif matches are never bound, so it gets a small weight.

I checked by hand that the model ranks made-up cases in a sensible order. From lowest to highest score: an
empty desert, a median bin, motif only, one weak CTCF peak, one CTCF+RAD21 peak, a cluster of three, and a
large cluster (scores 0 → 16, see `probe.py`). I fitted nothing to data and saw no data.
