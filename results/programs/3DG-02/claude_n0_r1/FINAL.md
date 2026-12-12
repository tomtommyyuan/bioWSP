# Hand-set strong-boundary model

`weights.py` builds a model with one hidden layer of 30 ReLU units and no linear part (`W0 = 0`). None of the weights were fitted. `logits[0]` is always 0, so the score is just the boundary logit. The hidden units only build simple shapes from the raw inputs: step functions, AND gates, and rising curves that flatten out (capped). That keeps heavy-tailed signal sums from controlling the ranking.

## What it scores (biggest weights first)
1. **Any CTCF / RAD21 peak within ±25 kb.** A step function switches on at about one peak (density ≈ 0.015–0.02 /kb), with weight 1.0 for CTCF and 1.2 for RAD21. Strong insulation minima almost always sit on, or within a bin or two of, CTCF/cohesin sites. Most bins have no such peak (the median 25 kb density is 0).
2. **Both CTCF and cohesin nearby** (AND gate, +1). Sites where CTCF and cohesin bind together are where loop extrusion stops, so they mark the strongest boundaries. A site with only one of the two is much weaker evidence.
3. **Local signal strength**, rising with diminishing returns. The CTCF sum is scaled by 1/300 and the RAD21 sum by 1/180 (about two typical peaks each), plus a capped joint term for both. Stronger and more occupied sites stop extrusion more often.
4. **Clusters of local peaks** (small, capped bonus from 1 up to 5 peaks). Groups of several CTCF sites make stronger barriers.
5. **Wider ±100 kb context** (small, capped). Strong boundaries are concentrated in regions rich in CTCF and cohesin and dense with domains. "Not a boundary" bins have to be far from even weak minima, so they lean towards sparse, featureless regions.
6. **CTCF motif density** (weak, capped). The motif scan is independent evidence that a site can bind CTCF, but most motifs are not bound, so it gets little weight.

## Why I expect it to work
Positives are rare (about 0.25%), so AUPRC depends mostly on putting the very top of the ranking right. The model ranks bins in this order:
- strong, clustered CTCF and cohesin sites together;
- a single CTCF+RAD21 site;
- a lone CTCF or RAD21 peak;
- bins with no local peaks, ordered by how rich the wider region is.

I checked this order with `probe.py` on inputs I made up. The scores ran from −3.0 for an empty region to +1.8 for one shared site, +7.1 for a strong cluster and +10.8 for an extreme bin. That matches the loop-extrusion picture, where CTCF bound together with cohesin is the main feature of strong boundaries. Capping every term keeps a few huge signal values from outranking bins that show several kinds of evidence at once.

**Caveats:**
- The scales assume one peak is about 0.02 /kb in a 25 kb window and about 0.005 /kb in a 100 kb window. If the real units differ, the step functions will switch on at slightly different points.
- I set the weights between CTCF, RAD21 and the wider context from my knowledge of the biology. They were not tuned, and nothing has been scored against real data.
