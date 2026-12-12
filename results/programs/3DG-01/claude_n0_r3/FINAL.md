# Hand-written CTCF loop-pair model (GM12878)

`weights.py` gives a log-odds score in natural-log units. Every weight is in the `called_loop` row and the
`not_called` row is zero. There is a hidden layer of 3 ReLU units, and all three only shape the distance.
No weight was fitted to anything.

## Terms
1. **Distance (the strongest term).** Candidate pairs are spread roughly evenly in linear distance out to
   2 Mb, so the median candidate is about 1 Mb apart. Published GM12878 loops have a median of about 185 kb,
   and very few are called below about 40 kb. Per log10 unit of distance, the score is therefore piecewise
   linear and peaks at 100 kb:
   - below 100 kb it rises by +2.5,
   - from 100 to 630 kb it falls by -3.5,
   - above 630 kb it falls by -5.5,
   - below 40 kb it gets an extra -2.
   So a 1 Mb pair scores about 3.7 below a 100 kb pair with the same features.
2. **CTCF occupancy.** The weaker site matters most (0.8 per log1p unit of `occupancy_min`), and each site adds
   0.3. Strong binding at both anchors, which goes with cohesin retention, is a well-known predictor of loops.
3. **Motif strength.** 0.04 per bit on the weaker site's motif and 0.02 per bit on each site. A missing motif
   (score 0) costs a further 0.2, because a site without a motif is a weaker barrier to loop extrusion.
4. **Orientation (the convergent rule).** A left site on + and a right site on − both point into the loop.
   Each site that points inward adds +0.6 (and −0.6 if it points outward), and a convergent pair gets an extra
   +1.4. Relative to tandem pairs, convergent pairs score +2.6 and divergent pairs −1.2. This matches
   Rao et al. 2014: about 90% of loops whose two anchors each have one motif are convergent, against about 25%
   by chance, and divergent loops are almost absent. I kept the effect smaller than those ratios suggest,
   because the independent scan's best match can be the wrong motif when a peak holds several. If a motif is
   missing, its site adds nothing to the orientation term, so the pair falls between the cases above.
5. **Tied orientation.** The tie flags get weight 0.

## Why I expect it to work
AUPRC depends only on the ranking. The model puts on top the pairs that loop extrusion predicts: pairs
between about 50 and 300 kb apart, strongly bound by CTCF at both ends, with strong motifs pointing towards
each other. These are the known main drivers of HiCCUPS loop calls between CTCF sites. None of the terms
depends on the chromosome, so they should carry over to the held-out chromosomes in the same cell line.

## What the model does not capture
- Competition between nearby sites: an inner site can block a loop to an outer one.
- Each anchor's "hub" degree, meaning how many loops it takes part in.
- Exclusions specific to the caller.

None of these can be expressed with the given inputs.

`probe.py` is a small check of the score on hand-built inputs.
