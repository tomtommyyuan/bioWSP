# Hand-written CTCF loop-pair model

`weights.py` holds a small model whose weights were all set by hand: a linear part plus 6 ReLU hidden units.
All weights sit on the `called_loop` logit and the `not_called` row is zero, so the score is the log-odds of
being called. Nothing was fitted to data.

## What it encodes (loop extrusion / convergent CTCF rule)
- **Occupancy**: cohesin is stopped mainly at strongly bound CTCF sites, and both anchors have to hold it.
  The weight is +1.0 per log1p unit on `occupancy_min` (the weaker site limits the loop) and +0.4 on each site.
- **Motif strength**: +0.06 per bit on `motif_bits_min` and +0.02 per bit on each site. Strong motifs mean
  direct, stable CTCF binding. A hidden unit adds +0.1 per bit above 12 for convergent pairs, because the
  orientation call is more reliable when both motifs are strong.
- **Orientation**: in Rao et al. 2014, about 90% of loops with motifs at both anchors were convergent, against
  about 25% expected by chance, and divergent loops were almost absent. The model gives, relative to tandem:
  convergent +2.5, divergent -1.5 (linear terms plus a hidden unit). These are deliberately smaller than the
  published odds, because the best match in a peak is not always the motif that does the work.
  If a strand is tied, a hidden unit takes back most of the convergent bonus.
- **Missing motif**: the orientation is unknown, so the pair counts as a mix of all orientations. That pulls
  it up relative to tandem, while the likely weak or indirect binding pulls it down. The net effect is a small
  flag weight (+0.3) on top of the lost motif-bits term. As a result, a pair with one motif missing ranks
  below convergent pairs and close to tandem ones.
- **Distance**: the number of candidate pairs grows roughly in proportion to distance, while called loops
  cluster around 100–300 kb (median about 200 kb) and become rare beyond 1 Mb. So P(called | d) is flat from
  about 50 to 100 kb and then falls steeply. This is modelled with hinges: slope -3 per log10 unit beyond
  100 kb, -5.5 beyond about 316 kb, and a mild penalty below 50 kb, where calls close to the diagonal are
  harder to make.
- **Bias** is -14, so only the strongest convergent pairs at short range get a positive score. The bias does
  not change the ranking, so it has no effect on AUPRC.

## Why I expect it to work
Distance, occupancy of both anchors and convergent motif orientation are the three strongest known
predictors of CTCF loop anchoring in GM12878. They are combined here roughly additively in log-odds, which is
a reasonable description of how they act. None of these weights depends on the chromosome, so the model
should carry over to the held-out chromosomes.

## How it was checked
`python3 check.py` passes. I also scored a few hand-built example pairs with `probe.py`, a helper script
left in the folder. The example scores were with the bias at -13; the final -14 lowers every score by 1:
- A strong convergent pair at 150 kb scores about +2.4.
- A strong divergent pair at 150 kb scores about -2.4.
- A typical tandem pair at 930 kb scores about -7.0.

There was no real data in this setting, so I have no estimate of the actual AUPRC.
