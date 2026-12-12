# Hand-written CTCF loop-pair model (GM12878)

`weights.py` builds a small model with one hidden layer (H = 6). I set every weight by hand; nothing was fitted.
All the evidence goes into `logits[1]`, and `logits[0]` is 0. The score is meant to be read as an approximate
log-odds that the pair is a published loop. Each term below adds to it.

1. **Distance prior (5 ReLU hinges on log10 distance).** This is a piecewise-linear curve. It peaks at about
   100 kb and is about 2 lower at 20 kb, about 1.4 lower at 400 kb, about 3.9 lower at 1 Mb and about 6.7 lower
   at 2 Mb. Where it comes from: published loop sizes cluster at roughly 100–300 kb on a log scale. Meanwhile the
   number of candidate pairs in each log-distance bin grows roughly in proportion to the distance. Their ratio
   falls steeply at long range, and that ratio is what matters for ranking. Most candidates are far apart
   (median about 900 kb), so this term separates the most pairs. The short-range drop reflects how hard it is to
   call loops close to the diagonal.
2. **Occupancy.** Weight +1.0 per log1p(fold enrichment) at each site, plus +0.5 on the weaker site. Loop
   anchors are the strongest CTCF/cohesin sites. Because a pair needs both anchors, the per-site terms add up
   (log of a product), and the weaker site gets extra weight.
3. **Motif presence and strength.** +0.04 per bit for each site and for the minimum. A site with no motif match
   gets −0.8. Peaks without a motif are usually weaker or indirect binding, and they give no orientation.
4. **The convergent-orientation rule.** The terms are 0.35·(orient_left − orient_right) + 1.7·convergent. This
   puts convergent pairs about 2.4 above tandem pairs, and divergent pairs 0.7 below tandem. Pairs where one
   motif is missing land in between, depending on which way the remaining motif points. A gated hidden unit,
   relu(40·(convergent − 1) + bits_min − 10), adds another 0.08 per bit for convergent pairs whose weaker motif
   is above 10 bits. This is because the orientation of a strong motif is more reliable than that of a match
   near the threshold. Pairs whose best score was reached on both strands (a tie) get a small penalty (−0.2 per
   site), because their orientation is undetermined.
5. **Bias.** Set so that a pair with median features, tandem orientation and 100 kb spacing scores about −4.5.
   Only extreme pairs score above 0: strongly occupied, convergent and at a favourable distance. That keeps the
   predicted-call share small, in line with the 0.17% base rate. The bias does not affect AUPRC.

## Why I expect it to work
The biology behind loop extrusion predicts what is enriched among called loops: two strongly bound CTCF sites,
motifs pointing towards each other (most Hi-C loops with motifs at both anchors are convergent), and spacing in
the tens to hundreds of kilobases. Because the test chromosomes come from the same cell line, these rules
should carry over. The magnitudes are my estimates, not fitted values. There was no feedback, so I could not
verify them; the only check was `probe.py`, which prints the scores of hand-built example pairs to confirm the
terms behave as described. The checker (`python3 check.py`) passes.
