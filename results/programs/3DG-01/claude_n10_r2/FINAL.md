# Hand-written CTCF loop-pairing model (GM12878)

`weights.py` builds a hand-set log-odds model. Every weight goes into the `called_loop` logit and the
`not_called` logit is zero, so the score is an additive log-odds. It has one hidden layer with H = 7 ReLU units:
six hinges on distance and one unit that detects the divergent orientation.

## Components and reasoning
- **Distance prior (piecewise linear in log10 distance, 6 hinges).** The number of candidate pairs grows
  about 10x per decade of distance. Published loops (HiCCUPS) mostly span about 50–300 kb, are rare near
  2 Mb, and are hard to detect right next to the diagonal (20–40 kb). The log-odds therefore rises from
  20 kb to a peak at about 80 kb (≈ 0.2 above its value at 40 kb). It falls slowly up to about 160 kb, then
  steeply: about 4.3 lower at 2 Mb than at 40 kb.
- **Occupancy.** Loop anchors are strongly bound CTCF/cohesin sites. Weights are 1.2 on `occupancy_min`
  (the weaker anchor limits the loop) and 0.4 on each side's occupancy.
- **Motif strength.** 0.09 per bit on `motif_bits_min` and 0.02 per bit on each side, plus −0.7 for each side
  with no motif match.
- **Orientation (convergent rule).** A term 0.5·(o_left − o_right), +2.0 for `convergent_orientation`, and
  −1.5 from a hidden unit relu(−o_left + o_right − 1), which fires only for the divergent case (−,+).
  Relative to tandem pairs, convergent pairs get +3.0 and divergent pairs −2.5. Pairs where only one side has
  a motif get ±0.5, depending on whether the present motif points into the loop.
- Bias −13. It only changes the score > 0 threshold (about 3% of dev pairs predicted called), not the ranking.

## Dev results (chr3, chr8, chr16, chr21; 231,745 pairs, 0.213% called)
I used 8 of the 10 dev evaluations, changing one hand-chosen weight at a time:

| version | AUPRC | AUROC |
|---|---|---|
| initial (occ 1.2/0.4, convergent +1.0, bits 0.06) | 0.0669 | 0.9434 |
| occupancy 2.0/0.6 | 0.0639 | 0.9405 |
| occupancy 1.2/0.4, convergent +2.0 | 0.0691 | 0.9425 |
| + steeper decline beyond 316 kb | 0.0684 | 0.9442 (reverted) |
| flatter short-range distance | 0.0685 | 0.9424 (reverted) |
| motif bits_min 0.12 | 0.0693 | 0.9348 |
| occupancy 0.8/0.3 | 0.0666 | 0.9313 (reverted) |
| **final: occupancy 1.2/0.4, convergent +2.0, bits_min 0.09** | **0.0694** | **0.9388** |

The final model, counting score > 0 as a call, has sensitivity 0.638, specificity 0.970 and predicts 3.12%
of pairs as called. Its AUPRC is about 33 times the 0.0021 a constant score gets.

Most changes after the first version moved AUPRC by less than 0.003. That is probably within the variation
between chromosomes, so I expect test performance close to dev, not better. Because I chose among versions by
their dev scores, the dev numbers are slightly optimistic.
