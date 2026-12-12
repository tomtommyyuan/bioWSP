# Final model: hand-set log-odds score for CTCF site pairs called as GM12878 loops

The weights are in `weights.py`. All the evidence goes into `logits[1]` and `logits[0]` stays 0, so the score is a hand-written log-odds sum:

score = f(log10 distance) + 1.8·occ_min + 0.4·(occ_left + occ_right) + 0.08·motif_bits_min
        + 0.8·(orientation_left − orientation_right) + 2.0·convergent − 27

## Why each term
- **Distance, f(L).** This is piecewise linear, built from 3 ReLU hidden units on L = log10(distance).
  - Below about 63 kb it rises with slope +2, because Hi-C loop calling has little power to separate very short loops from the diagonal.
  - It is flat from about 63 to 140 kb.
  - It then falls with slope −3.5, and with slope −5 above about 630 kb.
  - The reason for the fall: the number of candidate pairs grows roughly in proportion to distance, while published loop sizes peak at a few hundred kb and thin out towards 2 Mb. So the chance that any one pair is a loop peaks at roughly 100 kb and then drops off.
- **Occupancy.** Loop anchors are strongly bound by CTCF and cohesin, and the weaker site limits the loop. So the main weight is on `occupancy_min`, with a smaller weight on each site's own occupancy.
- **Orientation (loop extrusion).** Cohesin stalls at CTCF motifs that point into the loop, and most published loops with motifs at both anchors are convergent. The orientation terms give:
  - convergent: +3.6
  - tandem: 0
  - one motif missing but the other pointing inward: +0.8
  - divergent: −1.6
- **Motif strength.** There is a small bonus for the strength of the weaker site's motif.
- **Bias.** It only sets where score > 0 falls, so about 0.7% of dev pairs are predicted called. It does not affect the ranking.

## Dev results (chr3, chr8, chr16, chr21; 231,745 pairs, 0.213% called)
I used 6 of the 10 dev runs, changing one group of weights at a time:

| run | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | first version (occ_min 1.2, each 0.3, bits 0.05) | 0.0659 | 0.951 |
| 2 | occupancy raised to 1.8 / 0.4 | 0.0697 | 0.951 |
| 3 | convergent raised to 3.0 (reverted) | 0.0692 | 0.949 |
| 4 | steeper distance fall-off (reverted) | 0.0672 | 0.952 |
| 5 | bits_min raised to 0.12 | 0.0698 | 0.945 |
| 6 | **final**: bits_min 0.08, bias −27 | **0.0693** | 0.949 |

Final run with score > 0 counted as a call: sensitivity 0.312, specificity 0.994, 0.70% predicted called.

The AUPRC is about 33 times the base rate (0.0021). The differences between runs 2–6 are within noise, so I kept the weights closest to my starting reasoning instead of fine-tuning on dev. I expect results on the test chromosomes to be similar, because every term is a general mechanism (distance, occupancy, motif direction) and nothing is specific to a chromosome.
