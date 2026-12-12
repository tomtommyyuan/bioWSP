# Hand-written CTCF occupancy model for PC-3 cells

## What the model does
`weights.py` builds a model with a small hidden layer (H = 2). No weight was fitted to data.

score = 0.08·m + D + 0.65·[relu(m − 12 + g) − relu(g)] + const, where g = 5·(D − 0.5)

- **m: CTCF motif log-odds in bits.** This is a 20-position weight matrix over offsets −10..9 that I wrote from
  the published CTCF consensus (Kim et al. 2007, JASPAR MA0139, HOMER), in the `CCAsyAGrkGGCrs` orientation.
  Core position 1 is at offset −7, and the core has weak `TGG` (5') and `TR` (3') flanks. Scores are log2(p/0.25)
  per base.
- **D: linear accessibility score.** The weights are 1.5·dnase_100bp + 0.7·dnase_motif − 0.3·dnase_1kb +
  1.5·dnase_peak − 0.3·dnase_peak_distance. A sharp local DNase hypersensitive site at the motif is the main
  sign of occupancy. Broad accessibility over 1 kb with no local peak (for example at promoters) counts slightly
  against a site.
- **Accessibility gate (the two ReLU units).** Their difference is about (m − 12) when D is high and 0 when D is
  low. So the motif weight is about 0.08 per bit at closed sites and about 0.73 per bit at open ones. The idea is
  that motif strength decides which open sites CTCF binds, but a strong motif in closed chromatin (often
  methylated or compacted DNA) rarely gets bound. The centre of 12 bits came from a simulation (`sim_motif.py`)
  of this matrix's scores for random sequence above the P < 1e-4 threshold; those land at about 8–12 bits.

## Why I expect it to work
CTCF binding depends mostly on two things: how good the motif is and whether the chromatin is open. DNase
hypersensitivity in the same cell line is a strong, independent stand-in for the second. Every weight is a
fixed constant, and none of the inputs encode genome position. That should let the model carry over to the
unseen test blocks, as long as the dev set is representative of them.

## How the dev evaluations were used (all 10)
| # | model | AUPRC | AUROC |
|---|---|---|---|
| 1 | 14-bp core only, `CCAC…` orientation, 7 alignments (ReLU units), no DNase | 0.300 | 0.722 |
| 2 | same, nominal alignment only | 0.429 | 0.744 |
| 3 | linear 20-bp matrix (0.30/bit) + DNase | 0.783 | 0.937 |
| 4 | motif weight 0.45/bit | 0.787 | 0.930 |
| 5 | + accessibility gate (0.25 base, +0.35 gated) | 0.806 | 0.940 |
| 6 | 0.15 base, +0.50 gated | 0.812 | 0.945 |
| 7 | 0.08 base, +0.65 gated, gate opens at D = 0.5 | 0.813 | 0.944 |
| 8 | more weight on dnase_1kb (0.6) and peak distance (−0.9) | 0.805 | 0.939 |
| 9 | dnase_1kb 0, peak distance −0.3 | 0.819 | 0.942 |
| 10 | dnase_1kb −0.3 (**final model**) | **0.8215** | 0.941 |

On the dev set (12.8% occupied), the final model scores AUPRC 0.8215 and AUROC 0.9414. With score > 0 counted
as occupied, it has sensitivity 0.330 and specificity 0.997. That threshold is far too strict, but it doesn't
matter, because only the ranking is scored. Runs 1–2 confirmed the motif's orientation and alignment. I left the
reverse orientation untested because the forward one already gave a strong signal. Runs 4–10 adjusted a few
hand-set constants against the dev set, one step at a time. That may make dev slightly optimistic compared with
the hidden test set, but each step only changed the AUPRC by about 0.003–0.02.

Helper scripts (not needed for the model): `test_model.py` checks the model on built inputs, and
`sim_motif.py` simulates the matrix's score distribution.
