# CTCF occupancy in PC-3: hand-written model

`score = logit[occupied] - logit[not_occupied]`. All weights are in the `occupied` row. The `not_occupied` row is zero.

## 1. Chromatin accessibility (linear part, the main signal)
CTCF-bound sites are nearly always DNase-hypersensitive. CTCF also opens chromatin where it binds, so
accessibility is the strongest single predictor of occupancy.
- `dnase_peak` +1.5, `dnase_motif` +0.8, `dnase_100bp` +0.8, `dnase_1kb` +0.3 (local signal counts more than
  broad signal)
- `dnase_peak_distance` -0.5 per log10 bp (being near a DHS helps even outside a called peak)
- bias -1.5

## 2. Motif strength (hidden layer, H = 14)
Sites with a stronger CTCF motif are bound much more often: most of the best-scoring matches are bound, against
a few percent of the matches near the threshold. I wrote out from memory a PWM based on JASPAR MA0139.1
(TGGCCACCAGGGGGCGCTA, core CCAsyAGrkGGCrs) as log2-odds against an AT-rich genomic background (A/T 0.295,
C/G 0.205).

I don't know for sure which orientation or register the HOCOMOCO 20-bp model uses relative to JASPAR. So each
hidden unit computes this PWM at one orientation (forward or reverse complement) and one shift (-3 to +3 bp),
minus a 5-bit threshold. A ReLU follows, and each unit adds 0.2 to the score per bit above the threshold.
- **How it behaves:** only the true register of a real CTCF match goes above the threshold, so the sum of the
  units works like a soft max that measures motif strength.
- **What I tested:** I ran `test_motif.py` (via `run.py`) on synthetic matches only, not real data. Above the
  p < 1e-4 threshold, the correct-register unit fired on 100% of them. The off-register units fired on 0–2.5%,
  and when they did, they added only a small amount.

## Why I expect it to work, and caveats
- Ranking is driven mostly by accessibility, and motif strength reorders sites within each accessibility level.
  Both are well-established drivers of CTCF occupancy.
- **Weights are guesses:** every weight is a judgement from prior knowledge. None was fitted or checked against
  real data.
- **Possible misfits:** the PWM is an approximation and may not match HOCOMOCO's 20-bp model exactly. The
  relative scale of the motif and DNase terms is also a guess.
- **Left out on purpose:** flank GC content, CpG methylation and the CTCF upstream motif. Their effects are small
  or uncertain, and accessibility already captures most of them.
