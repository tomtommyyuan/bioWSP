# Hand-written splice acceptor detector — final model

## What the model does
It has two convolutional filters, each 29 bp wide. Together they form one hand-written position weight matrix (PWM) for the
human splice acceptor, used once for each strand:

- **PWM** (`_acceptor_pfm` in `weights.py`): frequencies are written by hand from what the literature says about
  acceptors (Shapiro & Senapathy, Burge, MaxEntScan-style consensus). They cover gene positions -26 … +3 around the
  intron|exon boundary:
  - -26…-21: mildly pyrimidine-rich (branch-point / start of the tract)
  - -20…-5: the polypyrimidine tract, strongest from -14 to -5, with A and G depleted (the AG exclusion zone)
  - -4: about uniform
  - -3: C or T, mostly C
  - -2, -1: an almost invariant **AG**
  - +1: G preferred
  - +2, +3: close to background

  Weights are log(freq / genomic background), with background A,C,G,T = .29/.21/.21/.29, clipped at -6.
- **Strands**: filter 0 is the PWM. Filter 1 is its reverse complement, so it catches acceptors of minus-strand genes,
  which appear reverse-complemented in the plus-strand window.
- **Position**: each filter is max-pooled over exactly one position. Window index 300 holds the first exon base in
  gene orientation. For plus-strand sites the intron's AG is at 298–299. For minus-strand sites the exon base is at
  plus index 300 and the "CT" is at 301–302.
- **Bias +8** on each filter: ReLU only zeroes windows that clearly lack an acceptor (usually no AG at the site), and
  AG-containing windows keep their full PWM ranking.
- **Score** = p_fwd + p_rev − 9. This is a sum of log-odds plus an offset that puts the threshold near the middle of
  the two classes.

## Why I expect it to work
Acceptors have a precise, well-documented motif: an invariant AG, a strong C at -3, and a pyrimidine-rich tract
upstream. Positives are centred on the annotated site at a fixed offset, so pooling at one exact position gives a
near-alignment-free likelihood-ratio test. Negatives rarely have AG plus a good pyrimidine tract at exactly that spot.

## Dev results (eval_dev.py, 10 of 10 calls used)
| # | change | AUROC | acc | sens | spec |
|---|--------|-------|-----|------|------|
| 1 | PWM, both strands, pool ±12 around symmetric centre, bias 0 | 0.868 | 0.785 | 0.759 | 0.811 |
| 2 | pool ±3 | 0.930 | 0.809 | 0.674 | 0.945 |
| 3 | pool exactly at the symmetric centre | 0.753 | 0.665 | 0.338 | 0.993 |
| 4 | pool over 2 positions (offsets 0, +1 on each strand) | 0.960 | 0.821 | 0.659 | 0.983 |
| 5 | test: forward +1, reverse 0 (rejected) | 0.524 | 0.503 | 0.030 | 0.977 |
| 6 | forward 0, reverse +1, single position, bias +8 | 0.9863 | 0.936 | 0.904 | 0.968 |
| 7 | + composition filters for the upstream intron and the downstream exon (both strands) | 0.965 | 0.845 | 0.725 | 0.966 |
| 8 | no flanks, bias 12 | 0.9827 | 0.939 | 0.932 | 0.947 |
| 9 | bias 5 | 0.9856 | 0.945 | 0.930 | 0.959 |
| 10 | **final**: bias 8, threshold lowered by 1 | **0.9863** | **0.9485** | 0.941 | 0.956 |

Final share predicted positive: 49.4%. I used the dev calls only for discrete choices: where the site sits in the
window (runs 1–5), whether to keep the flank filters (run 7), and the bias (runs 6, 8, 9). No PWM value was tuned on
dev data.

The flank composition filters (run 7) cut AUROC to 0.965. A likely reason is that they add up evidence from both strands
without any check that an AG is present, which mostly adds noise. They remain in `weights.py`, switched off with
`USE_FLANKS = False`.

`test_geom.py` (run with `python3 run.py test_geom.py`) checks the placement: a canonical acceptor inserted at the
expected position on either strand switches on the matching filter. `sim.py` is an early synthetic sanity check.
