# Hand-written splice acceptor detector — final model

## What the model does
Four filters, every weight set by hand from known splice-site biology (no training or fitting).

1. **Acceptor PWM, plus strand** (width 32, intron -29 … -1 plus exon +1 … +3; max pool over a single
   position, with the first exon base at window index 300). The weights are log2 odds of
   approximate human acceptor base frequencies against a genomic background (A/T 0.29, C/G 0.21):
   - a polypyrimidine tract that gets stronger towards the AG (T ~0.45 / C ~0.35 at -14 … -5);
   - C > T at -3 (yAG);
   - G preferred at +1;
   - the invariant AG at -2/-1: about +2 bits per matching base and **-20 per mismatch**. This
     works as a hard gate: a window without an AG at the exact position scores 0 after the ReLU.

   The ReLU bias is +15, so even weak sites that do have an AG keep a graded positive score
   instead of tying at 0 with the negatives.
2. **The same PWM, reverse-complemented**, for genes on the minus strand. Again the first exon base
   is at forward index 300, so the AG reads as `CT` at indices 301–302.
3. **AG exclusion zone, plus strand**: a width-2 filter that fires exactly on `AG`, mean-pooled over
   AG starts at gene positions -30 … -5. It carries a weight of -1 bit per AG. The spliceosome uses
   the first AG after the branch point, so real acceptors rarely have another AG in this region.
4. **AG exclusion zone, minus strand**: the same filter as `CT`, over forward indices 304–329.

Score = PWM₊ + PWM₋ − (AG count in each strand's exclusion zone). The intercept puts the decision
threshold at about 0 bits of PWM evidence.

## Why I expect it to work
Almost every positive has a canonical AG at exactly the window centre, while a random genomic
position has one only about 1/8 of the time (counting both strands). Among windows that do have an
AG, the polypyrimidine tract, the -3 C, the +1 G and the absence of upstream AGs rank real
acceptors above chance AGs. The test set (chr20/21) comes from the same genome-wide distribution as
the dev set, so I expect a similar AUROC there.

## Dev results (4,000 windows, all 10 evaluations used)
| # | change | AUROC | acc | sens | spec |
|---|--------|-------|-----|------|------|
| 1 | PWM (-26…+6), pool ±8 around 300, ReLU bias -2 | 0.8701 | 0.705 | 0.475 | 0.936 |
| 2 | pool ±2 | 0.9239 | 0.687 | 0.389 | 0.986 |
| 3 | ReLU bias +6 | 0.9292 | 0.854 | 0.832 | 0.876 |
| 4 | exact position (minus strand at 299) | 0.8358 | 0.698 | 0.417 | 0.980 |
| 5 | minus-strand exon base at 300 → exact for both strands | 0.9816 | 0.876 | 0.770 | 0.981 |
| 6 | PWM -29…+3, AG mismatch -20, ReLU bias +15 | 0.9858 | 0.862 | 0.741 | 0.984 |
| 7 | + GC-content feature (±100 bp, 12 bits/unit) | 0.9847 | 0.906 | 0.838 | 0.974 |
| 8 | GC removed, + AG exclusion zone (1 bit/AG) | **0.9883** | 0.885 | 0.785 | 0.985 |
| 9 | AG exclusion 2 bits/AG, lower threshold | 0.9879 | 0.928 | 0.878 | 0.977 |
| 10 | same file as #9, scored again by mistake (my edit failed) | 0.9879 | 0.928 | 0.878 | 0.977 |

**Final `weights.py`** has the same filters and weights as eval 8 (AG exclusion at 1 bit/AG), with
the lower decision threshold from eval 9. Only the intercept b differs from eval 8, so its dev
**AUROC is 0.9883**. Its accuracy, sensitivity and specificity were not scored directly. Because it
uses the lower threshold, they should be near eval 9 (about 0.92–0.93 accuracy) rather than eval 8,
but that is an estimate.

Helper scripts (not part of the model): `sim.py` (sanity check on synthetic sequences drawn from the
PWM) and `test_agez.py` (checks that the exclusion-zone filters hit the intended positions on both
strands).
