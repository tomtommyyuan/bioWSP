# Hand-written splicing-strength model (MFASS strong-loss variants)

## What `f` computes
`f(x)` is a hand-set "exon definition strength". The score for a variant is f(natural) − f(variant).

1. **5' splice site (donor)**: a 9-mer log-odds PWM over exon −3..−1 and intron +1..+6, with weights
   log2(p/0.25) from human 5'ss consensus frequencies (MAG|GTRAGT). The G at +1 and T at +2 get −30 for
   any other base, so a broken GT drops that site below every threshold. GC is a weak but allowed donor.
   The filter is read over the positions where the real donor can sit (9-mer starts 94..141) and
   **max-pooled**, so it reads the best donor, which is almost always the real one. Strength goes through
   g(s) = relu(s−1) − 0.7·relu(s−10), built from two filters with the same weights and different biases:
   roughly linear over the normal range, flattening for very strong sites. A strong consensus donor
   tolerates a +4/+5 change better than a middling one.
2. **3' splice site (acceptor)**: a 23-mer PWM over intron −20..−1 and exon +1..+3. It covers the
   polypyrimidine tract, YAG with C/T at −3, and the G at exon +1. AG gets the same −30 hard
   requirement. It is max-pooled over starts 18..63 and passed through g(s) = relu(s−2) − 0.7·relu(s−13).
3. **Exonic regulation**, read over positions 66..117. Every construct is exon at 81..99, and most are
   exon across the whole range.
   - Mean-centred base composition: A and G add, T and C subtract (purine-rich ESEs).
   - Exact-match motif counters, sum-pooled. Enhancers: GAA (+0.5) and GGA (+0.3), for
     SR-protein / GAAGAA / GGAGGA ESEs. Silencers: TAG (−0.5, hnRNP A1 UAGG), GGG (−0.4, hnRNP H/F
     G-runs), GGTA (−0.3, donor-like decoy) and TTT (−0.2).

Max pooling and mean pooling are both local, so f(nat) − f(var) is non-zero only when the variant
changes the best donor, the best acceptor, or an exonic motif or base. Variants deep in the introns
score 0.

## Why I expect it to work
Strong-loss variants in MFASS are mostly in the canonical dinucleotides, the donor +3..+6 / exon −1
positions, acceptor −3 and the tract, plus a long tail of exonic ESE/ESS changes. The PWMs rank the
splice-site classes roughly by how often they break splicing. The canonical GT/AG changes come first
(Δ ≈ the whole site strength), then +5G, −1G, +3/+4 and −3C. The exonic terms put purine/GAA-destroying
and TAG/G-run-creating changes above neutral ones.

## Dev results (python3 eval_dev.py, 9 of 10 runs used)
| run | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | sum-pooled donor + acceptor PWMs, base composition | 0.328 | 0.699 |
| 2 | + composition anchored to the donor/acceptor, tract ×0.6 | 0.287 | 0.711 |
| 3 | max-pooled sites, anchored composition removed | 0.325 | 0.723 |
| 4 | no exonic terms at all (splice sites only) | 0.317 | 0.718 |
| 5 | + exonic motif counters | 0.331 | 0.745 |
| 6 | motif weights ×1.6 | 0.329 | 0.748 |
| 7 | tract ×0.4, higher strength floors | 0.303 | 0.737 |
| 8 | tract ×0.8, lower floors (donor 2, acceptor 3) | 0.341 | 0.746 |
| 9 | **final**: tract ×1.0, floors donor 1 / acceptor 2, acceptor cap 13 | **0.343** | 0.739 |

Final model (run 9): **AUPRC 0.343, AUROC 0.739, sensitivity 0.675, specificity 0.736**. The base rate
is about 3.7%, so AUPRC by chance would be about 0.04.

## Caveats
- I tried 9 configurations on the same dev set and kept the best, so the final dev number is slightly
  optimistic. The gap between runs 8 and 9 (0.341 vs 0.343) is within noise.
- Most of the signal is from the splice sites (run 4 alone gets 0.317). The exonic terms add about
  0.025 AUPRC and about 0.03 AUROC.
- About 1/3 of true positives still get a score ≤ 0. These are mostly exonic or deeper-intronic
  variants this model can't explain. The model also can't capture how one exon's overall weakness
  makes it more vulnerable to exonic variants.
- `weights.py` still has an `anchored` option, off in the final model (it hurt in run 2), and a
  `decoy` option for competing cryptic sites, which was never tested. `mytest.py` is a local check on
  synthetic sequences that I ran with `run.py`. It does no fitting.
