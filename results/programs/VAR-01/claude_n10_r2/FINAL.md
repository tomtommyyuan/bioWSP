# Final model: hand-set splice-site + exonic-regulator scorer

`weights.py` builds 19 filters. Nothing was fitted; every weight is a consensus frequency
converted to log2-odds, or a hand-chosen motif strength. f(x) is "how well the exon is
recognised", and the score for a variant is f(natural) - f(variant).

## Components
1. **5' splice site (donor), 9-mer exon -3..intron +6 (MAG|GTRAGT)**: log2-odds from human
   donor frequencies; +1 G / +2 T are near-hard (+2 / -12; GC donors are allowed at -3 instead
   of -12). The filter is **max-pooled over the only positions where the real donor can sit**
   (exon -3 at positions 95..140, from the given 99..140 range of the last exon base, plus a
   margin). So the max finds the real donor. Breaking the GT drops the max to the best random
   decoy GT.
2. **3' splice site (acceptor), 23-mer intron -20..exon +3**: polypyrimidine tract, -3 C/T,
   hard AG, +1 G. Max-pooled over start positions 19..63 (exon start 41..81).
3. Each splice-site score s goes through a **concave piecewise-linear map**
   `relu(s - c0) + SAT * relu(s - c1)` (two copies of the same filter with different biases).
   Weak decoys (below c0) count for nothing, and very strong sites are partly buffered
   against single mutations (donor c0=3, c1=9; acceptor c0=5, c1=12; SAT=-0.8).
4. **Exonic splicing regulators**: mean-pooled exact-match trimers GAA (+0.6), AAG (+0.4)
   (SR-protein purine-rich enhancers), TAG (-0.6, hnRNP A1-type silencers), GGG (-0.5,
   hnRNP H/F exonic G-runs), and a composition term (A +0.3, T -0.3). They are pooled over
   three nested ranges (81-99, which is always exon; 65-115; 50-130), and each instance is
   weighted 0.5 / 0.3 / 0.2 by range, so the weight falls off as a position becomes less
   likely to be exonic.

The ranking that results: canonical GT/AG losses come first (about 8-9 units), then -3
acceptor, +3..+6 / -1 donor and +1 acceptor changes (about 1-5), then PPT and exonic
enhancer/silencer changes (under about 1). Most deep-intronic variants get about 0.

## Dev results (eval_dev.py, 7 of 10 uses)
| # | change | AUPRC | AUROC |
|---|--------|-------|-------|
| 1 | donor + acceptor PWMs only | 0.3187 | 0.7066 |
| 2 | + exonic regulator motifs | 0.3414 | 0.7578 |
| 3 | 32-nt splice filters with edge-anchored exonic composition | 0.3367 | 0.7527 (reverted) |
| 4 | + cryptic-site competition penalty | 0.3250 | 0.7543 (reverted) |
| 5 | PPT weights halved | 0.3295 | 0.7559 (reverted) |
| 6 | regulator weights doubled | 0.3316 | 0.7490 (reverted) |
| 7 | stronger saturation (SAT -0.5 -> -0.8) | **0.3420** | 0.7497 (**final**) |

The final model is run 7: AUPRC 0.342, AUROC 0.750, sensitivity 0.720, specificity 0.670.
That is about 9x the 3.7% base rate. The differences between runs 2-7 (about 0.01) are
likely within dev-set noise with ~150 positives. Run 2 (SAT -0.5) is effectively tied, with
a slightly better AUROC.

Limitations: the motif weights are rough literature priors rather than a full
hexamer model. The model cannot tell whether the natural exon passes the PSI >= 0.5 cut-off.
It ignores branch points and cryptic-site creation (a simple penalty for created sites
hurt on dev).
