# Hand-written exon-definition model

`f(x)` is a rough "exon strength" score, and the prediction is `f(natural) - f(variant)`. No weights were fitted.

## Components
1. **Donor (5' splice site) strength**: a 9-mer position weight matrix covering exon -3..-1 and intron +1..+6 (MAG|GTRAGT). Each weight is the log2 odds of the human donor base frequency against a 0.25 background, floored at -3.5 and scaled down a little. A base other than G at +1, or other than T/C at +2, gets -25, so the site is effectively removed (C at +2 gets -3, which lets the rare GC donors still count, as weaker sites). The filter is **max-pooled** over the only window where the real donor can sit (G of GT at positions about 100-141). The max finds the real donor without being told where it is. When a variant destroys that donor, the score falls to the best cryptic donor nearby, which is usually much weaker.
2. **Acceptor (3' splice site) strength**: a 23-mer matrix covering a polypyrimidine tract (-20..-4), Y at -3, an AG that must be present (-25 otherwise), and G at exon +1. It is built the same way and max-pooled over the window where the real AG can be (A of AG at positions about 39-79).
3. **Exonic enhancers and silencers**: mean-pooled over positions 50-125, the region that is exon in most constructs (81-99 are always exon):
   - base composition: A and G favour inclusion, C and T work against it;
   - exact-match motif filters (activation 1 only on a perfect match), each weighted per occurrence:
     - enhancers: purine-rich SR-protein motifs (GAA, GGA, AAG, ACAA);
     - silencers: hnRNP A1 TAG/TAGG, hnRNP H GGG, PTB CTCT, TTTT, and decoy donors GTAAG/GTGAG.

   These terms are deliberately small: a single exonic change moves `f` by about 0.3-1.5. Splice-site hits move it by 2-10.

## Expected ranking (checked on synthetic exons in `sanity.py`; no real data was used)
| variant location | mean drop in `f` |
|---|---|
| donor GT | ~7.7 |
| acceptor AG | ~7.0 |
| donor +3..+6 (+5 G especially) | ~2.3 |
| exon edges: last exon base G, first exon base G | ~1.1 |
| polypyrimidine tract and -3 | ~0.6 |
| mid-exon (sign depends on enhancer or silencer change) | ±0.5 |
| deep intron | ~0 |

## Why I expect it to work
In MFASS, most strong-loss variants hit the canonical dinucleotides or the core of the splice sites. Those get the highest predicted drops here, so the top of the ranking, which dominates AUPRC, should be fairly pure. The next tier is the other core positions (donor +3..+6, the last exon base, acceptor -3 and the pyrimidine tract), followed by exonic enhancer losses and silencer gains. Deep intronic variants come out near zero.

## Known limitations
- The model ignores how strong the exon is to begin with. Weak exons are easier to knock below half their inclusion, but a linear readout of a strength score can't express that.
- Mid-exon effects are an educated guess from general knowledge of splicing enhancers and silencers.
- In about 5% of synthetic AG losses, a nearby cryptic AG takes over and the predicted drop shrinks.
- A variant that creates a strong cryptic splice site can show up as a gain rather than a loss.
