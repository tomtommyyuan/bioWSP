# Hand-written H3K4me3 (K562) detector

## Idea
H3K4me3 is the promoter mark. Most H3K4me3 peaks, in K562 and in other cell types, sit on CpG-island promoters.
Unmethylated CpG islands bring in CFP1/KMT2 (SET1/MLL) complexes, which deposit H3K4me3. So the strongest
sequence-only signal is how many CpGs a window has and how tightly they cluster. Bulk human DNA has few CpGs
(observed/expected about 0.2, roughly 1 CpG per 100 bp). CpG islands have observed/expected of 0.6 or more and
GC of 0.6 or more (about 6–10 CpGs per 100 bp).

## Model (32 filters, all mean-pooled over the whole window; score = logit[1], logit[0] = 0)
| filter | what it computes | weight in score |
|---|---|---|
| 0 | `CG` detector (w=2, bias −1) → CpG frequency | 40 |
| 1 | C/G detector (w=1) → GC content | 1.5 |
| 2 | relu(#GC in 24 bp − 16)/8 → share of very GC-rich stretches | 0.5 |
| 3–31 | `CG…CG` pair detectors, spacing d = 2…30 (w=d+2, bias −3, fire only when both CpGs are present) → rate of CpG pairs within 32 bp | 20 each |
| bias | | −2.0 |

The pair filters are the only non-linear part. Their summed rate grows roughly as the square of local CpG density,
so it rewards clustered CpGs (islands) much more than the same number of scattered CpGs. That separates islands
from GC-rich bulk DNA and from decayed repeats. GC content is given a small weight because it is correlated with
CpG content but much less specific.

## Synthetic sanity check (`sim.py`, Markov sequences; no real data)
Mean scores:
- AT-rich bulk: −1.1
- Average bulk: −0.9
- GC-rich bulk: 0.0
- Very GC-rich non-island: 1.3
- Weak island: 2.6
- Full CpG island: 8.5
- Window that is 40% island: 2.2
- Window that is 20% island: 1.1

The order matches the biology. The threshold at 0 falls around GC-rich bulk DNA.

## Expected performance and limits
CpG content alone is known to separate promoter-associated H3K4me3 windows from random genomic windows well,
so I expect an AUROC of roughly 0.8 or more. These positives will be missed:
- K562-specific peaks at non-CpG promoters or enhancers, which have no strong sequence signature
- windows that only clip the edge of a peak

These negatives will score falsely high:
- CpG islands that are methylated or silent in K562
- rare GC-rich non-island regions

The model was never trained or fitted; every weight was set by hand.
