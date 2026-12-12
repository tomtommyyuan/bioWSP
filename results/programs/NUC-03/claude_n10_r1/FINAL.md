# Hand-written promoter detector — summary

`weights.py` builds a 31-filter, one-layer CNN. No weights were trained or fitted. Every coefficient is a constant
I chose from prior knowledge of human promoters. Each feature is centred on a rough genomic background value, so the
intercept is about −20. `V[0]` is all zeros, and `V[1]` holds the feature weights.

## Features
1. **CpG density** (the main signal). A width-2 filter fires only on `CG` and is mean-pooled over the whole window
   (weight 120). A second copy covers positions 10–110 around the TSS (weight 40). About 60–70% of human promoters
   sit in CpG islands, where CpG runs 5–8× above the bulk-genome level of about 1%.
2. **G+C content**, mean-pooled over the window (weight 24).
3. **Strand skew downstream of the TSS** (positions 55–300): G−C (weight 6) and T−A (weight 3). This is the
   coding-strand GC/keto skew seen downstream of TSSs.
4. **Core promoter elements at fixed positions** (TSS at about 50):
   - TATA box `TATAWAWR`, up to 1 mismatch, max-pooled over starts 12–32 (that is, −38 to −18)
   - Initiator `YYANWYY`, max-pooled over starts 44–52
5. **Promoter TF sites**, max-pooled as presence/absence: Sp1 GC-box (both strands), NRF1, ETS/GABP (both
   strands), CRE, E-box, CCAAT (upstream only) and YY1.
6. **Negative evidence from repeats typical of non-promoter DNA**:
   - Alu: five CpG-free stretches of the AluS consensus, both orientations, allowing about 18% mismatches, weight
     −2 each. Old Alus are GC-rich and carry some CpGs, so they would otherwise pass as promoters.
   - Poly-A and poly-T runs
   - (CA)n and (TG)n microsatellites

The score is roughly a log-odds sum. CpG-island windows score very high, AT-rich windows with depleted CpG score
very low, and the motif and repeat terms adjust the ambiguous middle.

## Dev results (4,000 windows, 9 of 10 evaluations used)
| # | model | AUROC | acc | sens | spec |
|---|-------|-------|-----|------|------|
| 1 | CpG density + GC only | 0.8886 | 0.814 | 0.682 | 0.946 |
| 2 | + skew, TATA/Inr, TF sites, repeats | 0.9035 | 0.828 | 0.703 | 0.953 |
| 3 | + saturating "CpG in each 30-bp segment" features | 0.8992 | 0.829 | 0.783 | 0.875 |
| 4 | segment features removed; GC 8→16, TATA 0.5→0.9 | 0.9056 | 0.835 | 0.772 | 0.898 |
| 5 | wider, CpG-free Alu probe set | **0.9067** | 0.834 | 0.771 | 0.897 |
| 6 | diagnostic: TATA+Inr placed for TSS at 50 minus TSS at 250 | 0.5251 | — | — | — |
| 7 | + AT-rich-stretch penalty, splice donor, G-skew 6→10 | 0.9049 | 0.833 | 0.799 | 0.866 |
| 8 | #7 additions reverted; TF/TATA/Inr weights ×1.3–2 | 0.9063 | 0.834 | 0.814 | 0.853 |
| 9 | **final**: motif weights midway, GC 16→24 | **0.9063** | 0.835 | 0.805 | 0.865 |

- **Eval 6** only checked where the TSS sits. About 12% of positives hit the motifs at the TSS-50 positions versus
  about 6% at the TSS-250 positions, which supports the stated layout.
- **Change sizes:** after eval 4, the changes moved AUROC by at most 0.002. On a single 4,000-window dev set that is
  noise, so I kept the final weights as a middle setting rather than chasing the 0.9067 run.
- **Threshold:** I raised the intercept so the share predicted positive (47%) is close to the true 50%. This
  improves accuracy and does not change AUROC.

## Expected test performance and limits
I expect a hidden-test AUROC of about 0.90. The features are generic promoter biology, not tuned to chromosomes.
The dev and test sets differ only in chromosome, though chr20 and chr21 vary in GC and CpG-island density, so the
result could shift by about ±0.01.

The model's main weakness is non-CpG-island promoters, which look like ordinary genomic DNA by composition. Motif
evidence such as TATA, Inr and TF sites barely helped them in a single linear layer. Most errors are those
promoters plus GC-rich non-promoter windows.

`probe.py` is a helper I wrote to check filter behaviour on constructed sequences (via `run.py`). It does no fitting.
