# Hand-written enhancer detector

`weights.py` builds a 44-filter one-layer CNN. Every weight was set by hand from prior knowledge; nothing was fitted.
The score is `V[1] @ p - 6.8`, and `V[0] = 0`.

## Features
1. **GC content** (w=1 filter on C/G, mean pooled): over the whole window (weight 7 per unit fraction) and over the
   central 200 bp (weight 5). Enhancer-like cCREs (DNase/H3K27ac peaks) are clearly more GC-rich (~0.50–0.55) than
   random genome (~0.41).
2. **CpG frequency** (w=2 filter that fires only on `CG`, mean pooled): whole window (35) and central 200 bp (25).
   CpG depletion is the default state of bulk genomic DNA. Active regulatory DNA keeps more CpGs, and
   promoter-proximal ELS often sit in CpG islands. The centre-weighted copies rely on the cCRE usually lying in the
   middle of a positive window. That is a mild assumption, so I gave them less weight.
3. **TF motif presence** (max pooled, both strands, +/-1 PWM-style matrices thresholded to exact or near-exact
   matches, weights 0.1–0.6). The motifs are AP-1, CRE, ETS, CTCF, SP1, KLF, NRF1, E-boxes, NF-Y, CEBP, FOX, RUNX,
   TEAD, HNF4, HNF1, GR/AR, NF-kB, MEF2, IRF and GATA. These are the factor families most often enriched in enhancers
   across the many cell types SCREEN pools together. Each motif adds a small, additive log-odds-like bonus.
4. **Alu fragments** (three 32-bp consensus segments on both strands, with CpG sites masked and up to 6 mismatches
   tolerated; weight -0.5 each). Alus are GC-rich, so features 1–2 would otherwise push them toward "enhancer". They
   are common in negative genomic windows, and this penalty offsets that.

## Sanity checks (on my own synthetic sequences, `mytest.py`)
- Random sequences with genome-like composition (GC 0.41, depleted CpG) score about -1.5. At GC 0.50 they score
  about 0. GC-rich, CpG-retaining sequences score +1.3 to +4.7. So the decision threshold sits between the typical
  background and typical enhancer composition, which should keep the share predicted positive near the stated 50%.
- An inserted Alu is detected at 0–15% divergence and on either strand. The score is strand-symmetric.
- `python3 check.py` passes.

## Why I expect it to work
On this benchmark, base composition (GC and especially CpG) is the dominant signal separating enhancer-like cCREs
from random genomic windows, and a linear read-out of these two values alone should give an AUROC well above chance.
Motif bonuses and the Alu penalty are second-order corrections, each with a small weight. Because of that, a wrong
prior on any one of them can only cost a little.

The main risks:
- If the negatives were GC-matched, the composition features would lose most of their power.
- Promoter-like CpG islands among the negatives would be scored as positives.
