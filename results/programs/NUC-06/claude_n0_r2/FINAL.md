# Hand-written enhancer detector

`weights.py` builds a 43-filter, one-layer CNN. Every weight was set by hand or computed by a fixed rule. Nothing was trained. The score is a weighted sum of features (`V[0] = 0`, `V[1]` = hand-set coefficients). All features pool over the whole 400-bp window.

## Features
1. **Base composition (strongest signal).**
   - Mean GC fraction (width-1 filter on C and G, mean pool; weight +10 per unit).
   - CpG density (width-2 filter that fires only on a C followed by G, mean pool; weight +50, about +0.125 per CpG).
   - Local GC-rich patches (24-bp window with more than 65% GC; bonus).
   - Local AT-rich stretches (24-bp window with more than 72% AT; penalty).

   ENCODE cCREs, both proximal and distal ELS, are much richer in GC and CpG than the genome overall: about 41% GC, with CpG depleted to around 1 per 100 bp. Proximal ELS often sit on the edges of CpG islands.
2. **Transcription-factor motifs.** Each motif filter scores +1 for an allowed IUPAC base and −1 otherwise. The bias makes the output 1 for an exact match, and longer motifs tolerate one mismatch. The filters are max-pooled, so each one acts as a presence/quality indicator. Non-palindromic motifs have a separate filter for each strand.
   - Motifs: AP-1, CRE, CTCF, ETS, SP/KLF, NRF1, E-boxes, NF-Y, C/EBP, NF-κB, RUNX, TEAD, GATA, FOX, HNF1, nuclear-receptor DR1, YY1, STAT and MEF2.
   - Weights range from 0.15 to 1.0. AP-1 and CTCF get the most, because they are the most common enhancer and cCRE signatures across all of SCREEN's biosamples.
3. **Repeat penalties.**
   - Conserved left and right Alu monomer segments, 32 bp each, allowing up to 6 mismatches, both strands; weight −0.7 each. Alus are GC- and CpG-rich and very common in random genomic windows, so without this penalty the composition features would score them as false positives.
   - (CA)n microsatellites; weight −0.6.
   - Poly(A)/poly(T) runs; weight −0.25.

The bias `b[1]` only affects accuracy, not AUROC. It is set analytically to subtract each feature's expected value at the class boundary:
- GC at 45.5%;
- CpG density at about 6 per 400 bp;
- binomial expectations for the local GC and AT terms;
- background exact-match rates for the motifs.

## Checks
- `python3 check.py` passes: 43 filters, widths 1–32.
- `sanity.py`, run through `run.py`, scores sequences I built myself. These are synthetic, not real data, so they only confirm the model behaves as designed:

| Synthetic input | Mean score |
|---|---|
| AT-rich background | −1.4 |
| Typical background | −0.6 |
| Background plus an Alu | −1.5 |
| Enhancer-like composition | +0.9 |
| Enhancer-like with AP-1, CTCF and ETS sites inserted | +3.3 |
| CpG-island-like | +6.3 |

## Why I expect it to work, and the risks
Most of the separation should come from GC and CpG content. These are the best-known single discriminators between regulatory DNA and random genomic background, and on their own I would expect them to reach an AUROC of roughly 0.7–0.8. The motif terms add evidence for real TF binding sites, mainly in GC-neutral enhancers, and the repeat penalties remove a major source of GC-rich false positives.

There was no data, so the model has never been scored on real sequences. The coefficients are educated guesses and may be poorly balanced. If the negative windows are GC-matched to the positives, the composition features would lose much of their power.
