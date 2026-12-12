# Hand-written RBFOX2 eCLIP model

## What it does
12 exact-match motif detectors (score +1 for each matching letter, -4 for a mismatch, bias -(w-1), so each one
fires with value 1 only on an exact match), plus two composition filters. They are combined linearly into the `bound` score:

| feature | pool | weight |
|---|---|---|
| UGCAUG anywhere | max | +1.6 |
| UGCAUG within about ±30 nt of the peak centre | max | +0.9 |
| GCAUG anywhere | max | +1.2 |
| number of GCAUG sites | mean×97 | +0.45 per site |
| GCAUGU (extended high-affinity form) | max | +0.3 |
| GCACG (strongest secondary RBFOX motif) | max | +0.55 |
| GCUUG, GUAUG, GAAUG, GCAUU (weak secondary motifs) | max | +0.15 each |
| U (+0.4·G) fraction over the central 61 nt | mean | +0.8 |
| CpG density | mean | −2.0 |

## Why it should work
- The RRM of RBFOX1/2/3 recognises (U)GCAUG very specifically, which makes it one of the best-defined RBP
  motifs. RBFOX2 eCLIP peaks are clearly enriched for GCAUG compared with matched background. The control windows
  are matched for transcript region, so the sequence motif is the main signal left to rank on.
- Peaks are not exactly on the site, so the motif counts over the whole window. A site near the centre gets a
  bonus, and more sites in a window add score.
- GCACG and a few other one-mismatch variants are lower-affinity sites that RBFOX proteins are reported to
  bind, so they get small weights. The mild U/GU-richness and the CpG penalty are weak tie-breakers for windows
  with no motif.
- None of the features depends on the cell line or the gene, so the model should carry over to HepG2 and to
  new genes.

## Checks
I ran `check.py` and it passed. On a random sequence, the hand-built tests give a score of −0.66. Adding a
UGCAUG raises it to 3.8 when the site is at the centre and 2.9 when it is at the edge. Adding a GCACG raises it to
−0.12. None of the weights was fitted to any data.
