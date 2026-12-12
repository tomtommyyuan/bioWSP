# Hand-written RBFOX2 binding model

## What the model does
All weights are set by hand; nothing was trained. Most of the score comes from one known fact: RBFOX family proteins
bind the element **(U)GCAUG** through their RRM with very high specificity. It is one of the sharpest RBP motifs
known (from SELEX, RNA Bind-n-Seq and CLIP studies).

Filters (letters A,C,G,U; exact-match filters give +1 per matching letter and −3 per mismatch, so they fire only on
a perfect match):

| # | Filter | Pool | Weight for `bound` |
|---|--------|------|--------------------|
| 1 | GCAUG anywhere | max | 1.6 |
| 2 | UGCAUG (+0.3 if followed by U) | max | 1.4 |
| 3 | number of GCAUG sites | mean (×45 ≈ +0.45 per site) | 45 |
| 4 | GCAUG within ±~20 nt of the centre | max | 0.6 |
| 5 | secondary Rbfox sites GCACG / GCUUG / GAAUG / GUAUG / GCAUU | max | 0.7 / 0.35 / 0.15 / 0.15 / 0.15 |
| 6 | number of GCACG sites | mean | 15 |
| 7 | UG dinucleotide density, U content | mean | 1.5, 0.5 (weak tie-breakers) |

Resulting score order on constructed inputs: a window with a centred UGCAUGU scores about 4.9, a window with two
UGCAUG sites about 5.4, a UGCAUG near the edge about 4.3, a window with only a GCACG about 1.3, and background about 0.4.

## Why I expect it to work
- The not-enriched windows are matched to the bound ones by where they lie in the transcript and by read-cluster
  width. That leaves sequence as the only signal, and for RBFOX2 the sequence signal is mostly the GCAUG motif.
  By chance, about 9% of 101-nt windows contain GCAUG. A clearly larger share of real RBFOX2 eCLIP peaks should
  contain one, so the presence of the motif alone should rank many bound windows above the background.
- Binding can sit tens of bases from the peak centre, so the main filters read the whole window. A centred site only
  gets a small bonus.
- Several sites in one window (clusters of Rbfox sites bind more strongly) and the full UGCAUG(U) element get extra
  credit. Intermediate-affinity motifs (GCACG first, as reported by Begg et al. 2020 and RBNS) give a small boost to
  windows that have no canonical site.
- No feature depends on the cell line or the gene. The motif is a property of the protein itself, so the model
  should carry over from K562 to HepG2 and to genes that were not in training.
- Weak U/UG-composition terms only break ties among windows that have no motif. I kept them small because I'm not
  sure of their effect.

## Expected limits
Many eCLIP peaks have no recognisable GCAUG: they come from indirect binding, crosslinking bias or weaker sites.
Those windows can only be told apart by the weak secondary features. I expect an AUPRC well above the 0.20 baseline
but far from perfect.
