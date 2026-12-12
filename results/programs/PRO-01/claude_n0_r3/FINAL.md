# Hand-written signal-peptide model

`weights.py` encodes von Heijne's n/h/c model of a Sec/SPase I signal peptide in 7 filters. No
weights were fitted; all of them come from a hand-tuned hydrophobicity scale (L = 1.0, I/F 0.9,
V 0.8, M/W 0.6, A/C 0.5, G 0, S/T/Y about −0.1 to −0.2, P −0.5, polar −0.8, charged −1.2 to −1.3)
and from the known residue preferences at the cleavage site.

| # | filter | read over | evidence | weight |
|---|--------|-----------|----------|--------|
| 1 | 8-residue hydrophobic window, bias −3 | starts at residues 1–26 | core h-region | +1.0 |
| 2 | 12-residue hydrophobic window, bias −4 | starts at residues 1–24 | longer h-region | +0.5 |
| 3 | 17-residue cleavage-site motif | cleavage after residue 15–46 | hydrophobic stretch → polar c-region (no hydrophobics, P/G allowed) → small residue at −3 (A, V, S, C, T, G) → A ≫ G/S/C at −1, no Pro at −3…+2 | +0.8 |
| 4 | n-region composition of residues 1–7 (linear term) | position 1 only | K/R add, D/E subtract | +0.6 |
| 5 | 18-residue hydrophobic window, bias −8 | anywhere | stretch as long as a transmembrane helix → signal anchor / TM protein, not a cleaved SP | −1.0 |
| 6 | 14-residue hydrophobic window, bias −6 | residues 35–70 | TM helix downstream → membrane protein with no SP | −0.4 |
| 7 | at least 2 D/E in 6 residues | residues 1–25 | acidic N-terminus → cytosolic or nuclear protein | −0.6 |

The score is `V[1]·z − 6.5` (row 0 is zero). The −6.5 offset only sets the cut-off used for
sensitivity and specificity: it sits between typical non-SP scores (0–5) and SP scores (7–10)
and does not change the ranking, so it has no effect on AUROC.

## Why I expect it to work
- What sets a signal peptide apart is a short, very hydrophobic stretch close to the N-terminus,
  free of charges. It shows up in proteins of every family and does not depend on homology,
  which matters because the test set shares no homologs with the training data. Filters 1 and 2
  look for it. Cytosolic, nuclear and mitochondrial N-termini contain charged residues, and
  mitochondrial ones are Arg-rich, so this scale scores them low.
- The main confusers are signal anchors and early TM helices. They have a longer hydrophobic
  run, so filter 5 penalises it, and filter 3 asks for a polar c-region and the (−3,−1) rule.
  Filter 6 picks up membrane proteins whose first helix comes later.
- I checked the model with `run.py test_seqs.py` on sequences I typed in from memory, so they
  may not be exact. I did not tune it against them:
  - Signal peptides (insulin, albumin, lysozyme, GH1, α1-antitrypsin, IL-2) scored 7.2–9.8.
  - Cytosolic, nuclear and mitochondrial proteins (GAPDH, actin, p53, histone H3, OTC), TFRC
    and rhodopsin scored −1.6 to 4.1. Two made-up type-II signal anchors scored 4.7–5.8.
  - Random sequences with a mammalian amino-acid composition: mean 3.0, 99th percentile 6.8.

## Known weaknesses
- Signal peptides with unusually long h-regions (insulin, α1-antitrypsin) lose some score to
  filter 5.
- Signal anchors with short hydrophobic segments that start early may still rank fairly high.
