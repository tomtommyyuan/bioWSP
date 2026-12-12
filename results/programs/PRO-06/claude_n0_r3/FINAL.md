# Final model: hand-written GOR-style predictor

`weights.py` builds 9 filters. No weight was trained or fitted.

## What it does
1. **Three linear filters, one per class, each reading 17 residues (t-8 .. t+8).** The weight for amino acid `a`
   at offset `j` is `decay_class(|j|) * ln(propensity_class(a))`. This is the "directional information" sum of
   the GOR I method.
   - Helix and strand propensities are Chou-Fasman-style values, corrected from memory toward later statistics
     based on DSSP. Helix formers are A, E, L, M, Q, K, R; strand formers are V, I, Y, F, W, T, C; P and G break both.
   - The coil propensities are derived from the other two, so that the propensities averaged over the class
     priors give 1 for every amino acid.
   - The decay is widest for helix (helices are long), narrower for strand and coil.
   - Each filter has a bias of +30, so its relu never cuts in and it stays linear. That 30 is subtracted again in `b`.
2. **Helix-end asymmetries** in the helix filter:
   - Proline after t counts more against helix (it would sit inside the helix). Proline up to 4 residues before t
     counts less (it can be the helix's first residue, N1).
   - Glycine just after t is penalised less (it is often the C' cap that ends a helix).
   - Helix dipole: D/E are favoured before t and K/R/H after t.
   - S/T/D/N just before t are penalised less (N-cap residues).
3. **Six small non-linear filters for amphipathic patterns:**
   - four filters measure the helical hydrophobic moment (100° per residue, four phases, 11 residues);
   - two measure the hydrophobic/polar alternation of a beta strand (7 residues);
   - each has a threshold (relu with a negative bias) and a mean pool over 3 residues.

   They add a little helix or strand evidence only when the pattern is strong, which is information that a sum
   of single residues cannot see.
4. **Readout:** each class score is its GOR sum plus the log of its prior (31.8 / 21.6 / 46.6%), shifted slightly
   (-0.10 helix, -0.05 strand). The shift corrects for the sums being over-confident, because neighbouring
   residues are correlated.

## Checks
- `python3 check.py` passes.
- In `probe.py` I ran the model on my own test sequences:
  - **Myoglobin:** predicted mostly helix, with breaks near its prolines and glycines.
  - **GFP:** predicted as strands and coil, with some false short helices.
  - **A designed peptide:** its `AEELLKK` repeats come out as helix, `GPNGSDG` as coil and `TVKVTVKV` as strand.
- On random sequences with typical protein composition it predicts about 42% helix, 14% strand and 44% coil.
- I changed the decay widths and the two prior shifts once, by hand, to bring helix and strand into better balance.

## Why I expect it to work, and how well
Single-sequence methods of this kind (GOR I/III, Chou-Fasman) reach about 55–62% Q3 on CB513-like sets. That is
roughly 10–15 points above the all-coil baseline of 46.6%. I expect this model to land in that range, probably
55–60%:
- helix should be predicted best;
- strand recall will be the weakest part;
- the score depends mostly on the GOR sums, with the asymmetries and moment filters adding small gains.
