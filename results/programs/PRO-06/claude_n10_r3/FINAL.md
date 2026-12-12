# Final model: hand-written GOR-like secondary-structure predictor

`weights.py` (sha256 810d05c22ea7) builds 12 filters. All numbers are written-in constants from textbook
knowledge or are derived from them by fixed rules. Nothing was fitted.

## What it does
1. **Three linear evidence filters (GOR / naive-Bayes style).** For each class, the filter weight for amino
   acid `a` at offset `j` is `g(j) * [ln P_class(a) - E_bg ln P_class]`. Here `P_class` is a Chou–Fasman-type
   propensity (P(aa | state) / P(aa), approximate PDB/DSSP survey values), centred so that its expectation under
   UniProt background frequencies is 0. `g` is a Gaussian taper:
   - helix: ±8 residues, σ = 3.5, because helices are long and their evidence spreads widely;
   - strand and coil: ±4 residues, σ = 1.7, because strands and turns are local.

   A bias of +30 keeps the relu from ever clipping, so these filters are linear; the 30 is subtracted again
   in `b`.
2. **Proline rule in the helix filter.** Pro has no amide H, so it breaks a helix after the first turn. Pro at
   t or in the following 4 residues gets an extra penalty. Pro 1–3 residues before t is tolerated, since it
   may be the N1 residue of the helix.
3. **Chain-end detector.** A filter with all weights −1 and bias 13 counts the missing positions in a ±6
   window. This pushes residues near the chain ends towards coil, since termini are usually disordered or coil.
4. **Helical amphipathic moment.** Hydrophobic moment at 100° per residue, on the Eisenberg scale, over ±5
   residues. Its magnitude is approximated by relu(±x) at 3 phases (6 filters), normalised analytically to
   units of the random-sequence standard deviation, with its random-sequence (Rayleigh) mean removed. It is
   added to the helix score.
5. **Strand alternation.** The same construction at 180° (hydrophobic in/out alternation) over ±3 residues
   (2 filters), added to the strand score.
6. **Priors.** `b` holds the log class frequencies from TASK.md, plus +0.3 for strand: the plain model
   predicted too few strands (recall 0.29).

## Why it should work
Single-sequence statistical methods built from local amino-acid propensities (Chou–Fasman, GOR) are known
to reach roughly 60–65% Q3. This model is such a method, plus physically motivated features: helix
amphipathicity, strand alternation, Pro as a helix breaker, and coil at the chain ends.

## Dev results (all 10 evaluations)
| # | change | dev Q3 |
|---|--------|--------|
| 1 | baseline (strand/coil ±5 σ2.5, helix σ4; moment gains 0.25/0.20) | 0.6234 |
| 2 | strand offset +0.3 | 0.6250 |
| 3 | moment gains ×2 (0.5 / 0.4) | 0.6263 |
| 4 | + ±32-residue composition feature (helix vs strand) | 0.6248 (dropped) |
| 5 | + helix dipole/capping asymmetry | 0.6242 (dropped) |
| 6 | + relu neighbour-vote smoothing | 0.6254 (dropped) |
| 7 | moment gains 0.8/0.6, strand offset 0.4 | 0.6204 (reverted) |
| 8 | wider strand/coil windows (±6, σ3) | 0.6145 (reverted) |
| 9 | narrower strand/coil windows (±4, σ2) | 0.6349 |
| 10 | strand/coil σ1.7, helix σ3.5 (**final**) | **0.6364** |

Final dev scores: Q3 0.6364, macro-F1 0.6010. Recall / precision: helix 0.623 / 0.620, strand 0.417 / 0.538,
coil 0.749 / 0.678.

These dev results were used to choose among about 10 hand-set settings (window widths, a strand offset, two
feature gains). The differences between settings are small (a few tenths of a percent), so the test Q3 will
likely be a little below the dev figure, probably around 62–63.5%.

`mytest.py` is a scratch script (run with `python3 run.py mytest.py`). It reimplements the forward pass and
prints predictions on random and hand-made toy sequences. It does not read data.
