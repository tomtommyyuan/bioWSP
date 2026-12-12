# Final model: hand-set GOR-style model plus a few nonlinear detectors

Every weight is in `weights.py`. Each one is a constant from the literature or comes from a rule written in that file. Nothing was trained or fitted.

## What it does (7 filters)
1. **One information filter per class (filters 0–2).** For each class k: `weight[d, aa] = g_k(d) · ln(P(aa | k) / P(aa))`.
   - The propensities are textbook single-residue values from DSSP-based studies, of the Chou–Fasman and Levitt kind, recalled from memory. Helix favours A, E, L, M, Q, K and R; strand favours V, I, Y, F, W, T and C. The coil ratios come from the class priors so that the three ratios average to 1 for each amino acid.
   - The positional profile `g_k(d)` decays at a different rate per class: wide for helix (±8 residues, decay length 6), narrow for strand (±6, decay length 3) and in between for coil (±7, decay length 3.5). This follows how fast the information values fall off in the GOR method.
   - A bias of +20 keeps the relu from ever cutting in, so these three filters plus `b = ln(prior)` form a naive-Bayes / GOR-I classifier.
   - Position-specific rules:
     - Proline is very unfavourable for helix at t and at t+1…t+4, but nearly neutral at t−1…t−3, because Pro is allowed in the first helix turn (N1).
     - S, T, N and D are made non-penalising just before t (N-cap residues). D and E get a small helix bonus just upstream of t, and K, R and H just downstream (helix dipole).
     - A residue just before a Pro gets extra coil score.
2. **Chain ends (filters 3–4).** Positions past the end of the chain add nothing to a filter, so a filter whose weights are all −1 counts the missing positions.
   - DSSP cannot give H or E to the first or last residue, so those residues are forced to coil (+20).
   - The next three residues in from each end get a smaller coil bonus that shrinks with distance from the end, because chain ends are mostly disordered.
3. **Amphipathic helix detector (filter 5).** It projects the residue hydrophobicities (Eisenberg scale, centred on the background mean) onto cos(100°·d) over 11 residues.
   - The output is in units of the background standard deviation, calculated from UniProt amino-acid frequencies.
   - It is thresholded at 1.5 SD and max-pooled over 5 residues so that it covers every helical phase. It adds to the helix score.
4. **Alternating strand detector (filter 6).** It works the same way with cos(180°·d) over 7 residues, max-pooled over 3. It catches the in/out hydrophobic pattern of edge strands and adds to the strand score.

## Why I expect it to work
- Single-sequence GOR methods built on these propensities reach about 55–62% Q3 on CB513-type benchmarks. The always-coil baseline is 46.6%.
- The added rules carry real structural signal that a plain linear propensity sum misses:
  - Pro asymmetry and helix capping.
  - Chain ends are always coil.
  - Helices and strands are amphipathic.
- I could only check it on three proteins whose structures I remember, using `sanity.py`. These are a rough sanity check, not an evaluation:

  | Protein   | Q3 against my recalled structure |
  |-----------|----------------------------------|
  | Ubiquitin | 0.63                             |
  | Lysozyme  | 0.73                             |
  | Myoglobin | 0.71                             |

- On random synthetic inputs it predicts about 33% helix, 16% strand and 51% coil, close to the real class mix.
- I expect Q3 on the hidden test set to be somewhere around 57–62%. The model will under-predict strands, which is typical without evolutionary profiles.
