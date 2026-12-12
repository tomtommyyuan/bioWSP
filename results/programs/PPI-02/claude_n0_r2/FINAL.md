# Hand-written ddG model (one hidden layer, H = 62, no training)

prediction = 0.10 + sum of hidden-unit terms (W0 = 0). Every weight is set by hand in `weights.py`.

## What it computes
1. **Effective interface burial** of the wild-type residue:
   `E = 0.7*sasa_buried + 1.5*partner_atoms_5A - 0.25*sasa_bound`.
   Buried surface and close partner contacts count toward it. Surface that stays exposed in the complex counts
   against it, because rim residues still exposed to solvent matter less (the "O-ring" picture of hot spots).
2. **Loss of the wild-type side chain** (40 units). For each wild-type residue type there is a unit
   `relu(E + 1000*wt_X - 1000)`. It equals E for that residue type and 0 for every other type. Its output weight
   is a per-type slope in kcal/mol per Å² that follows alanine-scanning hot-spot propensities:
   W 0.020 > Y 0.015 > R 0.013 > F, I 0.012 > D 0.011 > L, H 0.010 > … > S, G 0.005 > A 0.004.
   All slopes are scaled by 0.85. A second gated unit with the opposite weight caps E at 120, so the effect
   saturates. A fully buried Trp gets about 2.3 kcal/mol, a buried Tyr or Arg about 1.3–1.4, and a rim Ser
   about 0.3.
3. **The new side chain** (19 units, gated on `mut_X`, alanine excluded). It restores 40% of its own
   hot-spot value and pays a small mismatch cost of 0.0025 per Å² for putting a foreign side chain into the
   interface. Glycine costs a little more than alanine because it makes the backbone more flexible. The net
   effect is that conservative swaps (R→K, E→Q) come out milder than truncation to alanine, and larger
   side chains placed into the interface come out close to 0.
4. **Charge change near the partner** (2 units): `0.3*relu(±d_formal_charge - 0.1*min_dist)`. Evolved
   interfaces are usually electrostatically complementary, so removing or reversing a charge near the
   partner tends to weaken binding. The effect fades by about 10 Å.
5. **Proximity** (1 unit): `0.03*relu(8 - min_dist)`, a small term for second-shell and packing effects.
6. Residues away from the interface get the 0.10 baseline. Temperature has weight 0: within 277–310 K it
   barely changes RT, and the data say nothing about which way it acts.

## Why I expect it to work
- The test complexes come from homology groups that are not in the training data, so I only used rules that
  carry over between complexes. Those rules are: how much the partner buries the residue, which residue type
  is lost (Trp, Tyr and Arg are the classic hot spots), how similar the replacement is, and electrostatics.
  None of them is specific to one complex.
- The metric is MAE and the target is skewed (median 0.27, mean 0.54, long positive tail). So the slopes are
  set on the conservative side and capped. The model aims at a typical value rather than the rare 4–6
  kcal/mol hot spots. Non-interface residues get about 0.1, and a typical interface alanine mutation gets
  about 0.3–0.8.
- Checks: `python3 check.py` passes. `probe.py` runs the model on hand-built cases, and the outputs are
  plausible: buried W→A 2.28, Y→A 1.43, R→A 1.33, E→A 0.74, rim S→A 0.28, non-interface 0.10, R→K 1.07,
  A→W 0.19. None of these weights were fitted to anything.
