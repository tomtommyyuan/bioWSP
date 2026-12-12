# Hand-written ΔΔG model (no fitting)

Model: `prediction = 0.08 + W2 @ relu(W1 @ x + b1)`, with a 23-unit hidden layer. `W0` is all zeros. Every weight is a constant I chose by hand; nothing was fitted.

## What it does
1. **Burial term, one unit per wild-type residue (20 units).** Each unit computes
   `relu(sasa_buried − 0.3·sasa_bound − 5 + shift(wt, mut))`. A ±1000 gate on `wt_X` switches the unit off unless the item's wild-type residue is X. `W2` then multiplies the result by a slope for that residue, in kcal/mol per Å² of surface the partner buries. The slopes follow alanine-scanning hot-spot statistics: Trp 0.017; Tyr and Asp 0.015; Ile 0.013; Arg and Phe 0.012; Leu and His 0.011; down to Ser, Gly and Ala at 0.007.
   - The `−0.3·sasa_bound` part follows the O-ring idea: a residue the partner covers completely matters more than one that stays partly exposed to solvent once the complex forms.
   - Residues away from the interface (buried surface ≈ 0) get only the 0.08 baseline.
2. **Pair-specific shift for mutations that are not to alanine.**
   - Conservative swaps (D↔E, K↔R, F↔Y, I↔L, S↔T, …) take 35 Å² off the effective burial, because much of the wild-type side chain's interaction is kept.
   - Mutations to Gly (+10 Å²), to Pro (+25 Å²) and charge reversals (+15 Å²) add burial.
3. **Electrostatics (1 unit).** For a wild-type D, E, K or R: `0.03·relu(10 − min_dist_partner)`. This adds a small long-range cost for removing a charge near the partner.
4. **Pro and Gly at a contact (2 units).** A small extra cost that grows with `partner_atoms_5A` when the new residue is Pro (0.03 per atom) or Gly (0.015 per atom), for the backbone strain and lost rigidity.

Temperature, interface area and own-side packing get no weight. ΔΔG depends little on temperature over 277–310 K, and I had no confident direction for the other two.

## Why I expect it to work
- About 86% of the items are mutations to alanine. For these, ΔΔG tracks how much side-chain surface the partner buries, scaled by residue type. That is the best-established pattern in interface energetics (hot spots are buried Trp, Tyr, Arg and Asp at the centre of the interface; residues at the rim contribute little).
- The score is MAE and the target is skewed to the right (median 0.27, mean 0.54). So I kept the slopes modest and the baseline low, aiming at the typical value rather than the mean. With typical buried surfaces of 0–100 Å², predictions mostly fall between 0.1 and 1.5 kcal/mol; only fully buried large aromatic residues go above 2.

## Checks run
- I ran the model on hand-made inputs (`mytest.py`):
  - buried Trp→Ala: 2.3
  - Tyr→Ala: 1.5
  - Arg→Ala: 1.3
  - Leu→Ala: 0.87
  - half-exposed Glu→Ala: 0.54
  - Ser→Ala: 0.21
  - residue away from the interface: 0.08
- `python3 check.py` passes.

I never saw the data, so there is no measured score; how well it does on the hidden test set is unknown.
