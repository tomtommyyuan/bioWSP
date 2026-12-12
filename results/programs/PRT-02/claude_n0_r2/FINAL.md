# Hand-written CCS model (weights.py)

## What it does
prediction = f_z(mass) + Σ_residues n_aa · c_aa

1. **Mass trend per charge, f_z(M).** The base is a compact globule of normal peptide density
   (1.23 Å³/Da). Its radius is 0.665·M^(1/3) Å, plus an effective N2 collision radius of 3.8 Å:
   C(M) = 1.025 · π (0.665 M^(1/3) + 3.8)². Charges 3+ and 4+ have more Coulomb repulsion and
   stretch out more as the chain gets longer, so C(M) is multiplied by a shape factor:
   - 2+: about 1.00 (slightly below 1 for very heavy 2+ ions)
   - 3+: from 1.04 at 1 kDa to 1.15 at 3 kDa and 1.20 at 5 kDa
   - 4+: from 1.14 at 2 kDa to 1.21 at 3 kDa and 1.29 at 5 kDa

   Each f_z is coded exactly as a piecewise-linear interpolation through 13 mass knots (500 to 6400
   Da). It uses 12 ReLU units per charge (H = 36), each gated by its charge indicator:
   relu(M − k + 10⁵·(charge_is_z − 1)). The value at the first knot goes into W0 on charge_is_z.
2. **Composition.** Per-residue size increments of 32 Å² × (p_aa − p̄). Here p_aa is a relative
   intrinsic size, a blend of IMS intrinsic size parameters and residue volume per mass: L 1.12,
   I 1.10, V 1.07 … S 0.94, N 0.93, H 0.93, D 0.92. p̄ is its average over a typical human tryptic
   composition, so this term only moves the prediction about the mass trend: aliphatic-rich ions
   come out larger, ions rich in D/N/S/E/H smaller. Increments run about ±3 Å² per residue.

## Why I expect it to work
- Mass and charge explain most of the CCS variance. Converted with Mason-Schamp at 305 K in N2, the
  curves put 2+ ions at 1/K0 ≈ 0.84 / 1.01 / 1.16 V·s/cm² at m/z 500 / 750 / 1000, and 3+ at about
  0.86 at m/z 670. That matches where the 2+ and 3+ ridges sit on timsTOF peptide maps (as I recall
  them). The ceiling also looks right: a 55-residue 4+ ion gives about 1050 Å², against a stated
  maximum of 1058.
- I made up a set of tryptic-like peptides with charge fractions 65/29.5/5.6 % and lengths roughly
  matching the stated percentiles (script `try_model.py`, no real data). On that set the model gives
  mean 472, median 442 and sd 107. The training ions have 473, 449 and 110. The global factor of
  1.025 was set by eye, splitting the difference between the physical anchors and these summary
  statistics; nothing was fitted.
- The composition terms follow well-known gas-phase trends and are kept small, so if they are
  wrong they cannot do much harm.

## Known limitations
- Nothing in the inputs captures conformer bimodality (compact vs extended 3+ and 4+), helix
  formation, or where the basic residues sit. These are probably the main source of the remaining
  error.
- Absolute calibration is the biggest risk: a 2–3 % offset in scale would add roughly 10 Å² to the MAE.
