# Hand-written CCS model (timsTOF, N2, Å²)

## What the model does
`prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)`, with H = 48 hidden units (16 per charge state).

1. **A separate curve for each charge.** Each hidden unit is switched on for one charge only: its
   pre-activation includes `+1e5 * charge_is_z - 1e5`. Within one charge, the units are ReLU hinges at mass knots
   (500 … 6500 Da). Together they form a piecewise-linear interpolation of a smooth curve `f_z(M_eff)`, and the
   value at the first knot comes from `W0` on `charge_is_z`.
   - 2+: `f_2(M) = 415 · (M/1400)^0.49`. The exponent is below 2/3 because the N2 probe size adds a roughly
     constant term to the radius of these small, compact ions. In 1/K0 terms this is ~0.77 at m/z 400, ~1.03 at
     m/z 700 and ~1.34 at m/z 1200, which matches where the 2+ band sits in timsTOF heat maps. The curve also
     reproduces the stated range: about 290 Å² for the smallest 7–8-residue peptides (data minimum 280).
   - 3+: `f_2 · r_3(M)`, with r_3 rising from 1.06 (1000 Da) to 1.10 (2000 Da) and 1.155 (4000 Da). Coulomb
     repulsion stretches the ions, and longer 3+ peptides partly take helical or extended shapes.
   - 4+: `f_2 · r_4(M)`, with r_4 going from 1.15 to 1.25. For a 4+ ion of 5500–6000 Da this gives about
     1000–1050 Å², consistent with the data maximum of 1058.
2. **Composition correction (effective mass).** `M_eff = M + 0.6 · Σ n_i (v_i/ρ − m_i)`. Here v_i is the volume of
   residue i (Zamyatnin), m_i its residue mass, and ρ the mean volume per mass of human proteins. At a given mass,
   bulky aliphatic residues (Leu, Ile, Val, Lys) make the ion larger. Dense residues (Asp, Asn, Ser, Glu, Gly,
   carbamidomethyl-Cys) make it smaller. This follows the "intrinsic size parameters" of Valentine/Clemmer,
   scaled down to 0.6 strength because multiply charged ions in N2 depend more on their shape.
3. **Helix breakers for 3+ and 4+.** Each Pro above the proteome average lowers M_eff by 35–40 Da, and each Gly by
   17–20 Da. Pro and Gly disfavour the elongated helical conformers that make up the upper branch of the 3+/4+
   population.

## Why I expect it to work
Within one charge state, mass explains most of the CCS variance; published trend-line models already reach
R² > 0.9. The scale is set from timsTOF 1/K0 values I remember, converted with Mason–Schamp
(CCS ≈ 202·z·(1/K0) in N2 at 305 K). As a sanity check, I ran the model (`probe.py`) on 20,000 synthetic tryptic
peptides with the stated charge mix (65/29.5/5.6 %) and roughly the stated length and mass ranges:

| statistic | synthetic peptides | stated for the training ions |
|---|---|---|
| mean | 472 Å² | 473 Å² |
| median | 449 Å² | 449 Å² |
| standard deviation | 103 Å² | 110 Å² |
| range | 283–1061 Å² | 280–1058 Å² |

The match is an internal consistency check, not a fit: the per-charge mass distributions of the synthetic peptides
are my own guesses. I did make one change after seeing it: I raised the 2+ prefactor by about 1% (from 410 to 415)
to bring the synthetic mean and median in line.

The main remaining errors will be:
- the absolute calibration (a ~2–3 % miss would cost ~10 Å²);
- the bimodal compact/extended 3+ population, which the features cannot resolve;
- residue-position effects, which the composition counts cannot capture.

I expect an MAE of roughly 15–25 Å², against 85 Å² for predicting the median.
