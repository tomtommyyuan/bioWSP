# Hand-set CCS model for tryptic peptide ions (timsTOF, N2)

## What the model does
`prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)`, H = 24. Nothing was fitted. Every weight comes from the
constants in `weights.py`.

1. **Mass–CCS power law for each charge** (most of the signal). I use one curve per charge state,
   CCS_z(M) = A_z (M/M_z)^b_z, with M the neutral mass:
   - 2+: 345 Å² at 1000 Da, exponent 0.60. Above 2400 Da the exponent drops to 0.50, because 2+ ions that
     heavy sit at the top of the timsTOF 1/K0 window (about 1.6 V·s/cm²), so only the compact ones are measured.
   - 3+: 600 Å² at 2400 Da, exponent 0.62. This keeps 3+ a few percent above 2+ at the same mass
     (Coulomb repulsion makes the ion longer).
   - 4+: 730 Å² at 3000 Da, exponent 0.65. This reaches about 1000 Å² near 5000 Da, which matches the stated
     maximum of 1058.

   Each curve is built from ReLU units that switch on only for one charge: relu(mass − knot + 1e5·(charge_is_z − 1)).
   The units interpolate the curve exactly at knots from 600 to 6500 Da, and the curve continues as a straight
   line outside them. The probe (`probe.py`) shows the network matches the power law to within about 2 Å².
2. **Residue-composition correction** (a small effect). Each residue adds 15 Å² × (s − 1), where s is an
   approximate "intrinsic size parameter" from ion-mobility work on peptides. Aliphatic L/I/V make an ion larger
   than its mass suggests, while D/E/N/S/C/T make it more compact. A per-residue term on `length` centres the
   correction, so a peptide with the average human tryptic composition gets no net shift.

## Why I expect it to work
- For tryptic peptides, mass and charge explain most of the variance in CCS. Points from one charge state lie on
  a narrow band of CCS against mass, so a per-charge curve should already score far better than the 85 Å²
  median baseline.
- The anchor values come from where the 2+/3+/4+ bands sit in timsTOF 1/K0-vs-m/z maps, converted with
  CCS ≈ 202 Å² · z · 1/K0 in N2 (from the 622 m/z calibrant: 1/K0 0.985, 202 Å²). I checked them against the
  stated training statistics. With 65% / 29.5% / 5.6% of ions at charge 2/3/4 and typical tryptic masses
  (about 1350 / 2100 / 3000 Da), the implied mean is about 470 Å², against a stated mean of 473.

## Known limits
- The anchors and exponents are recalled from memory and could not be checked on data, so a global scale error
  of a few percent is possible.
- The model ignores conformer families within a charge state, mainly the compact and extended 3+ populations.
  It also ignores effects of sequence order, such as helix formation or where the basic residues sit. These
  limit how good the score can get.
