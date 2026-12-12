# Hand-written peptide retention-time model

## What the model does
`weights.py` builds `prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)` with H = 4. Every constant is
set by hand. Nothing was fitted.

1. **Hydrophobicity index U.** U is the sum over residues of retention coefficients for reversed-phase
   chromatography in formic acid. The ordering and rough sizes follow the Guo/Hodges and Krokhin SSRCalc
   coefficients, in %ACN-like units:
   W 10, F 9, L 8.2, I 7.2, M 5.3, V 4.7, Y 4.6, A 1.3, Cys-CAM 1.3, P 1.0, E 0.6, T 0.4, D -0.3,
   Q -0.5, S -0.6, G -0.6, N -1.0, R -2.4, K -3.0, H -3.6.
   Compared with the TFA scales, the basic residues are made more hydrophilic, because formic acid is a
   weak ion-pairing agent and adds little hydrophobicity to positive charges. The model only uses the
   `n_X` counts. `kd_sum`, `mass`, `n_basic` and similar features are linear combinations of the counts,
   so they carry no extra information.
2. **N-terminal effect.** A hydrophobic residue at the N-terminus sits next to the charged α-amine and
   contributes only about half as much, so `nterm_X` gets -0.5 × RC_X when RC_X > 0.
3. **Length.** Two ReLU units on `length`:
   - a small penalty below 10 residues;
   - a compression of 0.8 U per residue above 15. In gradient elution, the %ACN at which a peptide
     elutes grows more slowly than its summed hydrophobicity, because the slope S of ln k against %B
     increases with peptide size.
4. **Conversion to minutes.** RT = 30 + 0.78 × (U − 20). The scale is set from the gradient
   (4→35 %ACN over 50 min, 0.62 %/min) and from my knowledge of the Biognosys iRT peptides. On a
   gradient like this one I expect about 0.27 min per iRT unit, with iRT 0 at roughly 20 min. That puts
   LGGNEQVTR near 13 min, where the earliest standards are said to elute, and LFLQFGAQGSPFLK near
   47 min.
5. **Ends of the scale.** Two ReLU units act on the linear prediction:
   - below 13 min, predictions are pulled upward, since nothing elutes before the dead time
     (about 7 min);
   - above 50 min they are compressed, because the gradient ends there and the latest targets
     only reach about 62 min.

## Checks (no real data used)
- `probe.py`, run with `python3 run.py probe.py`, computes the 66 features from sequences I typed in.
- **The 11 iRT kit peptides.** The model ranks them with a correlation of 0.98 against their published
  iRT values. Mapped through my guessed iRT→minutes line, its predictions differ from it by 2.2 min on
  average. These are sanity checks against my own knowledge, not against data, and the iRT→minutes line
  is itself an estimate.
- **Synthetic tryptic peptides.** I digested random "proteins" with human amino-acid frequencies and
  ran the model on the peptides:
  - Predicted mean ≈ 33 min after reweighting to a realistic length distribution (task: 33.9).
  - SD ≈ 11–12 min (task: 11.7).
  - Mean RT rises steadily with length, from about 23 min at 7–9 residues to about 45 min at 23–30.

## Why I expect it to work, and its limits
Composition and length explain most of the variance in peptide retention time. Additive models of the
SSRCalc type typically reach R² of about 0.85–0.9. The coefficients here have the right signs and
ordering, and the scale is tied to the gradient and to known standards. I would guess the MAE is around
4–6 min. The uncertainty is large, because there is no feedback from data.

The main sources of error:
- the absolute offset and slope, which come from estimates, not measurements;
- effects that composition cannot capture: residue order, helicity and nearest-neighbour effects;
- the length correction, which is additive, while the true correction is roughly multiplicative.
