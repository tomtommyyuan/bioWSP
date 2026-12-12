# Hand-set peptide retention-time model

## What it does
`weights.py` builds a small model (a linear part plus 5 ReLU units). It was never trained or fitted.

1. **Hydrophobicity index H** (linear in the residue counts). Each residue gets a retention coefficient on a
   Krokhin/SSRCalc-like scale, roughly the %ACN at elution:
   W 11.0, F 10.5, L 9.6, I 8.4, M 5.8, V 5.0, Y 4.5, A 0.8, C(CAM) 0.5, T 0.4, P 0.3, E 0.0, D -0.5,
   S -0.8, Q -0.9, G -0.9, N -1.2, R -2.4, H -2.5, K -3.2.
   These follow Krokhin's TFA coefficients, with two changes. The basic residues are made more negative
   because formic acid pairs ions only weakly, so charged K, R and H are less retained. Arg is set less
   hydrophilic than Lys, so peptides ending in R come out a little later than those ending in K.
   An N-terminal hydrophobic residue counts 40% less, because it sits next to the free amine. An N-terminal
   K, R or H loses 30% of its penalty.
2. **SSRCalc-style corrections** (ReLU units on H and on length):
   - compression of very hydrophobic peptides, H' = H - 0.3(H - 38);
   - a penalty for peptides shorter than 10 residues, about -0.027·H per missing residue;
   - a penalty for peptides longer than 20 residues.
3. **Conversion to minutes.** The model uses about 0.66 min per H unit. The gradient adds 0.62 %ACN/min, and
   formic acid makes an H unit worth less than 1 %ACN. The slope was also checked against the spread of the
   target: on peptides I generated from human residue frequencies, the predictions have SD of about 10 min,
   below the target's 11.7 min, which is right for a predictor that is not perfect. The intercept is set by
   rule so that a typical tryptic peptide is predicted at the stated training mean of 33.9 min. "Typical"
   means human-proteome residue frequencies, mean length 14.3 (SD 5), one C-terminal K/R and 0.15 missed
   cleavages. The expected value of the ReLU corrections is computed analytically.
4. **Gradient edges.** Two more ReLUs act on the predicted minutes:
   - above 50 min the slope is halved, because the gradient ends there and late peptides come off in the
     steep wash;
   - below 12 min it is flattened, because hydrophilic peptides bunch up near the 4% start.

## Why I expect it to work
- Additive retention coefficients (SSRCalc and similar) explain most of the variance in peptide retention
  time in reversed-phase chromatography. Hydrophobic residues (W, F, L, I, M, V, Y) dominate, and charged
  residues pull a peptide earlier.
- As a check on the coefficients, I used the 11 Biognosys iRT peptides, with iRT values from memory. Their
  predicted times rise steadily with iRT (Pearson r ≈ 0.97 on H). They span about 19 to 47 min, which fits
  standards that elute between 13 and 55 min.
- On generated tryptic-like peptides, the predictions have mean 33.3, median 33.2, SD 10.1 and a 1–99%
  range of 12–51 min. That is close to the target's stated mean of 33.9, median of 33.5 and range.

## Main uncertainties
- **The slope (min per H) is the biggest risk.** Physical reasoning pointed to 0.8–1.0 min per H. Matching
  the spread of the target pointed to about 0.55–0.65. I picked a value between the two.
- Effects of position and sequence beyond the N-terminal residue cannot be seen in composition features.
  These include helicity, the neighbours of each residue, and how close basic residues are to each other.
  Their absence probably sets an error floor of a few minutes.
