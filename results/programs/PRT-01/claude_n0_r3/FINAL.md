# Hand-written retention-time model (ProteomeTools, C18, 0.1% FA, 4–35% ACN in 50 min)

Nothing was trained or fitted. Every constant is written by hand in `weights.py`. The only numbers
taken from the task are the stated target mean (33.9 min) and SD (11.7 min).

## What the model computes
1. **Additive hydrophobicity H** (an SSRCalc-style sum): `H = Σ Rc[aa]·n_aa`. The relative values follow
   the Krokhin SSRCalc and Guo/Kovacs/Hodges RP-HPLC side-chain scales:
   W > F > L > I > M > Y ≈ V > P > C(cam) ≈ A > E > T > D ≈ G ≈ Q ≈ S > N, with three changes
   for formic acid, which pairs ions only weakly: H, K and R are made more hydrophilic, and K more so than
   R (R-terminated peptides elute later than K-terminated ones). A per-residue backbone offset of +0.3 is
   added to every residue.
2. **N-terminal shrinkage:** the first residue sits next to the protonated amine and contributes about 42%
   less (the SSRCalc N-terminal correction). It is applied through the `nterm_X` features, shrinking each
   residue toward the level of Gly.
3. **Concave length term:** ReLU units on `length` lower the gain per residue past 12 and again past 20
   residues. Short peptides elute early, and long ones level off instead of rising in proportion to length.
   Under the assumed composition, the mean prediction rises from about 24 min at 7 residues to 37 min at
   16 and 45 min at 28.
4. **Mapping to minutes:** `RT = a + s·H`, which is linear because the gradient is linear. The scale `s` is
   set in closed form. I computed the SD of H from the amino-acid frequencies of the human proteome (K/R
   cleaved inside peptides; C-terminus 45% K, 50% R) and an assumed length distribution (6 + Gamma(3, 2.7),
   which gives 1st/99th percentiles near 7 and 28 as stated). I then chose `s` so that the SD of the
   predictions is 0.9 × 11.7 min, which is the least-squares slope if the model correlates at r ≈ 0.9.
   `a` sets the expected prediction to 33.9 min.
   This gives about 0.62 min per H unit: roughly +6 min per Leu, +8 per Trp, −2 per Lys.
5. **Edges of the run:** ReLU units compress predictions above 50 min to 40% slope (the end of the gradient
   and the wash). They also keep predictions inside the observed window of 8–61 min.

The network has 5 hidden ReLU units, and `python3 check.py` passes.

## Why I expect it to work, and the main risks
- Retention in reversed-phase chromatography with a linear gradient is mostly additive in residue
  hydrophobicity. Composition-only models such as SSRCalc v1 usually reach r ≈ 0.9–0.95.
- As a check on order, I ran the 11 Biognosys iRT peptides through the model. Their predicted elution order
  matches their published iRT order with one exception: TPVITGAPYEYR is predicted 1 min after
  DGLDAASYYAPVR and ADVTPADFSEWSK, which in fact elute after it.
- **Main risk: the slope.** The spread of the predictions rests on two assumptions: that the model correlates
  at r = 0.9, and that peptide composition varies as random draws from the proteome frequencies. On the
  iRT peptides the predictions span about 27 min. My rough guess for this gradient was about 35–40 min, so
  the predicted spread may be too narrow. It may also be about right, because real peptides vary more in
  composition than the random model assumes, which would call for a smaller slope. Without data I could not
  tell which, so I kept the slope that follows from the stated statistics.
- Expected MAE: about 3.5–5 min. The baseline of always predicting the median gives 9.7 min.
