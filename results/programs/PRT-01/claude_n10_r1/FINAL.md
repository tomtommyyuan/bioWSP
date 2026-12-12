# Hand-written peptide retention-time model: final notes

## What the model does
`weights.py` is a hand-set, SSRCalc-style hydrophobicity-index model (Krokhin-type), written as
`W0 @ x + b + W2 @ relu(W1 @ x + b1)` with 4 hidden units. Nothing was trained or fitted.

1. **Hydrophobicity index** `H = sum over residues of Rc[aa]`, using the `n_*` counts. The coefficients are roughly
   Krokhin's SSRCalc 100 Å values (W 11.0, F 10.5, L 9.6, I 7.6, M 5.8, V 4.4, Y 4.0, A 0.8, T 0.4, P 0.2, E 0,
   D -0.5, CAM-C -0.3, S -0.8, Q/G -0.9, N -1.2). Basic residues are far more hydrophilic than in TFA:
   **R -5.0, K -5.8, H -6.4**. This gradient uses formic acid, and formate barely ion-pairs, so every positive
   charge costs a lot of retention.
2. **N-terminal masking**: a hydrophobic N-terminal residue loses 40% of its coefficient, because it sits next to
   the charged α-amine (`nterm_*` weights = -0.4·Rc for Rc > 0).
3. **Length corrections** (2 ReLUs of `length`): -0.25 index units per residue below 10 residues, and -0.45 per
   residue above 20. This approximates SSRCalc's length factor, since retention grows less than linearly for long
   peptides.
4. **Linear map to minutes**: `RT = 34.7 + 0.78·(H − 18.8)`. The 0.78 min per index unit is close to
   1/(0.62 % ACN per min, the slope of this gradient), shrunk by the expected correlation.
5. **Compression at the ends** (2 ReLUs of the linear prediction): above 52 min the slope drops by 45%, because
   very hydrophobic peptides come off in the steep post-gradient wash. Below 12 min it also drops by 45%, because
   hydrophilic peptides bunch up near the void.

`mass` and `kd_sum` are exact linear combinations of the counts, so they add nothing and get weight 0. The same
goes for `n_basic`, `n_acidic`, `n_aromatic` and the `cterm_*` flags, whose effect the per-residue counts already
carry.

## Why I expect it to work
Reversed-phase retention of peptides is mostly additive in composition. Sequence-independent retention
coefficients with length and N-terminal corrections are known to explain most of the variance. Before using the
dev set, I checked the scale against the physics of the gradient: 0.62 % ACN/min, with an expected elution of
~10 % ACN for LGGNEQVTR and ~30 % for LFLQFGAQGSPFLK. On those peptides the first version gave a sensible spread
(21.7 to 60.2 min), but its absolute level was clearly too high, so I lowered the offset before the first dev
evaluation. The test set is split by protein group, but a composition model has no memorisation to lose, so dev
performance should carry over.

## Dev results (all 10 evaluations used)
| # | change | MAE | RMSE | R² | Pearson |
|---|---|---|---|---|---|
| 1 | first version (K -2.6, R -1.8, H -2.4) | 4.382 | 5.699 | 0.772 | 0.913 |
| 2 | offset −2 min (probe) | 5.406 | 6.730 | 0.683 | 0.912 |
| 3 | offset +2.2, scale ×0.846 (from probes 1–2) | 3.710 | 4.911 | 0.831 | 0.912 |
| 4 | K/R/H −0.8 more hydrophilic | 3.587 | 4.825 | 0.837 | 0.921 |
| 5 | K/R/H another −0.8 to −1.0, offset compensated | 3.309 | 4.492 | 0.859 | 0.928 |
| 6 | K/R/H another step | 3.218 | 4.417 | 0.863 | 0.932 |
| 7 | K/R/H another step, scale ×0.97 | 3.213 | 4.421 | 0.863 | 0.933 |
| **8** | **offset +0.8 min — final model** | **3.163** | **4.309** | **0.870** | **0.933** |
| 9 | N-terminal masking 0.65 (offset compensated) | 3.188 | 4.294 | 0.871 | 0.933 |
| 10 | model 8 with offset −0.3 min | 3.168 | 4.335 | 0.868 | 0.933 |

I used the dev set only for a few hand-set probes: two offset or scale probes, the strength of the basic-residue
penalty, and one try at N-terminal masking. Model 8 had the lowest dev MAE, so it is the final `weights.py`. The
final file differs from eval 8 only in comments and whitespace; its outputs are identical. Its Spearman
correlation is 0.940.

Probes 7 and 8 show that the mean-unbiased offset is about 0.2 min above model 8. Model 9 sat at that unbiased
level but had a higher MAE, and moving 0.3 min below model 8 (eval 10) also raised MAE. So for MAE, model 8's
offset is close to the best one.

`synth.py` is a helper I used through `run.py`. It builds synthetic tryptic peptides from human amino-acid
frequencies, plus the Biognosys iRT peptides, to sanity-check the scale. The model does not use it.
