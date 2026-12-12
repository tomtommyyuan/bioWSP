# Final model: hand-set Q-wave / lost-R units with T-wave coupling

## What it does
`weights.py` builds a model with one hidden layer of 11 ReLU units, one per lead (all leads except aVR). Only
`logits[1]` carries signal, so score = logits[1]. `W0` is zero (no linear terms), and the bias only sets where
score = 0 falls; it does not affect AUROC.

Each unit computes, from that lead's amplitudes in mV,

    u_lead = relu( -Q_Amp - k*R_Amp - c*T_Amp - off ),   score += w * u_lead

- **R > 0 (qR complex):** -Q is the depth of the q wave. The unit grows when the q is deep compared with k times
  the R, which is the textbook pathological-Q rule.
- **R < 0 (rS / QS complex):** Q_Amp is the small initial r, so the unit grows when that r is small or missing
  compared with k times the S. That is the QS / lost-R pattern of anteroseptal infarction, and in inferior leads
  it is a QS instead of the rS seen in left anterior fascicular block.
- **-c*T:** an inverted T wave in the same lead lowers the threshold. This gives an AND-like coupling: the Q wave
  plus the T inversion that usually comes with it after an infarction.
- **Per-lead settings (k, w, c):** heavier for II, aVF, I, V2, V3 and V4. Lighter for III, aVL and V1, where a Q
  or QS is often normal. V1 gets no T coupling, because T in V1 is often negative.
- **Thresholds:** `off` is small, then lowered by `OFF_SHIFT = -0.10`, so the units fire in a graded way on most
  records instead of rarely firing and leaving many records tied at the bias.

## Why I expect it to work
Most MI statements in PTB-XL are inferior or anteroseptal infarctions, old ones included. Both cardiologists and
automatic interpreters call these mainly from Q waves and lost R waves, with T inversion in the same leads.
Looking at T inversion or ST changes alone also catches ischemia and other non-MI ST-T changes, which are
labelled `no_mi_statement`. Tying T only to the lead's Q/R pattern keeps the specific part of that signal.

## Dev results (fold 9, 2,183 records), in order
| # | model | AUROC | AUPRC |
|---|---|---|---|
| 1 | Q units + linear T, ST, QRS duration, left-axis terms | 0.750 | 0.452 |
| 2 | Q units only (linear terms removed) | 0.765 | 0.457 |
| 3 | + T coupling inside the units (c ≈ 0.3) | 0.793 | 0.502 |
| 4 | coupling doubled (c ≈ 0.6) | 0.797 | 0.519 |
| 5 | thresholds lowered by 0.05 | 0.823 | 0.549 |
| **6** | **thresholds lowered by 0.10 (final weights)** | **0.828** | **0.558** |
| 7 | coupling ×1.5 on top of 6 | 0.817 | 0.550 |
| 8 | thresholds lowered by 0.15 (coupling ×1) | 0.823 | 0.557 |

The final `weights.py` produces the same weights as run 6: dev AUROC 0.8281, AUPRC 0.5583, sensitivity 0.704,
specificity 0.796, 32.8% predicted positive at score > 0. Its file hash differs from run 6 only because it
contains a `C_SCALE = 1.0` line. 8 of the 10 dev runs were used.

The settings were picked on dev, but only two global knobs (threshold shift, coupling scale) were changed, so the
test AUROC may come out a little lower, probably around 0.81–0.83.

The unused linear terms are kept in the file behind `ABLATE_NON_Q = True` for reference. `probe.py` is a small
script that scores hand-built synthetic records (normal, inferior MI, anteroseptal MI, left anterior fascicular
block).
