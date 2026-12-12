# Hand-written MI-statement model — summary

The final model is in `weights.py`. Every weight is a constant I chose by hand. Nothing was fitted.
The score is `logit[mi_statement]`, and `logit[no_mi_statement]` is always 0.

## What the model does
It has a hidden layer of 25 ReLU "hinge" units. Each unit stands for one ECG sign of infarction,
measured in mV or ms. A linear layer of 24 terms is added on top.

**How the release defines the waves (used throughout).** R_Amp is the main QRS deflection, whatever
its sign. Q_Amp and S_Amp are the turning points before and after it.
- In a lead whose main deflection is upright, a negative Q_Amp is the depth of the q wave.
- In a lead whose main deflection is negative, a positive Q_Amp is the initial r wave, and a value
  near 0 means a QS complex. A positive S_Amp there is a terminal r after a dominant Q (a Qr pattern).

**Hinge units:**
- **Pathological Q waves.** Units fire on a q wave that is deep relative to the R wave, or on a QS
  complex: `relu(-Q - k·R - c)`.
  - Inferior leads: II, III and aVF, plus a Qr pattern in III and aVF.
  - Lateral leads: I, aVL, V5 and V6.
- **Anterior and septal infarction.** Units fire when the initial r wave is missing in V1–V3
  (`relu(c - Q_Vx)`), on a q wave in V4, and when the main deflection in V4 is still negative
  (poor R-wave progression).
- **T-wave inversion.** Units fire in I, aVL, II, aVF, III and V2–V6. Their weight is reduced
  (×0.4): an ablation showed they add little, because the negative class contains many ST/T-change
  and hypertrophy records.
- **Wide-QRS penalty.** A negative unit fires above 185 ms. Bundle-branch block, mostly LBBB,
  produces QS in V1–V3 and secondary T inversion that look like infarction.

**Linear terms.** These are centred on the training medians. They make the score continuous for
records where no hinge fires, so fewer records are tied:
- A larger initial r wave in V1–V3 argues against infarction.
- So do taller R waves in I, II, aVF and V4–V6. Infarction reduces R amplitude, and the tall R of
  hypertrophy belongs to the negative class anyway.
- So do upright T waves in I, II, aVF and V3–V6.
- Shallower q waves in I, II, aVF, aVL, V5 and V6 also argue against infarction.
- QTc and QRS duration each get a small positive weight.

The ST-elevation features were left out. They are missing in 15% of records, their baseline is
offset (median +0.25 mV in V1), and they did not help in the ablation.

## Why I expect it to work
Many of the MI statements in PTB-XL come from interpretations driven by Q-wave criteria. The two
largest subclasses are inferior MI (Q waves in II, III and aVF) and anteroseptal MI (QS or lost r
in V1–V3). The model encodes exactly these criteria.

## Dev results (fold 9, `eval_dev.py`; 8 of 10 runs used)
| # | version | AUROC | AUPRC |
|---|---|---|---|
| 1 | Q + T + ST hinges only | 0.7309 | 0.4130 |
| 2 | Q hinges only (ablation) | 0.7289 | 0.4437 |
| 3 | Q hinges + T ×0.4, no ST, 6 linear terms | 0.7723 | 0.4878 |
| 4 | + 11 more linear terms (r in V1/V3, q in I/V6, T amplitudes, R in II) | 0.7886 | 0.5133 |
| 5 | + 7 more linear terms (q in II/aVF/V5/aVL, T in V3, R in I, QRS duration) | 0.7911 | 0.5239 |
| 6 | all linear terms ×2 (rejected) | 0.7872 | 0.5336 |
| 7 | v5 + wide-QRS penalty — **final** | **0.7921** | 0.5319 |
| 8 | Q linear terms ×1.5 (rejected) | 0.7840 | 0.5265 |

The final model is version 7. In version 7, with score > 0 counted as positive: sensitivity 0.770, specificity 0.651, 45.4%
predicted positive. The bias was not calibrated, so the threshold is loose. Only the ranking
matters for AUROC.

The final `weights.py` has different comments from the version-7 file but the same weights. It
gives identical outputs on the synthetic inputs of `check.py`.

The dev set was used only to choose between a few hand-written versions. That choice slightly
favours dev, so the test AUROC may be a little lower, roughly 0.78–0.79.

`probe.py` is a helper I wrote: it runs a record set to the training medians through the model.
`weights_v1.py` is only a placeholder note and is not used.
