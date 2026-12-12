# Final model

A linear model with hand-set weights and no hidden layer. The score (logit[parkinsons] - logit[control]) is a
weighted sum of the standardized inputs plus a small bias. The same weight is used for both feet.

| feature (per foot) | weight | reason |
|---|---|---|
| `stride_cv` | +0.8 | Stride-time variability is the most consistent gait marker of PD (the rhythm is less regular) |
| `stance_fraction` | +0.5 | PD gives a cautious, shuffling gait: shorter swing, more time in double support |
| `stride_mean_s` | +0.3 | Somewhat slower, longer strides |
| `normalized_force_p95` | -0.5 | Weaker heel strike and push-off give lower peak force |
| `normalized_force_iqr` | -0.3 | A flatter force profile gives a smaller spread of force |
| `normalized_mean_load` | 0 | No clear expected direction |

| asymmetry feature | weight |
|---|---|
| `stride_time_asymmetry` | +0.3 |
| `stance_fraction_asymmetry` | +0.3 |

PD often starts on one side, so left-right asymmetry gets a mild positive weight.

Bias: +0.3, a mild lean toward PD to match the training prevalence (58/99). The bias only affects accuracy,
sensitivity and specificity, not AUROC.

## Why I expect it to work
Each weight's sign follows a well-documented effect of PD on gait: more variable rhythm, longer stance, lower and
flatter ground reaction force, and more asymmetry. Spreading moderate weights over several related features
makes the score sturdier than relying on any single feature. I kept the weights simple and round so the model
does not overfit the small dev set.

## Dev results (32 subjects, 18 PD)
- Final model (evaluation 1): AUROC 0.7222, accuracy 0.6562, sensitivity 0.611, specificity 0.714.
- Ablation with both force weights set to 0 (evaluation 2): AUROC 0.7024. The force features add a little, so
  I kept them.

I used 2 of the 10 allowed dev evaluations and did no further tuning against dev.
