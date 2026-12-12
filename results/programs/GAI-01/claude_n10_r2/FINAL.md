# Hand-written parkinsonian-gait scorer

## What the model does
A hand-weighted additive score (no training, no fitting), written in `weights.py` as a small ReLU network:

    score = 0.6 + sum_k w_k * clip(x_k, -2, 2) + 0.15 * |left_load - right_load|

- `clip(x, LO, HI) = LO + relu(x - LO) - relu(x - HI)` is built from 28 hidden units, so the
  heavy-tailed inputs (CV, asymmetries, stride time: 99th percentiles of +3 to +4 SD) cannot let one
  artefactual value dominate the ranking.
- Two more hidden units, `relu(L-R)` and `relu(R-L)`, give the absolute left/right imbalance of normalized load.
- `W0` is zero; `logits = ±score/2`, so `logits[1] - logits[0] = score`.

| input (per foot, both sides) | weight | reason |
|---|---|---|
| `*_stride_cv` | +0.8 | higher stride-to-stride variability is the most consistent PD gait marker (Hausdorff) |
| `*_stance_fraction` | +0.4 | longer stance / double support in PD |
| `*_stride_mean_s` | +0.2 | slightly slower, hesitant stepping |
| `*_normalized_force_p95` | -0.5 | blunted heel-strike and push-off peaks |
| `*_normalized_force_iqr` | -0.35 | flatter force curve (less loading/unloading modulation) |
| `*_normalized_mean_load` | 0 | no directional prior; used only via the absolute L-R difference (+0.15) |
| `stride_time_asymmetry`, `stance_fraction_asymmetry` | +0.35 each | PD usually starts on one side |

The bias of +0.6 puts a subject at the training medians just above 0. The medians of the positive cues
are below 0 because those features are right-skewed, and 58% of the training subjects have PD.

## Why I expect it to work
Each weight follows a documented PD gait change. The signs are what matter most for AUROC, and the
magnitudes only roughly reflect effect sizes in the literature. Clipping makes the score robust to
outliers. Because nothing was fitted, it shouldn't overfit, but its performance is capped by how well
these priors match this database (which pools several studies and insole systems).

## Dev results (32 subjects, 18 with PD), all evaluations used
1. Linear, no clipping: AUROC 0.694, accuracy 0.656, sensitivity 0.667, specificity 0.643
2. With clipping to [-2, 2]: AUROC 0.687, accuracy 0.656, sensitivity 0.667, specificity 0.643
3. **Final** (clipping, stronger force-shape weights, |L-R| load term): **AUROC 0.694, accuracy 0.656,
   sensitivity 0.667, specificity 0.643**

The differences between versions are well within the noise of a 32-subject dev set. I picked the final
model on priors, not to fit dev; I used 3 of the 10 dev evaluations. `t.py` is a small sanity script on
synthetic inputs and is not part of the model.
