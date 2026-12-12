# Final model: hand-set, capped linear score for parkinsonian gait

No training or fitting was done. Every weight is a constant picked from published findings on parkinsonian gait.
Left and right features get the same weight.

## Score
score = 0.80 (bias) + Σ wᵢ · min(xᵢ, 2.5)

| feature (per foot, or asymmetry) | weight | reason |
|---|---|---|
| `stride_cv` | +0.80 | Stride-to-stride variability goes up in PD. This is the most consistent marker (Hausdorff et al.). |
| `stance_fraction` | +0.45 | PD shortens the swing phase and lengthens double support, so the stance share goes up. |
| `stride_time_asymmetry` | +0.35 | Left-right coordination is worse in PD (Plotnik et al.). PD often starts on one side. |
| `stance_fraction_asymmetry` | +0.30 | Same reason as above. |
| `stride_mean_s` | +0.20 | At usual pace this is about the same or slightly longer in PD, so it gets a small weight. |
| `normalized_force_p95` | −0.30 | The force curve is flatter in PD: a weaker heel strike and push-off give a lower peak. |
| `normalized_force_iqr` | −0.20 | A flatter force curve also means a smaller force swing. |
| `normalized_mean_load` | 0 | I don't expect it to point either way. |

## How it is built
- **Linear part (`W0`, `b`):** the PD logit gets +w/2 and the control logit gets −w/2, so the score
  (logit[PD] − logit[control]) is Σ w·x plus the bias. The bias of ±0.40 gives a score of about +0.08 for a
  subject at the training medians. That matches the 58/41 PD-to-control prior, so the cutoff at 0 stays sensible.
- **Hidden layer (H = 8):** there is one ReLU unit for each input with a positive weight. Each unit fires when
  the input goes above +2.5 SD and cancels anything beyond that point. The inputs have long upper tails (the
  99th percentile reaches about +4 SD), so this stops one artefactual feature, such as a stride CV inflated by
  a few missed steps, from deciding the whole score on its own.

## Why I expect it to work
The weights are spread over several separate, well-established signs of PD: rhythm variability, longer double
support, asymmetry and a flattened force curve. Because no single feature carries the score, a noisy or
miscalibrated feature does limited damage. AUROC only depends on the ranking, so getting the signs and rough
sizes right is what matters most. The main uncertainty is the two force features. Their meaning depends on how
the force was normalized, so I gave them modest weights.

## Checks
`python3 check.py` passes. `probe.py` is a hand-written test on made-up inputs and does no fitting. It confirms
that a subject at the medians scores about 0, a subject with high variability and long stance scores strongly
as PD, and an extreme outlier is capped.
