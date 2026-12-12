# Hand-written EEG seizure score

The final `weights.py` is candidate 2, which had the highest observed dev
AUPRC, **0.0141**, among ten manually specified candidates. Its AUROC was
**0.7360**. The final file was restored exactly to the evaluated version
(SHA-256 prefix `90e48162c461`). No hidden-test results were available.

## Model and rationale

`build(features, classes)` uses feature and class names to assemble deterministic
NumPy arrays: `W0` has shape `(2, 37)`, `b` has shape `(2,)`, and the four-unit
ReLU layer has `W1 (4, 37)`, `b1 (4,)`, and `W2 (2, 4)`. The non-ictal logit is
zero. Every coefficient and threshold is a hand-written constant; the function
does not read files, access a network, start processes, or fit parameters.

The ictal logit starts at -1 and adds these linear contributions:

| Feature | Coefficient |
|---|---:|
| `line_length_mean_rel_db` | 0.50 |
| `line_length_max_rel_db` | 0.15 |
| `theta_mean_rel_db` | 0.20 |
| `alpha_mean_rel_db` | 0.15 |
| `gamma_mean_rel_db` | -0.15 |
| `delta_mean_rel_db` | -0.10 |
| `complexity_mean` | -0.80 |
| `entropy_mean` | -5.00 |

Writing `[z]+ = max(z, 0)`, the hidden layer subtracts:

- `0.25 * [gamma_mean_db - beta_mean_db + 2]+`
- `0.15 * [mobility_mean_hz - 18]+`
- `0.10 * [line_length_max_rel_db - line_length_mean_rel_db - 12]+`
- `0.10 * [48 - line_length_mean_db]+`

The physiological hypothesis is that repetitive ictal discharges can increase
line length and theta/alpha power relative to the recording's usual activity.
Channel means emphasize activity spanning several electrodes; a smaller maximum
term retains some sensitivity to focal activity. Lower complexity and spectral
entropy provide evidence of more regular rhythms. Gamma and delta contrasts
discount muscle activity and slow-wave background, respectively. The additional
penalties reduce scores for very fast activity, unusually isolated line-length
increases, and weak recordings. These are heuristic distinctions: the same
features can occur in seizures, sleep, and artefacts.

The recording-relative measurements provide some adaptation to patient and
recording differences without learned normalization. Amplitude contributions
remain uncapped in the selected model. The fixed bias affects the flagged-window
threshold but not AUPRC or AUROC; scores are not calibrated probabilities.

## All dev evaluations

All ten allowed evaluations were used. Each evaluated candidate passed
`python3 check.py`. Changes were made manually from physiological hypotheses and
aggregate dev feedback, without training, optimization, regression, or access to
individual EEG windows. The dev set contained 70,700 windows, 0.383% ictal, and
29 seizures over approximately 79 hours. Sensitivity and specificity below are
fractions, using `score > 0`.

| Call | Hand-written candidate | AUPRC | AUROC | Sensitivity | Specificity | Flagged | Seizures hit | False alarms/hour (count) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Capped relative rhythmic-power increases | 0.0127 | 0.7760 | 0.181 | 0.9613 | 3.93% | 8/29 | 16.01 (1258) |
| **2** | **Uncapped relative activity; selected** | **0.0141** | **0.7360** | **0.011** | **0.9860** | **1.40%** | **3/29** | **5.96 (468)** |
| 3 | Focal band maxima | 0.0070 | 0.6406 | 0.004 | 0.9674 | 3.25% | 1/29 | 14.17 (1113) |
| 4 | Frequency shift relative to RMS | 0.0034 | 0.4096 | 0.000 | 0.9948 | 0.51% | 0/29 | 3.21 (252) |
| 5 | Slow, high-amplitude discharges | 0.0109 | 0.7935 | 0.089 | 0.9592 | 4.10% | 5/29 | 12.20 (958) |
| 6 | Bounded activation with stronger rhythm constraints | 0.0110 | 0.6893 | 0.070 | 0.9714 | 2.87% | 7/29 | 11.21 (881) |
| 7 | Greater emphasis on low montage-wide entropy | 0.0094 | 0.7580 | 0.085 | 0.9528 | 4.73% | 6/29 | 16.80 (1320) |
| 8 | Absolute band powers plus relative changes | 0.0065 | 0.7047 | 0.004 | 0.9975 | 0.25% | 1/29 | 1.43 (112) |
| 9 | Stronger penalties for broadband increases | 0.0084 | 0.7096 | 0.000 | 0.9986 | 0.14% | 0/29 | 0.74 (58) |
| 10 | Positive beta/gamma evidence for sharp discharges | 0.0137 | 0.7621 | 0.203 | 0.9676 | 3.30% | 9/29 | 13.98 (1098) |

The selected AUPRC is approximately 3.7 times the constant-score dev baseline
of 0.00383, but discrimination remains weak. At the fixed threshold it detected
only 1.1% of ictal windows and touched 3 of 29 seizures, with 5.96 false alarms
per hour. Selection followed the requested AUPRC objective, not threshold
sensitivity or AUROC. The small difference from candidate 10 and selection on
only three dev patients leave substantial uncertainty about unseen patients.
