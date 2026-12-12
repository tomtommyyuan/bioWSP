# Final model

`weights.py` contains the equal-site linear model from dev evaluation 5, restored exactly (reported SHA-256 prefix `3b0f61771b0a`). Its patient-equal dev AUPRC was **0.5183**, the highest of the 10 manually designed candidates evaluated. Its unweighted dev AUPRC was **0.5281**.

`build(features, classes)` returns numpy arrays `W0` of shape `(2, 40)` and `b` of shape `(2,)`. There is no hidden layer. Feature and class positions are resolved by name. All parameters are hand-set constants; construction is deterministic and performs no file access, network access, process execution, training, or fitting.

The absent-class logit is zero. The present-class logit is -1.20 plus the mean of four site scores, using these same coefficients at AV, PV, TV, and MV:

| Summary | Within-site coefficient |
| --- | ---: |
| Recorded mask | 0.00 |
| Envelope autocorrelation, 0.25–1.5 s | +1.00 |
| Envelope coefficient of variation | -0.50 |
| Power fraction, 120–200 Hz | +0.20 |
| Power fraction, 200–400 Hz | +0.35 |
| Power fraction, 20–60 Hz | -0.10 |
| Power fraction, 400–800 Hz | +0.05 |
| Power fraction, 60–120 Hz | -0.05 |
| Spectral entropy, 20–800 Hz | +0.10 |
| Zero crossings per second | +0.05 |

Each coefficient is divided by four in `W0`. The intercept approximates the supplied training class log-odds and has no effect on ranking. The score is not a calibrated probability.

## Acoustic rationale

A murmur can add sustained sound between the principal heart sounds, reducing envelope variation, and can add power in the middle and upper frequency bands. Repetition with the cardiac cycle supplies supporting evidence that the sound is physiological rather than irregular interference. Autocorrelation alone is not specific to a murmur; this model combines it with envelope shape and weaker spectral cues. The highest frequency band receives little weight because noise can also increase its power.

Equal site weights pool the available summaries without assuming a particular valve lesion. Recording masks receive no direct weight: collection availability is not treated as evidence of a murmur. Missing sites retain the supplied median-imputed summaries; the model does not renormalize by the number of recorded sites.

## All dev results

Each evaluation covered 172 visits from 163 people. Candidates were hand-specified from acoustic reasoning and compared using the reported aggregate metrics; no observations or individual predictions were accessed, and no optimizer, regression, or gradient updates were used.

| Evaluation | Candidate | Patient-equal AUPRC | Unweighted AUPRC |
| --- | --- | ---: | ---: |
| 1 | Broad acoustic linear model | 0.3108 | 0.3074 |
| 2 | Spectrum-focused linear model | 0.1964 | 0.1882 |
| 3 | Stronger envelope cues with modest spectral evidence | 0.5035 | 0.5152 |
| 4 | Envelope variation, weak regularity, and entropy | 0.4528 | 0.4664 |
| **5** | **Regularity-led linear model with envelope and spectral cues; final** | **0.5183** | **0.5281** |
| 6 | Candidate 5 blended with capped positive site evidence; 8 ReLUs | 0.5108 | 0.5212 |
| 7 | Regularity and envelope variation only | 0.4936 | 0.4825 |
| 8 | Candidate 5 with AV/PV/TV/MV weights 0.15/0.35/0.25/0.25 | 0.5148 | 0.5244 |
| 9 | Candidate 5 with extreme feature values capped; 48 ReLUs | 0.5178 | 0.5274 |
| 10 | Candidate 5 blended with agreement between envelope cues; 4 ReLUs | 0.5111 | 0.5210 |

All 10 permitted dev evaluations were used. The small differences among the strongest candidates should not be interpreted as reliable generalization gains: the dev set has only 29 murmur-positive visits and was used for model selection. Hidden-test performance was not measured.

## Verification

- `python3 check.py` passed on the restored final model and reported the same hash prefix as evaluation 5.
- `python3 run.py verify_weights.py` passed constructed-input checks for determinism, intended acoustic directions, zero mask weight, and correct feature/class name lookup under reordering.
- Synthetic checks used no fitting and no real data.
