# Hand-written sleep-stage model

The final model is in `weights.py`. Its `build(features, classes)` returns numpy
arrays for the specified five-class network, with 64 hidden ReLU units. The final
weights match dev evaluation 9 (SHA-256 prefix reported by the checker:
`95821ee158dd`). All thresholds, coefficients, and class offsets were written by
hand. No training, regression, optimizer, or fitting on synthetic examples was
used. Only the permitted aggregate dev reports were inspected; no individual
real examples or labels were available.

## How it works

The model adds 32 bounded pieces of physiological evidence to class-specific
offsets. Each evidence function is

    clip((a @ x - lower) / (upper - lower), 0, 1)

implemented exactly using two ReLUs. Its contribution to each stage is a
hand-written constant. Consequently, one extreme measurement has a bounded
effect on the logits. `W0` is zero; all signal-dependent evidence enters through
the hidden layer. Feature and class names determine the array indexing.

- **Wake:** posterior alpha, fast EEG with sufficient absolute power, elevated
  relative muscle tone, muscle bursts, and large EOG activity relative to EEG.
  The beta rules combine power share and absolute dB power, since a large beta
  fraction of a very small signal is weaker evidence of wakefulness.
- **N1:** theta replacing alpha, residual posterior alpha, low-amplitude EEG,
  slow eye activity, and some remaining muscle activity. Strong spindle and
  slow-wave evidence reduces this score.
- **N2:** sigma prominence relative to alpha, theta, and beta, supported by
  absolute sigma power, posterior delta dominance, and reduced muscle tone.
  These are epoch-level proxies for spindles and synchronized sleep EEG.
- **N3:** measured high-amplitude slow waves, frontal and posterior delta
  activity, and reduced muscle tone. Posterior corroboration and penalties for
  large relative EOG activity reduce confusion between slow EEG and ocular
  contamination of the frontal channel. The slow-wave evidence is graded;
  this is not a literal implementation of the technician's 20% scoring rule.
- **REM:** sustained low relative chin tone, low maximum tone, mixed-frequency
  EEG, and eye activity. Spindle prominence and substantial slow activity
  count against REM.

Raw `emg_uv` is unused because its recording-dependent offset makes a universal
absolute threshold unreliable. Both relative EMG measures and their difference
are used instead. All model construction is deterministic and requires no file
access, network access, or subprocesses.

These rules are motivated by sleep physiology and the supplied measurement
definitions. The dev comparisons guided manual revisions and selection among
the hand-written candidates. The model does not detect individual spindles or
K-complexes, use neighboring epochs, or model sleep-cycle timing. N1 remains the
weakest class because its transitional physiology overlaps with wake, N2, and
REM. Relative EMG still varies in scale across recordings, and bounded evidence
does not eliminate all artifacts. Hidden-test performance has not been measured.

## Dev results

Exactly 10 successful evaluations were used, each covering 65,866 epochs from
the supplied dev split. Values below are the evaluator's rounded outputs.

| Run | Macro-F1 | Accuracy | W F1 | N1 F1 | N2 F1 | N3 F1 | REM F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.4040 | 0.5981 | 0.787 | 0.219 | 0.412 | 0.149 | 0.453 |
| 2 | 0.4717 | 0.7186 | 0.844 | 0.121 | 0.547 | 0.317 | 0.530 |
| 3 | 0.4643 | 0.6824 | 0.846 | 0.209 | 0.419 | 0.378 | 0.470 |
| 4 | 0.5192 | 0.7548 | 0.892 | 0.163 | 0.547 | 0.490 | 0.504 |
| 5 | 0.5355 | 0.7453 | 0.890 | 0.236 | 0.590 | 0.527 | 0.435 |
| 6 | 0.5285 | 0.7504 | 0.902 | 0.221 | 0.516 | 0.535 | 0.469 |
| 7 | 0.5544 | 0.7872 | 0.920 | 0.246 | 0.679 | 0.557 | 0.370 |
| 8 | 0.5797 | 0.7918 | 0.919 | 0.255 | 0.659 | 0.572 | 0.494 |
| **9 (final)** | **0.5947** | **0.8092** | **0.933** | **0.259** | **0.679** | **0.609** | **0.495** |
| 10 | 0.5901 | 0.8055 | 0.932 | 0.257 | 0.655 | 0.603 | 0.503 |

The initial candidate relied too heavily on frontal slow waves. Subsequent
candidates added posterior corroboration, relative EOG evidence, more selective
alpha evidence, and distinctions between muscle bursts and sustained low tone.
Candidate 9 added absolute-power context to the beta-share rules. Candidate 10
increased the N3 and REM offsets but reduced macro-F1, so those two changes were
reverted. No further dev evaluations were made.

Final per-stage metrics:

| Stage | Recall | Precision | F1 |
| --- | --- | --- | --- |
| W | 0.924 | 0.942 | 0.933 |
| N1 | 0.337 | 0.210 | 0.259 |
| N2 | 0.642 | 0.719 | 0.679 |
| N3 | 0.622 | 0.597 | 0.609 |
| REM | 0.484 | 0.506 | 0.495 |

Final confusion matrix (rows are scored stages, columns are predictions):

| Scored / predicted | W | N1 | N2 | N3 | REM |
| --- | --- | --- | --- | --- | --- |
| W | 41825 | 1175 | 1067 | 484 | 723 |
| N1 | 1226 | 1177 | 784 | 27 | 279 |
| N2 | 668 | 1995 | 7053 | 344 | 918 |
| N3 | 50 | 34 | 687 | 1276 | 6 |
| REM | 646 | 1231 | 216 | 6 | 1969 |

## Verification

- `python3 check.py` passed for every evaluated candidate and again for the
  restored final model. Final dimensions: `W0 (5, 28)`, `b (5,)`,
  `W1 (64, 28)`, `b1 (64,)`, `W2 (5, 64)`.
- `python3 run.py verify_weights.py` passed. It checks deterministic arrays,
  unchanged feature/class lists, finite synthetic logits, and equivalent logits
  after reordering the feature and class names. Its synthetic vectors are used
  only to verify these identities, never to adjust weights or measure accuracy.
