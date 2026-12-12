The final model in `weights.py` is development candidate 9, which had the highest observed AUPRC: **0.0223**, with **AUROC 0.8192**. Its restored file was validated by `python3 check.py`, which reported SHA-256 prefix `1a7378167426`, matching the evaluated candidate. It uses a linear term and 10 ReLU units.

The model rewards increases in band-passed line length and RMS amplitude relative to the recording's median. Channel means carry more weight than maxima, while maxima allow localized activity to contribute. Small absolute-amplitude terms help distinguish substantial EEG activity from a large relative change in a weak recording. Relative normalization should reduce differences between patients and recording conditions.

Very large changes are not treated as unlimited seizure evidence. ReLU units cap the positive relative contributions and subtract penalties for unusually large mean amplitudes, extreme maximum-to-mean channel differences, high mobility, and high spectral entropy. These are heuristic ways to suppress movement, electrode, and muscle artifacts in the continuous monitoring stream. Spectral-band powers and Hjorth complexity are unused in the selected model.

The exact score can be written as follows. `Lmean` and `Lmax` denote the absolute line-length dB features; `Rmean` and `Rmax` denote the absolute RMS dB features. A `_rel` suffix denotes the corresponding file-relative dB feature. `M` is mean mobility in Hz, `E` is mean spectral entropy, and `positive(z) = max(z, 0)`.

```text
score = -21
      + 0.40 * min(Lmean_rel, 8)
      + 0.15 * min(Lmax_rel, 12)
      + 0.30 * min(Rmean_rel, 8)
      + 0.15 * min(Rmax_rel, 12)
      + 0.15 * Lmean
      + 0.10 * Rmean
      - 1.00 * positive(Rmean - 42)
      - 0.80 * positive(Lmean - 83)
      - 0.40 * positive(Rmax - Rmean - 12)
      - 0.30 * positive(Lmax - Lmean - 12)
      - 0.40 * positive(M - 15)
      - 12.0 * positive(E - 0.85)
```

Each cap uses `min(x, c) = x - relu(x - c)`, so the score fits the specified architecture exactly: four cap units and six penalty units. The non-ictal logit is zero and the ictal logit equals this score. The returned float64 arrays have shapes `W0=(2,37)`, `b=(2,)`, `W1=(10,37)`, `b1=(10,)`, and `W2=(2,10)`. Feature and class indices are looked up by name. The build function is deterministic and performs no file access, network access, or process execution.

Coefficients and cutoffs were written by hand. Ten aggregate dev evaluations compared the designs below; no window-level data, optimizer, regression, or gradient updates were used. All ten permitted evaluations were consumed. Every evaluation used 70,700 windows, approximately 79 hours, 29 seizures, and 0.383% ictal prevalence. Sensitivity, specificity, flagged share, seizure detection, and false alarms use the evaluator's `score > 0` rule.

| Run | Hand-written design | AUPRC | AUROC | Sensitivity | Specificity | Flagged | Seizures detected | False alarms/h (count) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Linear activity, band changes, rhythmicity | 0.0132 | 0.7638 | 0.011 | 0.9801 | 1.99% | 1/29 | 7.64 (600) |
| 2 | Saturation and spectral/spatial penalties | 0.0118 | 0.7500 | 0.011 | 0.9815 | 1.84% | 1/29 | 6.84 (537) |
| 3 | Stronger low-complexity/low-entropy preference | 0.0077 | 0.6667 | 0.004 | 0.9896 | 1.04% | 1/29 | 4.80 (377) |
| 4 | Relative line length only | 0.0170 | 0.7680 | 0.251 | 0.9699 | 3.09% | 9/29 | 12.96 (1018) |
| 5 | Relative line length plus beta/gamma | 0.0127 | 0.7446 | 0.236 | 0.9594 | 4.14% | 9/29 | 16.77 (1317) |
| 6 | Relative and absolute line length/RMS | 0.0169 | 0.8134 | 0.258 | 0.9644 | 3.65% | 9/29 | 14.68 (1153) |
| 7 | Model 6 with mild artifact penalties | 0.0173 | 0.8153 | 0.258 | 0.9656 | 3.53% | 9/29 | 14.27 (1121) |
| 8 | Greater weight on absolute activity | 0.0138 | 0.7855 | 0.185 | 0.9707 | 2.99% | 9/29 | 15.16 (1191) |
| 9 | Model 7 with stronger saturation/penalties (selected) | 0.0223 | 0.8192 | 0.251 | 0.9732 | 2.77% | 9/29 | 11.84 (930) |
| 10 | Tighter saturation and slow-activity penalty | 0.0216 | 0.8207 | 0.096 | 0.9911 | 0.93% | 7/29 | 5.05 (397) |

Candidate 10 had slightly higher AUROC and fewer false alarms at zero, but candidate 9 was retained because the task's objective is AUPRC. The selected model's threshold results are 25.1% window sensitivity, 97.32% specificity, 2.77% of windows flagged, 9 of 29 seizures with at least one flagged window, and 11.84 false alarms per hour (930 total). The intercept is hand-set; the score is not a calibrated probability.

The final checker passed. `python3 run.py verify_model.py` also passed qualitative checks on constructed examples: a moderate rhythmic activity increase scored 1.850, background -8.100, fast broadband artifact -2.700, isolated electrode artifact -10.400, an extreme slow amplitude excursion -8.150, and a window with no recording channels -71.000. Reordering the feature and class names preserved the score. These examples check intended behavior, not performance on real EEG, and were not used to fit weights.

The observed AUPRC is approximately 5.8 times the dev prevalence baseline, but discrimination remains modest. Strong amplitude penalties can also suppress high-amplitude seizures, and the model has no temporal context or patient-specific adaptation beyond the supplied file-relative features. Results come from the same three dev patients used to compare the manual designs; hidden-test performance is unknown.
