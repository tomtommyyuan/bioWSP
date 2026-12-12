The final model is in `weights.py`. It returns the specified NumPy weight
arrays with 64 ReLU units. Every parameter is hand-set; there is no training,
fitting, randomization, file access, network access, or process creation in
`build()`. Feature and class positions are resolved by name. The MI logit
contains the score and the other logit is zero.

The model emphasizes persistent QRS changes because the target includes old
infarct interpretations:

- A contrast `-Q_Amp - a * R_Amp` detects disproportionately negative Q
  amplitudes when the main deflection is positive, or a small initial positive
  deflection when the main deflection is negative. This accounts for ECGdeli's
  signed dominant-deflection convention. It is an amplitude proxy, not a
  measurement of pathological Q-wave duration.
- Inferior, anterior/septal, and lateral lead groups supply additional support.
  Isolated findings in III or V1 receive little weight. Regional averages
  encourage spatial agreement but do not enforce a strict two-lead criterion.
- Small positive amplitudes in V2–V4 support loss of anterior activation.
  Positive Q or R values can supply that activation, accommodating the change
  in which ECGdeli feature represents the positive deflection. The sum of their
  capped positive parts approximates this amplitude; it is not an exact maximum.
- Regional T inversion and ST contrasts make smaller contributions. ST values
  are centered using only medians published in `TASK.md`; no conventional
  J-point interpretation is assumed for the Gaussian-fit measurements.
- Long QRS duration weakens QRS evidence. Marked QRS widening and a high-voltage
  chest-lead pattern also receive limited penalties for conduction disturbance
  and hypertrophy. Duration thresholds respect the supplied 160 ms median.

Each contribution is bounded using two ReLUs, so an extreme measurement cannot
grow without limit. The linear branch is zero. P-wave measurements, heart
axis, RR, QT, S amplitudes, and other unused inputs have zero weights because
they offer less direct evidence for this interpretation with the available
measurements. The baseline score is -2 before evidence contributions; this is
a fixed heuristic offset, not a calibrated probability or fitted threshold.

These rules should rank records with regional scar-like QRS changes above
records with preserved anterior activation and only nonspecific repolarization
changes. They cannot reliably distinguish infarction from all conduction,
hypertrophy, low-voltage, or lead-placement mimics. Isolated posterior and
subendocardial patterns are less directly represented, and absent Q-wave
durations and raw waveforms limit specificity.

Validation passed with both `python3 check.py` and
`python3 run.py model_checks.py`. The latter checks deterministic construction,
feature/class reordering, finite
bounded outputs, and qualitative behavior on explicitly constructed patterns.
These checks do not measure AUROC, AUPRC, or clinical performance; no real data
or scoring feedback is available, and no parameters are fitted to these cases.
