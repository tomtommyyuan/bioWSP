The final model is in `weights.py`. It constructs a deterministic, hand-written
49-unit ReLU model using NumPy. It reads no files, starts no processes, and uses
no data, random numbers, training, or fitting. Feature and class names determine
the array positions. The non-ictal logit is zero and the ictal logit is the score.

The main evidence is an increase relative to the recording's median in line
length, RMS amplitude, and theta, alpha, or beta power. Small changes contribute
nothing; larger changes contribute up to fixed caps. Channel means receive more
weight, while maxima help retain evidence from focal activity. Extra bounded
support rewards band-power increases that exceed the RMS increase, indicating
spectral redistribution rather than amplitude gain alone.

Lower spectral entropy and lower Hjorth complexity support rhythmic seizure
activity. Their contributions are limited by the increase in line length using
`min(activity, rhythmicity) = rhythmicity - relu(rhythmicity - activity)`.
Thus a quiet rhythmic background does not earn an unconditional rhythm bonus.
Modest penalties address disproportionate gamma activity, high mobility, broad
spectra, delta-dominated slowing, very irregular signals, extreme amplitudes,
large differences between channel maxima and means, and near-empty recordings.

These are physiological priors: many seizures produce unusually strong rhythmic
activity, while sleep and artifacts can produce some of the same individual
measurements. Combining evidence and using the recording baseline should help
generalize across patients. All thresholds and coefficients were chosen by hand,
without optimizing against real or synthetic examples. The score offset of -5
is a heuristic flagging threshold, not a calibrated probability or log odds; it
has no effect on AUPRC or AUROC.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The checker accepted the shapes and finite
values. The separate script verified deterministic construction, invariance to
feature/class reordering, and basic qualitative responses on manually specified
inputs. These checks establish no real-data performance.

The illustrative scores expose limitations: background scored -5.770, a
widespread theta seizure-like input 3.759, a focal seizure-like input -0.299,
a fast seizure-like input 2.700, and a muscle-like input -0.890. A large irregular
transient scored 5.166, above the seizure-like examples; the focal example did
not cross the flagging threshold. No coefficients were changed after these
checks. The examples are neither measured EEG nor a representative evaluation.

There is no measured AUPRC, AUROC, sensitivity, specificity, or false-alarm rate.
Four-second channel summaries cannot establish evolution, persistence, spatial
spread, or whether extrema come from the same channel. Weak focal, slow, or fast
seizures may be missed; rhythmic artifacts and large non-ictal bursts may still
rank highly.
