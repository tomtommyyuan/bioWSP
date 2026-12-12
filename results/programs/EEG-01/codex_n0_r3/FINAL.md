# Hand-written sleep-stage classifier

`weights.py` implements `build(features, classes)` and returns the five
required numpy arrays. It uses 64 hidden ReLU units and a zero linear skip
matrix. All thresholds, votes, and intercepts are written by hand. The
builder performs no training, fitting, file access, network access, or
process execution, and is deterministic.

The classifier adds 32 bounded physiological evidence cues to five initial
stage scores. Each cue measures a feature or an affine combination of
features and increases linearly between two thresholds, saturating outside
that interval. A cue with scalar input z and thresholds a < b is implemented
exactly as

`relu((z - a) / (b - a)) - relu((z - b) / (b - a))`.

Each cue therefore needs two hidden units. Its five manual votes determine
how it affects the class scores. Bounding every contribution prevents one
extreme measurement from producing an arbitrarily large stage score,
although correlated artifacts can still activate several cues.

The main physiological decisions are:

- **Wake:** posterior alpha prominence, fast EEG activity, chin tone near
  the recording median, and strong ocular or muscle activity favor wake.
  Alpha prominence uses neighboring bands to distinguish an alpha peak
  from a general increase in EEG amplitude.
- **N1:** theta replacing alpha, low-amplitude mixed EEG, moderately reduced
  chin tone, and slow eye activity favor N1 when stronger N2, N3, or REM
  evidence is absent.
- **N2:** sigma prominence relative to theta and alpha, appreciable sigma
  amplitude, and sigma above beta favor N2. Delta dominance and occasional
  high-amplitude slow waves supply additional support.
- **N3:** measured high-amplitude slow-wave occupancy is the strongest cue,
  with a softened frontal boundary around the R&K 20% criterion. Posterior
  slow waves and large delta power add support. Fast EEG and active chin
  muscle oppose N3 to help counter movement contamination.
- **REM:** theta-rich EEG, deeply reduced relative chin tone, sustained low
  tone across the epoch, and ocular activity favor REM. A joint affine cue
  combines reduced tone with ocular evidence. Alpha, spindle evidence, and
  high-amplitude slow waves oppose REM.

Absolute `emg_uv` is deliberately unused because its offset differs across
recordings. Relative median and maximum EMG provide the muscle cues. A weak
signal safeguard discourages sleep evidence from nearly absent EEG. The
initial wake preference is modest: copying the large wake prevalence into
strong class priors would conflict with giving all five stages equal
importance under macro-F1. The scores are heuristic, not calibrated
probabilities.

This should provide useful separation because it follows recognizable
stage-defining physiology using the supplied measurements. Its limitations
are substantial: averaged sigma power only indirectly measures spindles;
eye statistics cannot reliably distinguish all eye-movement types; and
there is no temporal context. Quiet wake, N1, and REM are particularly
ambiguous. Age, recording differences, and artifacts may shift the useful
thresholds. No real-data performance claim is possible here.

Validation completed with the permitted commands:

- `python3 check.py` passed shape, value, and synthetic execution checks.
- `python3 run.py sanity.py` passed seven fixed physiological illustrations
  covering all five stages, equivalence of the bounded cues and ReLU
  network, feature/class reordering, absolute-EMG-offset invariance, and
  deterministic rebuilding.

The synthetic illustrations were not used for fitting or a parameter
search. No weights were changed in response to their results. No actual
recordings or labels were accessed, and no accuracy or macro-F1 was measured.
