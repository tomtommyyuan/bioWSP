# Hand-written imagined-hand classifier

The model uses six baseline-corrected left-minus-right ERD contrasts: mu
and beta at FC3/FC4, C3/C4, and CP3/CP4. Stronger desynchronization in the
left hemisphere gives a negative contrast and supports `right_fist`;
stronger right-hemisphere desynchronization supports `left_fist`.

For each contrast d, its right-fist evidence is clip(-d / c, -1, 1), with
c = 4 dB for mu and 3 dB for beta. The right-minus-left logit is the sum
of these terms weighted by band (mu 0.65, beta 0.35) and site pair
(central 0.50, centroparietal 0.30, frontocentral 0.20). The two logits
are minus and plus half this sum. Twelve ReLU units implement the six
clipping operations exactly in real arithmetic.

The physiological basis is contralateral suppression of sensorimotor
rhythms during imagined hand movement. Central electrodes are closest
to the hand motor areas; nearby pairs and beta provide complementary
evidence. Baseline correction reduces persistent differences between
electrodes and people, and left-right subtraction reduces shared
bilateral changes. Absolute imagery power, midline measurements, and
duplicate per-electrode ERD values have zero weights. Capping each
contrast limits the influence of extreme values in these uncleaned
recordings. The caps correspond to roughly 2.5-fold (mu) and 2-fold
(beta) ratios of the two hemispheres' imagery-to-baseline power ratios.

All constants are hand-selected physiological heuristics. There is no
class-prior bias because the objective is balanced accuracy. Mirroring
the hemispheres negates the score; exactly equal logits select the first
class under the specified class order. No training, fitting, calibration,
randomness, file access, network access, or subprocesses occur in build().

Validation passed: `python3 check.py` accepted the weights and their
synthetic-input outputs; `python3 run.py FILE.py` passed all constructed
trial checks. These check physiological direction, hemisphere symmetry,
resistance to an isolated extreme contrast, invariance to bilateral
changes and unused features, deterministic construction, and feature/class
reordering. They do not estimate predictive accuracy.

No real EEG or scoring feedback is available. Hidden-test accuracy is
unknown; weak or atypical lateralization, noisy baselines, and artifacts
affecting several sites can still cause errors.
