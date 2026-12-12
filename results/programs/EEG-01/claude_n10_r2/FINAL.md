# Hand-written sleep-stage classifier — final notes

Final `weights.py` sha256 prefix: `f4247680d37e` (the model scored in dev evaluation 7).

## What the model does
1. **Linear part (W0, b): Gaussian naive Bayes with one shared spread per feature, written by hand.** For each of
   about 15 features I wrote down a typical value per stage and one spread shared by all stages, based on R&K
   staging knowledge. Each feature then adds `w * (mu_c * x - mu_c^2 / 2) / sd^2` to the logit of class c. Features
   that overlap with others (for example the absolute dB powers) get a weight w below 1 so they are not counted twice.
   The features and the knowledge behind them:
   - chin EMG relative to the recording (`emg_rel_uv`, `emg_max_rel_uv`): W > N1 > N2 ≈ N3 > REM (REM atonia);
   - Pz-Oz alpha share (eyes-closed wake alpha that fades in N1), Fpz-Cz beta share (muscle activity in wake);
   - theta share, both channels (N1 and REM);
   - Fpz-Cz sigma share (N2 spindles);
   - delta shares, both channels, and Fpz-Cz delta dB (N2 and above all N3);
   - slow-wave time share, both channels (N3). Its N3 value is set below R&K's 20%, because Fpz-Cz is a short
     bipolar lead and shows lower amplitude than C4-A1;
   - EOG variance, mobility and kurtosis (wake blinks and saccades, slow rolling eye movements in N1, rapid eye
     movements in REM, a quiet EOG in N2).
2. **Log priors:** W +2.3, N2 +1.0, N1 −0.7, N3 0, REM 0. These are flatter than the true class shares,
   because macro-F1 rewards predicting the small classes; N1 is pushed down because its precision is the weak point.
3. **Hidden ReLU layer (H = 7): fixes the linear model can't make.**
   - The Fpz-Cz slow-wave share stops counting above 0.25 (the model uses min(x, 0.25)), so very large wake
     artefacts don't keep adding N3 evidence.
   - EMG above (recording median − 0.5 uV) counts strongly against N3 and moderately against N2 and REM.
   - Artefact vetoes against N3 (and a little against N2): EMG bursts above the recording median, EOG variance
     above 38 dB, Fpz delta above 31 dB, EOG kurtosis above 3 (blinks and saccades), and Fpz beta above 12 dB
     (broadband muscle or movement noise).

   Most of these were added because in the first evaluation many wake epochs were called N3: the artefacts of
   daytime ambulatory wake look like slow waves in the 0.5–2 Hz band.

## Why it should carry over to the test set
Every number is a physiological prototype or threshold, not a value fitted to data. The vetoes rest on general
signs of artefacts, not on anything particular to the dev persons. The only per-recording normalisation is the EMG
relative to the recording median, which the inputs already include. Still, nine dev evaluations guided about eight
hand edits (mostly priors and veto strengths), so the dev score is probably a bit optimistic for the test set.

## Dev results seen (macro-F1)
| eval | change | macro-F1 |
|---|---|---|
| 1 | linear prototypes only | 0.475 |
| 2 | + Pz delta / slow-wave features, slow-wave cap, EMG unit, priors | 0.531 |
| 3 | + artefact vetoes, W prior 1.8, Pz sigma | 0.563 |
| 4 | Pz sigma removed, EMG-burst veto on N3 only | 0.569 |
| 5 | lower N3 slow-wave prototype (0.22), cap 0.25, kurtosis veto | 0.583 |
| 6 | stronger EMG veto on N3, beta-dB veto | 0.596 |
| **7** | **W prior 2.3 — final** | **0.601** |
| 8 | stronger sigma and delta-dB weights, REM EMG unit (worse, reverted) | 0.580 |
| 9 | weaker delta-dB weight (slightly worse, reverted) | 0.596 |

The final model (eval 7) on dev: accuracy 0.818.
Per-stage F1: W 0.930, N1 0.201, N2 0.721, N3 0.593, REM 0.560.
(Recall/precision: W 0.912/0.948, N1 0.211/0.192, N2 0.730/0.712, N3 0.721/0.504, REM 0.576/0.546.)

Main errors remaining: N1 is confused with W and N2 in both directions; some wake is still called N3 (713 epochs)
or REM (882); REM and N2 are mixed up in both directions.
One dev evaluation was left unused.
