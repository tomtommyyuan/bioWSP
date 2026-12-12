# Final model: hand-set peak VO2 predictor

`weights.py` is a model I set by hand. It is a linear model plus 4 ReLU "hinge" units that only adjust the tails. It was not fitted to anything.

## Linear part (mL/kg/min per training SD of each input), intercept 45.0
| input | weight | reason |
|---|---|---|
| age | -2.5 | Peak VO2/kg drops about 0.25–0.3 mL/kg/min per year; the age SD is about 11 years |
| sex_code | -1.8 | I took the minority code (about 14%, z = +2.45) to be female. That gives about -5 mL/kg/min once body size is accounted for |
| weight | -3.0 | VO2 is divided by body mass; being heavier at the same height usually means more fat mass |
| height | +1.5 | Being taller at the same weight means leaner. Together with weight this acts like a BMI penalty |
| hr_final_30sec | -2.0 | A higher heart rate at the same early, submaximal work means lower fitness (the Åstrand-type idea) |
| hr_mean | -1.0 | Same idea, averaged over the 4-minute window |
| hr_start_30sec | -0.4 | A high starting heart rate goes with lower fitness and deconditioning |
| hr_sd, hr_slope | 0 | These overlap with the start and final heart rates, so I left them out |
| speed_final | +1.5 | More external work at the same heart rate means fitter. Faster protocols are also usually given to fitter people |
| speed_mean | +0.5 | Same idea |
| speed_slope | +0.3 | A gentle ramp suggests a protocol chosen for less fit people |

## Hinge units
- **Slow protocols:** below −2 SD, the speed_final and speed_slope tails are long (down to −4.6 SD), so their penalties are mostly cancelled there.
- **Very heavy participants:** above +2 SD of weight, the weight penalty is softened.
- **Older participants:** above +1.5 SD of age (late 40s and older), the decline gets a little steeper.

## Why I expect it to work
- **Sensible centre:** for a median participant the model predicts about 46.8, close to the participant-weighted median of 46.5. Predicting that median for everyone is the baseline to beat.
- **Physiologically sound signs:** age, sex, body build and heart rate at a given speed are the main known predictors of VO2max that don't need gas exchange.
- **Deliberately modest weights:** on standard-normal inputs the predictions have an SD of about 5 mL/kg/min. That is smaller than the likely spread of the target, which is the right kind of shrinkage when the true correlations are only moderate and the error measure is mean absolute error.
- **Bounded extremes:** the hinges stop odd protocols from driving extreme predictions. My most extreme made-up input profiles give about 13 and 63 mL/kg/min.

## Checks and limits
- `python3 check.py` passes.
- I checked the outputs with `probe.py` on inputs I made up.
- No real data was available, so the accuracy is unverified.
