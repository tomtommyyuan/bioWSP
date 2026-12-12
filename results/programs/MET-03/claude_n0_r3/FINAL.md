# Final model

A linear model (`W0`, `b`; no hidden layer). The score is a weighted sum of 23 standardized log2 metabolite
concentrations. Every weight was set by hand from known physiology. No data was used. The bias is 0, so a sample
at typical levels scores 0. Because the features are centred on the pooled before/after mean, 0 is roughly the
midpoint between the two classes.

## Markers that push the score towards "after exercise" (weight)
- **Anaerobic glycolysis:** lactate (2.0), pyruvate (1.0), alanine (0.6), hydroxyglutarate (0.5),
  2-hydroxybutyrate (0.3), N-lactoyl-phenylalanine (0.3) and glucose (0.2). Blood lactate goes from about 1 mM to
  10–15 mM at exhaustion, which is the largest and most reliable change. It gets the biggest weight even though its
  s is large (2.33 doublings).
- **TCA intermediates that spill into the blood at maximal intensity:** succinate (1.0), malate (1.0),
  fumarate (0.8), 2-oxoglutarate (0.3), citrate (0.2) and cis-aconitate (0.2).
- **Acetyl buffering:** acetylcarnitine (CAR 2:0, 1.0) and propionylcarnitine (CAR 3:0, 0.2) go up.
- **Purine breakdown from ATP turnover:** hypoxanthine (0.7), inosine (0.4) and xanthine (0.3).
- **Sympathoadrenal response:** both norepinephrine features (0.5 each) and cortisol (0.2).

## Markers that push the score towards "at rest"
- Free carnitine (−0.5), because it is used up as acetylcarnitine forms.
- Glutamate (−0.3), because working muscle takes it up.

## Why I expect it to work
After an exhaustive incremental test, a sample taken one minute later shows large, consistent rises in lactate,
TCA intermediates and acetylcarnitine. These rises are usually several standard deviations of the between-person
variation, so even an unfitted sum of the main markers should rank most post-exercise samples above most resting
ones.

## Limitations
- The weights are guesses about effect sizes and were never fitted or tested on real data.
- A missing value is filled with roughly the typical level, so it adds nothing to the score.
- `check.py` passes, but that only confirms the shapes and that the model runs on random inputs. It says nothing
  about the AUROC on the hidden test set.
