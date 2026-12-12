# Hand-written detected-crossover model

`weights.py` implements a deterministic NumPy model with 48 ReLU units. Every
biological coefficient is specified by hand. There is no training, parameter
search, access to observations, or reconstruction of unavailable scaling data.

The model adds a broad background to a contribution that rises sharply toward
chromosome ends. Male human crossovers are strongly enriched in distal regions;
this is the dominant positional prior. The background declines much more slowly
with distance. A small chromosome-length effect allows slightly higher density
on shorter chromosomes, while limiting overlap with the distance effect.

In the feature order in `features.txt`, the two standardized-input scores are:

| Feature | Background | Distal |
| --- | ---: | ---: |
| GC fraction | 0.45 | 0.32 |
| CpG observed/expected | 0.06 | 0.04 |
| PRDM9 motif hits/Mb | 0.02 | 0.015 |
| Maximum PRDM9 score | 0 | 0 |
| Chromosome length | -0.14 | -0.04 |
| Distance to nearest chromosome end | -0.18 | -2.60 |
| Non-gap fraction | 0.015 | 0.015 |
| Unique100 fraction | 0.06 | 0.06 |

For these scores, `u` and `v`, the prediction approximates
`0.0042 * 2**u + 0.0018 * 2**v`. The network represents each power of two with
fixed linear segments at half-unit knots from -6 to 6. Its ReLU weights follow
directly from the segment slopes of this mathematical function, without fitting
to any examples. The lower tail is constant and the upper tail extends linearly.

GC content receives a moderate positive effect because of its association with
broad-scale recombination. CpG and PRDM9 motif abundance receive much smaller
effects: they overlap with sequence composition and do not directly measure
donor-specific hotspot activity. The best PRDM9 score is ignored because maxima
over such large windows are near saturation and have an uncertain relationship
to event density.

The small positive mappability and non-gap effects express a conservative prior
that better represented regions yield more detected, localizable events. These
features do not measure the assay's surveyable fraction. The model makes no
detectability correction and does not reinterpret the target as a true
recombination rate. It cannot explicitly predict boundary-straddling exclusions,
donor-specific variation, or centromere suppression beyond what the inputs imply.

At the all-zero standardized input, the prediction is 0.006 events per sperm per
reference Mb, close to the supplied training median. This is a rough scale
anchor, not empirical calibration. The primary objective is ranking; actual
hidden-test performance is unknown. Positive predictions also do not imply that
every window must have a detected event.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The former
confirmed valid shapes and finite synthetic outputs. The latter checked
deterministic construction, feature-name ordering, positivity, expected effect
directions, and agreement with the stated analytic prior on synthetic inputs.
These checks provide no evidence about predictive accuracy on real data.
