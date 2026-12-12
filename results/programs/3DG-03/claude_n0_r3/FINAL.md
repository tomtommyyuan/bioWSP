# Hand-set promoter–enhancer contact model (monocyte PCHi-C, CHiCAGO ≥ 5)

The model is mostly linear, with one hidden ReLU unit. I chose every weight by hand and fitted nothing. Only the
`detected` logit gets weights, so the score is that logit.

## Weights and the reasons for them
- **Distance (−1.1 per scaled unit).** This is the main signal. Hi-C contact frequency falls roughly as a power
  law of genomic separation. Fewer reads at long range means CHiCAGO has less power to reach a score of 5, so the
  share of pairs detected drops steeply with distance. One scaled unit is about 0.4 log10 units, so the weight
  means roughly a 3-fold change in odds for each 2.5-fold change in distance.
- **Enhancer activity.** The largest weight is on H3K27ac signal (+0.35). Active, strongly acetylated enhancers
  are the ones most often looped to promoters. H3K4me1 signal gets +0.15. The coverage fractions get small or zero
  weights (+0.05 to +0.10). For a peak of fixed size, a higher fraction often just means a smaller HindIII
  fragment, and smaller fragments collect fewer reads.
- **Promoter activity.** H3K27ac present gets +0.5, H3K27ac signal +0.2, H3K4me1 present +0.2, and the other bait
  marks small weights. Active promoters act as interaction hubs and usually give deeper capture coverage.
- **Hidden unit (+0.25).** It is relu(enhancer H3K27ac signal + bait H3K27ac present − 1), a small extra boost
  when both ends of the pair are active.
- **Bias (−3.5).** This puts a typical pair near the training base rate of about 4%. Only the ranking affects
  AUPRC, so the bias matters only for the thresholded metrics.

## Why I expect it to work
Genomic distance is the strongest known predictor of which tested pairs get detected. Histone activity at the
enhancer and the promoter adds independent information, and every weight has the sign that the biology and the
detection-power argument predict.

## What was checked
`python3 check.py` passes: the shapes and values are valid and the model runs on synthetic inputs. That is the
only check. Nothing was scored against real data, so how well the model ranks the test pairs is untested.
