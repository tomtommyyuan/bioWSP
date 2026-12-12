# Final hand-written model

`weights.py` implements the required NumPy `build(features, classes)` interface
with eight inputs, one output, and three ReLU units. It is deterministic and does
not read files, access the network, launch processes, or train any parameters.

Let `d` be the supplied standardized distance to the nearest chromosome end.
The prediction is

```text
0.006 - 0.0015*d
      + 0.004*max(0, -d - 0.30)
      + 0.008*max(0, -d - 0.70)
      + 0.020*max(0, -d - 1.00).
```

Every number is a hand-written constant. The thresholds are in standardized
units; they do not assume access to the actual training mean or standard
deviation. All seven other input features have zero weights.

## Rationale and limits

Human male meiotic crossovers are strongly enriched toward chromosome ends.
The decreasing convex curve represents a relatively low interstitial density
and a sharper distal increase. Its slope is strictly negative, so its ranking
is exactly the reverse ordering of distance to the nearest end. Windows with
equal distance receive equal predictions. The hinges provide a rough density
scale; they do not improve Spearman correlation over a linear distance score.

The chromosome-end feature also indirectly captures part of the higher
whole-chromosome average density on short chromosomes: a larger proportion of
their sequence lies near an end. Explicit chromosome-length effects, sequence
composition, PRDM9 motif summaries, and reference visibility corrections were
considered as separate biological hypotheses. None improved the dev ranking.
The final model therefore retains the strongest, most transferable prior.

The output is an uncalibrated score on an approximate detected-density scale,
not a corrected recombination rate. The reference masks do not measure the
assay's surveyable denominator. The model cannot resolve donor effects,
centromere-specific suppression, event-localization losses, or differences
among equally distal windows. It can produce negative scores for sufficiently
large synthetic distances outside the intended domain; no clipping is used,
because clipping would introduce additional rank ties.

## Dev evaluations

Nine of the ten permitted evaluations were used. Only the reported aggregate
metrics were observed; no individual real input vectors or targets were read.
All alternatives used manually specified constants, with no optimizer,
regression, gradient steps, or synthetic-data fitting. The dev set was used to
select among the hand-written hypotheses, so these results are not an
independent estimate of hidden-test performance.

All rows share the final model's distance curve. Unmentioned coefficients are
zero. MAE is in events per sperm per reference Mb.

| Call | Additional hypothesis | Spearman | Pearson | R² | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Modest sequence, short-chromosome, and visibility effects | 0.7193 | 0.8068 | 0.5566 | 0.00429 |
| 2 | Stronger GC effect with length and visibility effects | 0.6693 | 0.7706 | 0.5599 | 0.00450 |
| 3 | Length and visibility effects only | 0.7401 | 0.8236 | 0.5418 | 0.00438 |
| **4** | **Distance only; selected final model** | **0.7756** | **0.8249** | **0.5186** | **0.00424** |
| 5 | Positive length correction for chromosome-relative position | 0.7163 | 0.8157 | 0.4274 | 0.00471 |
| 6 | Penalties restricted to low reference visibility | 0.6763 | 0.7784 | 0.4611 | 0.00451 |
| 7 | Positive GC/motif effects with a negative CpG effect | 0.7129 | 0.8044 | 0.5039 | 0.00432 |
| 8 | PRDM9 motif density and maximum-score effects only | 0.7105 | 0.8028 | 0.5053 | 0.00432 |
| 9 | GC modulation restricted to distal enrichment | 0.7704 | 0.8188 | 0.5369 | 0.00420 |

For reproducibility, the additional terms were:

- Call 1: GC `+0.0012`, CpG `-0.00025`, motif density `+0.00015`,
  chromosome length `-0.0009`, non-gap fraction `+0.00015`, and unique100
  fraction `+0.0003`, each multiplying its standardized input.
- Call 2: GC `+0.003`, length `-0.0009`, non-gap `+0.00015`, unique100
  `+0.0003`.
- Call 3: length `-0.0009`, non-gap `+0.00015`, unique100 `+0.0003`.
- Call 4: no additional terms.
- Call 5: length `+0.0015`.
- Call 6: `-0.0015*relu(-unique100 - 0.50)` and
  `-0.0005*relu(-non_gap - 1.00)`.
- Call 7: GC `+0.001`, CpG `-0.001`, motif density `+0.00025`.
- Call 8: motif density `+0.0005`, maximum motif score `+0.00025`.
- Call 9: `0.004*(relu(-d - 0.70 + 0.20*gc) - relu(-d - 0.70))`.

The final implementation restores call 4's mathematical model.
`python3 check.py` passed on the final file: `W0` has shape `(1, 8)`, the hidden
layer has three units, and execution on the supplied synthetic inputs succeeds.
The final file's reported SHA-256 prefix is `50888b889e31`.
