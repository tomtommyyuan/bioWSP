# Hand-written detected-crossover density model

The final `weights.py` implements `build(features, classes)` with NumPy arrays,
one linear output and two ReLU hidden units. All constants were written by hand.
The function is deterministic, uses feature names to locate inputs, and performs
no file access, network access, process execution, or fitting.

For standardized chromosome length `c` and distance to the nearest chromosome
end `d`, its score is:

```
0.005 - 0.002*c - 0.0014*d
      + 0.006*max(0, -d - 0.50)
      + 0.020*max(0, -d - 1.00)
```

The other six input coefficients are zero. The thresholds are in training
standard-deviation units; they do not assert particular physical distances.

Male meiotic crossovers are enriched toward chromosome ends, which motivates a
decreasing distance effect that becomes much steeper near an end. The obligation
to form a crossover on most bivalents also motivates greater event density per
physical megabase on shorter chromosomes. Chromosome length is used continuously,
without memorizing individual chromosomes. These broad spatial effects should
transfer to chromosomes absent from the dev set.

Positive GC/motif terms, positive reference-mask terms, an extra short-chromosome
boost, and a weak CpG/motif contrast did not improve dev rank correlation.
Their omission is model selection using aggregate dev scores, not evidence that
sequence composition or detection quality is biologically irrelevant. In
particular, reference mappability does not measure the assay's actual surveyable
length. This model does not attempt a callability correction.

The output is an approximate density score for ranking detected events per sperm
per reference Mb, not a calibrated or corrected recombination rate. No positivity
constraint is imposed, so sufficiently extreme synthetic inputs can yield
negative scores. It does not model donor differences, centromere locations,
boundary-straddling localization intervals, or unknown position-dependent assay
sensitivity directly.

## Dev evaluations

Exactly 10 successful evaluations were used, each on the same 41 dev windows.
No training or test windows, per-window dev values, optimizers, gradients, or
regressions were used. The final model has the same numerical weights as
evaluation 7, which had the highest observed Spearman correlation.

| Eval | Hand-written candidate | Spearman | Pearson | R² | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Initial position, length, GC, motif, and reference-mask prior | 0.6272 | 0.6961 | 0.2940 | 0.00553 |
| 2 | Eval 1 with GC halved and motif coefficient zero | 0.7021 | 0.7598 | 0.2585 | 0.00570 |
| 3 | Eval 2 with GC coefficient zero | 0.7274 | 0.7802 | 0.2100 | 0.00598 |
| 4 | Eval 3 with stronger reference-mask effects | 0.6909 | 0.5145 | 0.1491 | 0.00638 |
| 5 | Eval 3 with both reference-mask coefficients zero | 0.7895 | 0.8067 | 0.2245 | 0.00587 |
| 6 | Eval 5 with stronger negative chromosome-length effect | 0.8128 | 0.8011 | 0.2547 | 0.00613 |
| **7** | **Eval 6 with steeper terminal hinges and lower intercept; final** | **0.8130** | **0.8339** | **0.4261** | **0.00477** |
| 8 | Eval 7 plus extra enrichment for short chromosomes | 0.8015 | 0.8328 | 0.4414 | 0.00482 |
| 9 | Eval 7 plus weak negative CpG and positive motif terms | 0.8038 | 0.8273 | 0.4095 | 0.00485 |
| 10 | Eval 7 with chromosome-length coefficient halved | 0.7963 | 0.8318 | 0.3724 | 0.00480 |

MAE is in events per sperm per reference Mb. Evaluation 8 had slightly better
R², but evaluation 7 was selected for the requested ranking objective. The
0.0002 Spearman difference between evaluations 6 and 7 is small; their dev rank
performance is effectively similar. These are selection-set results, not an
independent estimate of hidden-test performance. The dev chromosomes include
three acrocentrics, whereas the stated test chromosomes do not.

For reproducibility, evaluation 1 used intercept 0.008, length coefficient
-0.0006, distance coefficient -0.0014, GC 0.002, motif 0.0001, non-gap 0.0001,
and unique100 0.0003. CpG and maximum motif score were zero. Its terminal
thresholds were -0.50 and -1.00, with output weights 0.003 and 0.004.
Evaluation 4 changed non-gap to 0.0002 and unique100 to 0.0015. Evaluation 6
changed length to -0.002. Evaluation 7 used the displayed final formula.
Evaluation 8 added `0.0015*max(0, -c - 0.80)`. Evaluation 9 added CpG
coefficient -0.0004 and motif coefficient 0.0002. Evaluation 10 used length
coefficient -0.001.

## Validation

Both final validation commands passed. `python3 check.py` checked the sandboxed
model interface, shapes, finite values, and synthetic predictions.
`python3 run.py verify_model.py` checked hand-computed scores, determinism,
monotonic position and length effects, continuity, invariance to unused inputs,
and feature-name ordering on synthetic inputs only.
