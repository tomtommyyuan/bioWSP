# Hand-set monocyte contact-detection model

`weights.py` implements `build(features, classes)` using only numpy and fixed
constants. It returns `W0` (2 x 12), `b` (2), `W1` (20 x 12), `b1` (20), and
`W2` (2 x 20). Feature and class positions are resolved by name. The
`not_detected` logit is zero; the `detected` logit is the ranking score.

## Score and rationale

For standardized log distance `d`, the distance contribution is

```
-1.35*d - 0.35*relu(-d - 1.50) + 0.20*relu(d - 0.50)
```

It always decreases with distance. Its slopes are -1.00, -1.35, and -1.15 in
the short, middle, and long distance regions. Distance receives the strongest
individual effect because genomic proximity increases contact opportunity and
usually detection power. The modest changes in slope are heuristic: CHiCAGO
accounts for distance-dependent background, and this task excludes pairs with
no reads, so a raw polymer contact-decay law should not be treated as an exact
law for this label.

Each mark contributes `coefficient * clip(feature, lower, upper)`:

| Feature | Coefficient | Lower | Upper |
| --- | ---: | ---: | ---: |
| other_end_enhancer_fraction | 0.16 | -1.00 | 2.00 |
| other_end_h3k4me1_fraction | 0.06 | -2.00 | 1.00 |
| other_end_h3k27ac_fraction | 0.04 | -1.00 | 2.00 |
| other_end_h3k4me1_signal | 0.16 | -2.50 | 2.00 |
| other_end_h3k27ac_signal | 0.40 | -2.00 | 2.50 |
| bait_h3k4me1_fraction | 0.04 | -1.25 | 2.00 |
| bait_h3k27ac_fraction | 0.10 | -0.75 | 2.00 |
| bait_h3k4me1_signal | 0.08 | -2.50 | 2.50 |
| bait_h3k27ac_signal | 0.28 | -2.50 | 2.50 |

The score also adds 0.06 for promoter H3K4me1 presence and 0.35 for promoter
H3K27ac presence, with an intercept of -4.00.

H3K27ac strength gets the largest mark coefficients as evidence of regulatory
activity. H3K4me1 provides weaker supporting evidence: all candidate enhancers
already meet both mark criteria, and promoter H3K4me1 is not a direct measure
of transcription. Enhancer overlap coverage and H3K27ac coverage receive a
combined coefficient of only 0.20 because they describe largely redundant
intervals. Coverage can also reflect restriction-fragment geometry, which is
not independently observed here.

Clipping limits the influence of unusually large mark values and reflects
diminishing evidence once a fragment is clearly active. Each clipped term is
implemented exactly with a linear term and two ReLU units; the distance curve
uses the remaining two units. All clipping intervals contain zero, so an
imputed missing promoter signal contributes zero. The presence flags retain
the distinction between a missing peak and a measured peak of mean strength.
This uses the task's stipulated missing-value encoding.

These are deliberately modest activity adjustments to a proximity prior.
They do not establish that an enhancer regulates this particular promoter.
There is no sequence, CTCF orientation, domain boundary, expression, or
assay-bias information with which to infer specific loops more confidently.

## Validation and limits

No examples, contact scores, or held-out feedback were used. No parameters
were trained, fitted, searched, or selected by synthetic performance.
`verify_model.py` checks qualitative behavior on constructed inputs, including
distance ordering, mark saturation, absent-peak encoding, feature/class
reordering, and deterministic finite output. Both allowed validation commands
completed successfully:

- `python3 check.py`: CHECK OK; all array shapes and synthetic execution passed.
- `python3 run.py verify_model.py`: all qualitative behavior checks passed.

The score ranks expected detection in this assay, not physical contact
frequency or causal regulation. AUPRC and AUROC cannot be estimated without
the hidden evaluation. The intercept is an uncalibrated threshold convention;
it does not affect either ranking metric. Neither the sigmoid of the score
nor the fraction with score above zero is calibrated to the training or test
prevalence.
