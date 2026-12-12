# Final hand-written serum-metabolite model

`weights.py` implements a deterministic linear model with NumPy. There is no
hidden layer, training, optimizer, data-dependent parameter estimation, file
access, network access, or subprocess call in `build(features, classes)`.
Features and output classes are mapped by name. It returns finite float64
arrays `W0` of shape (2, 27) and `b` of shape (2,).

For the supplied class order, the score is

```
score = log(136 / 170) + sum_j c[j] * x[j]
logits = [-score / 2, score / 2]
```

The intercept is the supplied training prevalence's log odds, approximately
-0.22314. It does not affect AUROC. The score is a ranking heuristic; its
logistic transform is not a calibrated malignancy probability.

## Biological rationale

The main hypothesis combines higher circulating pyruvate, lactate and
2-ketobutyrate with lower medium-chain acylcarnitines, reflecting altered carbon
handling and fatty-acid utilization. These are serum-level hypotheses, not a
claim that intracellular tumor flux directly determines serum abundance.
Related acylcarnitines share a moderate total weight, and decanoylcarnitine gets
less weight because its supplied distribution has especially large variability
and a long low-abundance tail.

Auxiliary hypotheses include circulating amino-acid and steroid depletion and
greater nucleotide turnover. They receive a fixed one-half confidence discount
relative to a broader manually specified model because diet, host physiology,
platelet release and uncertain annotations can dominate these measurements.
Kynurenine's negative sign represents a circulating-depletion hypothesis; its
direction is not a universal implication of cancer-associated IDO activity.
Ecgonine, cyclohexaneacetic acid and ethyl 3-oxohexanoate receive zero weight
because a transferable biological direction is insufficiently supported.

The resulting effective score coefficients per standardized input unit are:

| Feature | Coefficient |
|---|---:|
| Alanine | -0.375 |
| 2-Ketobutyric_acid | 0.350 |
| Pyruvic_acid | 0.750 |
| Lactic_acid | 0.250 |
| Hypoxanthine | 0.125 |
| Xanthine | 0.100 |
| 17-Hydroxypregnenolone_sulfate | -0.125 |
| Pregnenolone_sulfate | -0.125 |
| Dihydrothymine | 0.075 |
| Octanoylcarnitine_(C8) | -0.350 |
| Decadienoylcarnitine_(C10:2) | -0.200 |
| Decanoylcarnitine_(C10) | -0.150 |
| Octenoylcarnitine_(C8:1) | -0.200 |
| 3-hydroxydecanoylcarnitine_(C10-OH) | -0.300 |
| Arabinosylhypoxanthine | -0.050 |
| Kynurenine | -0.250 |
| Serotonin | -0.175 |
| Homo-L-arginine | -0.125 |
| 3-Chlorotyrosine | 0.025 |
| Cyclohexaneacetic_acid | 0 |
| Choline_Sulfate | -0.050 |
| Trimethylamine_N-oxide | -0.100 |
| 1-Methylnicotinamide | 0.075 |
| Ecgonine | 0 |
| Docosahexaenoic_acid_(C22:6) | -0.100 |
| Ethyl_3-oxohexanoate | 0 |
| Eleostearic_acid_(C18:3) | -0.050 |

No second normalization or healthy-reference correction is applied: the inputs
already include the supplied batch reference and training standardization.
Pooled healthy-reference ratios are not class-specific effect estimates.

## Development evaluations

Exactly 10 successful calls to `python3 eval_dev.py` were used. All coefficient
values and candidate rules were specified manually; only aggregate evaluator
metrics were observed. Candidate 9 was selected and restored exactly, with
source SHA-256 prefix `bf2db65dbaa6`.

| Call | Manually specified candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted adenocarcinoma |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial glycolysis/turnover plus circulating-depletion model | 0.7509 | 0.7692 | 0.567 | 0.851 | 26.9% |
| 2 | Reverse four nucleotide-related directions | 0.7333 | 0.7596 | 0.533 | 0.851 | 26.0% |
| 3 | Initial model with alanine and kynurenine depletion | 0.7820 | 0.8269 | 0.667 | 0.892 | 26.9% |
| 4 | Emphasize pyruvate relative to alanine; weaker lactate | 0.7874 | 0.7596 | 0.567 | 0.838 | 27.9% |
| 5 | Candidate 4 with acylcarnitine accumulation | 0.6050 | 0.6923 | 0.467 | 0.784 | 28.8% |
| 6 | Candidate 4 without proposed production markers | 0.6788 | 0.6538 | 0.500 | 0.716 | 34.6% |
| 7 | Only three organic acids and five acylcarnitines | 0.7613 | 0.7500 | 0.467 | 0.865 | 23.1% |
| 8 | Candidate 4 with fixed clipping at +/-2 | 0.7793 | 0.7692 | 0.600 | 0.838 | 28.8% |
| **9** | **Candidate 4 with auxiliary coefficients halved; final model** | **0.7878** | **0.7981** | **0.600** | **0.878** | **26.0%** |
| 10 | Organic-acid, acylcarnitine and nucleotide-related markers only | 0.7581 | 0.7500 | 0.533 | 0.838 | 26.9% |

For the final model, these rounded metrics correspond to 18 true positives,
12 false negatives, 65 true negatives and 9 false positives among the 104 dev
patients. Selection follows AUROC, the requested objective, rather than accuracy.
The 0.0004 AUROC difference between candidates 9 and 4 is approximately one
positive/negative pair and should not be interpreted as a meaningful improvement.

`dev_results.md` records the candidate definitions and results. Dev selection
can make the reported performance optimistic; another hospital and later batch
may behave differently. No hidden-test results were available.

## Verification

The final source was restored to the exact evaluated candidate 9.
`python3 check.py` passed, confirming the source hash `bf2db65dbaa6`, arrays of
the required shapes, finite values and successful synthetic inference.
