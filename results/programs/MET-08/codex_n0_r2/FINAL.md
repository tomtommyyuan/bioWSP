# Hand-written serum metabolite model

`weights.py` implements the requested `build(features, classes)` function using
fixed NumPy arrays. Its adenocarcinoma-minus-benign score is

```
score(x) = log(136 / 170) + sum_j c[j] * clip(x[j], -2.5, 2.5)
```

Every coefficient is specified by hand in `weights.py`. There is no training,
optimization, patient-data access, or feedback-based selection. The function is
deterministic, performs no I/O, and locates features and classes by their names.

The model uses 19 metabolites. Two ReLU units for each active metabolite encode
clipping, giving `W0` shape `(2, 27)`, `b` shape `(2,)`, `W1` shape `(38, 27)`,
`b1` shape `(38,)`, and `W2` shape `(2, 38)`. The two logits are minus and plus
half the score in the specified class order.

## Biological rationale

These are directional biological hypotheses, not measured differences in this
cohort. The coefficient magnitudes express relative confidence rather than
estimated effect sizes.

| Metabolites | Hand-written score coefficients | Rationale |
| --- | --- | --- |
| Pyruvate, lactate, alanine, 2-ketobutyrate | +0.50, +0.35, +0.20, +0.20 | Greater glycolytic activity and associated alanine metabolism may increase these circulating products. Transsulfuration supporting antioxidant demand can generate 2-ketobutyrate. These confirmed identities receive the largest combined contribution. |
| Hypoxanthine, xanthine, dihydrothymine | +0.16, +0.12, +0.06 | Nucleotide turnover may increase catabolic products. Salvage, clearance, and specimen handling make the serum direction less certain; the putative pyrimidine identity receives a particularly small weight. |
| Kynurenine, serotonin | +0.30, -0.10 | Increased tryptophan catabolism through the kynurenine pathway is a plausible host immune signal. Lower serotonin is a weaker hypothesis, given its dependence on platelet release during serum preparation. |
| C8, C10:2, C10, C8:1, C10-OH acylcarnitines | -0.16, -0.10, -0.07, -0.10, -0.12 | Altered lipid utilization may deplete circulating medium-chain acylcarnitines. The direction can vary with oxidation and metabolic stress, so the five related features share a moderate total weight. C10 receives less weight because of its unusually broad log-scale variation. |
| 17-Hydroxypregnenolone sulfate, pregnenolone sulfate | -0.08 each | Small contributions for a possible reduction in circulating adrenal steroid sulfates; endocrine variation and putative identities limit confidence. |
| Homo-L-arginine, docosahexaenoic acid | -0.10 each | Weak priors for altered host amino-acid metabolism and depletion of circulating lipid substrate, respectively. These are less specific and have putative identities. |
| 1-Methylnicotinamide | +0.08 | Increased nicotinamide methylation is a plausible cancer-associated signal, but circulating abundance need not follow tumor enzyme expression. |

The other eight coefficients are zero: arabinosylhypoxanthine,
3-chlorotyrosine, cyclohexaneacetic acid, choline sulfate, trimethylamine N-oxide,
ecgonine, ethyl 3-oxohexanoate, and eleostearic acid. Their identities, dietary or
exposure dependence, or direction in malignant versus benign nodules provide
insufficient grounds for a signed contribution. In particular, a generic
inflammation marker may also be elevated in benign nodules.

## Scale and robustness

The supplied inputs are already standardized within each metabolite. The model
does not compare raw peak areas between metabolites or apply a second
standardization. The pooled healthy-serum ratios do not establish the direction
of the malignant-versus-benign difference and were not used to assign signs.

Clipping at a fixed 2.5 standardized units preserves ordinary variation while
limiting individual tail values. This is relevant to a later analytical batch
and to metabolites with broad distributions. It cannot correct arbitrary batch
effects or establish cross-hospital generalization. Modest weights for correlated
and uncertain signals also limit their influence.

The intercept uses the stated training prevalence, 136 malignant and 170 benign
patients. It affects classification at score zero but does not affect AUROC.
Neither the intercept nor the manually chosen score scale establishes calibrated
probabilities.

## Validation and limits

Both permitted validation commands passed:

- `python3 check.py`: valid finite arrays, allowed shapes, and successful
  inference on the supplied random synthetic inputs.
- `python3 run.py verify_model.py`: checks the prior at zero input, intended
  directions on constructed inputs, saturation in both tails for every feature,
  zero-weight features, feature/class reordering, and deterministic construction.

No real-data AUROC, accuracy, sensitivity, or specificity was measured. The
expectation of useful ranking rests on combining several partially independent
metabolic hypotheses. Early tumors may have weak systemic effects, benign
inflammation can resemble malignancy, and tissue pathway activity does not
uniquely determine serum abundance. These uncertainties can make the chosen
directions wrong in this cohort; synthetic checks establish implementation
correctness only.
