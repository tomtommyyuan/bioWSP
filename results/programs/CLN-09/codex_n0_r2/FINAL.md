The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified two-logit model, using 64 hidden ReLU
units and 54 of the 139 protein endpoints. All predictive coefficients were
chosen by hand from biological and treatment knowledge. The published, rounded
protein medians supply the centering constants. No patient data, fitting,
optimization, weight search, or performance feedback was used.

The score combines receptor and assigned-regimen priors with bounded protein
contributions. HR-positive disease starts lower because luminal differentiation
usually reduces complete response to cytotoxic neoadjuvant treatment. HER2
positivity raises the score in this trial, where HER2-positive patients receive
HER2-directed treatment. Regimen adjustments favor platinum-containing
treatment particularly in HR-negative/HER2-negative disease, pembrolizumab in
HER2-negative disease, and effective HER2-directed combinations. The trebananib
adjustment is small. These adjustments describe subjective response expectations
under the assigned regimen; they are not estimates of causal treatment benefit.

For transparency, these are the clinical scores when all protein measurements
equal their published medians. They are score anchors, not measured response
rates or calibrated log odds. Dashes mark subtype/arm combinations not open in
the trial.

| Assigned arm | HR− HER2− | HR+ HER2− | HR− HER2+ | HR+ HER2+ |
|---|---:|---:|---:|---:|
| Control | -1.10 | -1.90 | -0.75 | -1.45 |
| VC | -0.25 | -1.70 | — | — |
| AMG-386 | -1.00 | -1.80 | -0.65 | -1.35 |
| MK-2206 | -0.65 | -1.75 | -0.20 | -1.20 |
| Neratinib | -1.05 | -1.85 | -0.25 | -0.95 |
| Pembrolizumab | 0.10 | -0.50 | — | — |
| Pertuzumab | — | — | 0.05 | -0.50 |
| T-DM1/pertuzumab | — | — | 0.10 | -0.50 |

The largest protein effects reflect estrogen signaling, proliferation, and
HER2 target abundance. ER-alpha total has weight -0.50; Ki-67, cyclin B1, and
cyclin A2 have weights +0.32, +0.18, and +0.13. Each weight multiplies a capped,
median-centered signal. Smaller ER phosphorylation, androgen receptor, cyclin
D1, and mitotic-marker terms add complementary evidence. Proliferation receives
a small additional positive weight within HR-positive disease.

HER2 abundance and phosphorylation contribute positively when clinical HER2 is
positive. Neratinib also enables modest HER2/EGFR activity terms, and the T-DM1
arm receives an additional HER2-abundance term because antibody-drug conjugate
delivery depends on target availability. Weak AKT, MAPK, and alternative
receptor/survival terms encode possible resistance; the AKT contribution becomes
positive under MK-2206. These pathway hypotheses have smaller weights than the
principal receptor and proliferation signals.

STAT1 phosphorylation, HLA class II, and PD-L1 receive modest positive weights,
with additional contributions in the pembrolizumab arm. Multiple antibodies
against related targets share a weight budget. CD3/PD-1/ZAP70/SYK measurements
have only a small combined contribution because laser-captured epithelium is
not a direct measurement of lymphocyte infiltration. Cleaved apoptosis markers
and DNA-damage checkpoint activity also receive small weights. Protein abundance
or phosphorylation is never interpreted as proof of BRCA mutation, homologous
recombination deficiency, mismatch repair deficiency, or PTEN gene loss.

Each protein signal is either one centered endpoint or a weighted mean of
centered endpoints. The weights in a mean sum to one. Signals are clipped to
fixed asymmetric intervals, generally extending from roughly one unit below
the median to 1.5–2 units above it. Thus a very large raw spot intensity has a
limited effect on ranking. Published-median imputation contributes zero up to
the rounding of the provided medians. Missing members of a pathway mean are
not reweighted, which reduces the contribution when fewer measurements are
available. Unused endpoints have zero weights. No missingness indicators or
inferred array labels are used.

The nonlinear construction is exact within the required architecture. For a
centered signal `z`, interval `L < 0 < U`, and binary treatment or receptor gate
`g`,

```
g * clip(z, L, U) = z + relu(L*g - z) - relu(z - U*g).
```

Setting `g = 1` gives an unconditional bounded signal. Each of the 28 protein
terms uses two hidden units. Eight additional units implement clinical binary
interactions as `relu(a + b - 1)`. Treatment gates remain inactive even for
extreme protein inputs; they require no approximate large-bias construction.
The two logits are symmetric, so their difference is the intended score.

This model should extract useful ranking information from established subtype
differences and biological response markers while limiting the influence of
noisy, correlated, or incompletely measured proteins. Its exact weights and
interaction strengths remain unvalidated hypotheses. Array-specific assay
behavior, adaptive trial assignment, treatment discontinuation, and omitted
clinical factors can all limit discrimination. Scores are not calibrated
probabilities, and the zero threshold is a subjective choice.

Validation completed successfully:

- `python3 check.py`: valid shapes, finite arrays, and synthetic inference.
- `python3 run.py validate_model.py`: all 24 clinical anchors, median
  transcription, exact treatment gates, saturation, intended biological
  directions, extreme-input stability, feature/class ordering, and deterministic
  construction passed.

These checks establish implementation behavior only. No patient AUROC,
accuracy, sensitivity, specificity, or predicted-response share was measured.
