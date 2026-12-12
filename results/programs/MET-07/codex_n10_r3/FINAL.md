# Hand-written cancer-associated muscle-wasting model

The final model is in `weights.py`. Its `build(features, classes)` function
returns deterministic NumPy arrays and performs no file access, network access,
process execution, training, or fitting. All coefficients were written before
the first dev evaluation. Dev scores selected one of six predefined biological
hypotheses; the selected candidate's coefficients were not subsequently changed.

The selected hypothesis is **amino-acid release**: muscle proteolysis and reduced
anabolic utilization can increase circulating branched-chain amino acids and
alanine, even while inflammation and tumour/immune demand deplete other
substrates. The score also incorporates muscle mass, myofibrillar turnover,
ketogenesis, and glycolytic metabolism. These are biological hypotheses rather
than measured effect sizes or universal directions of change in cachexia.

For the supplied class order, the model computes

```
score = log(31 / 16) + sum(weight[name] * clip(x[name], -2.5, 2.5))
logits = [-score / 2, score / 2]
```

Inputs are already standardized by the supplied pipeline. Each coefficient is a
score contribution per standardized unit within the clipping interval. The
intercept, approximately 0.6614, uses only the stated training class counts and
does not affect ranking. It is not a fitted probability calibration.

| Metabolite | Weight | Biological rationale for the chosen direction |
|---|---:|---|
| Histidine | -0.40 | Inflammation-associated depletion |
| Tryptophan | -0.35 | Inflammatory tryptophan consumption |
| Glutamine | -0.25 | Tumour, immune, and gluconeogenic substrate demand |
| Alanine | +0.25 | Muscle amino-acid release and glucose-alanine cycling |
| Valine | +0.30 | Proteolytic release and impaired anabolic utilization |
| Leucine | +0.30 | Proteolytic release and impaired anabolic utilization |
| Isoleucine | +0.30 | Proteolytic release and impaired anabolic utilization |
| Lysine | +0.15 | Additional protein-breakdown signal |
| Tyrosine | +0.15 | Additional protein-breakdown signal |
| Creatinine | -0.40 | Lower creatinine generation with reduced muscle mass |
| Creatine | +0.35 | Altered muscle creatine turnover and release |
| tau-Methylhistidine | +0.30 | Myofibrillar protein breakdown |
| 3-Hydroxybutyrate | +0.20 | Energy deficit and ketogenesis |
| Acetone | +0.10 | Supporting ketogenesis signal |
| Lactate | +0.25 | Glycolytic flux and Cori-cycle activity |
| Glucose | +0.15 | Insulin resistance and hepatic glucose production |

The other 47 features have zero weight. Correlated ketones share a modest total
weight, and the three branched-chain amino acids receive equal weights. Dietary
and microbial metabolites with less specific interpretations are omitted.
Renal function, diet, tumour biology, and treatment can affect these markers;
the model combines several pathways rather than treating any one marker as
diagnostic. Serum concentration is a balance of release, uptake, and clearance,
so the competing depletion hypotheses were also considered explicitly.

The required architecture implements clipping exactly with two ReLU units per
active metabolite: `x - relu(x - 2.5) + relu(-x - 2.5)`. Thus `W0` has shape
`(2, 63)`, `b` has shape `(2,)`, `W1` has shape `(32, 63)`, `b1` has shape
`(32,)`, and `W2` has shape `(2, 32)`. The fixed 2.5-standard-deviation limit
reduces the influence of extreme individual concentrations. Features and
classes are addressed by name.

All observed dev results are below, in evaluation order. There were 15 dev
patients: nine wasting and six not wasting. Threshold metrics use `score > 0`.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Integrated depletion/turnover/energy hypothesis | 0.0370 | 0.5333 | 0.889 | 0.000 | 93.3% |
| 2 | Amino-acid release; selected | **0.9815** | **0.8667** | **0.889** | **0.833** | **60.0%** |
| 3 | Amino-acid depletion | 0.0556 | 0.3333 | 0.556 | 0.000 | 73.3% |
| 4 | Muscle turnover | 0.1296 | 0.6000 | 1.000 | 0.000 | 100.0% |
| 5 | Inflammatory depletion | 0.0556 | 0.4667 | 0.778 | 0.000 | 86.7% |
| 6 | Energy deficit | 0.4074 | 0.5333 | 0.889 | 0.000 | 93.3% |
| 7 | Final file; unchanged selected coefficients | **0.9815** | **0.8667** | **0.889** | **0.833** | **60.0%** |

The final threshold predictions correspond to eight true positives, five true
negatives, one false positive, and one false negative. Seven of the ten allowed
dev evaluations were used. No individual patient data were accessed, and no
optimizer, regression, gradient procedure, or synthetic-data fitting was used.
The dev comparison supports the selected composite score in this small sample;
it does not establish the contribution or causal direction of individual
metabolites. Selection among six hypotheses can make the dev result optimistic,
and hidden-test performance remains unknown.

`python3 check.py` passed for the final file, including shape/value checks and
execution on random synthetic inputs. The final checker and dev evaluation both
reported `weights.py` SHA-256 prefix `9d5fa5966696`. The final source was not
modified after these checks.
