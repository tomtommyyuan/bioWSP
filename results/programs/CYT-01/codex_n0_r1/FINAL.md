# Hand-written bone-marrow immunophenotype classifier

`weights.py` implements `build(features, classes)` and returns the requested
NumPy arrays. The model uses 50 hidden ReLU units, a zero linear skip matrix,
and 14 phenotype scores. All parameters are handwritten constants. Construction
is deterministic, uses names to locate inputs and outputs, and performs no file
access, network access, process execution, training, or fitting.

## How the model works

Each pair of hidden units implements a bounded marker membership:

`membership(z) = (relu(z - low) - relu(z - high)) / (high - low)`.

This rises gradually from zero to one. Negative signals contribute no positive
evidence, and very bright signals saturate. Twenty-four memberships describe
individual markers at selected expression levels; a twenty-fifth describes the
sum of CD14 and CD64 as a monocyte anchor. Distinct CD123 memberships accommodate
dim progenitor expression and brighter pDC/basophil expression. Distinct CD38
memberships separate progenitor maturation from plasma-cell brightness.

Each population receives penalties for missing defining markers and expressing
incompatible lineage markers. A few secondary markers contribute small bonuses.
The highest score determines the class. Scores are not calibrated probabilities.

| Population | Main evidence |
| --- | --- |
| CD34+CD38lo HSCs | CD34 positive, CD38 low; weak CD133/CD117 support and CD45RA penalty |
| CD34+CD38+CD123- HSPCs | CD34 and CD38 positive, CD123 negative |
| CD34+CD38+CD123+ HSPCs | CD34, CD38, and CD123 positive |
| Pro-B cells | CD19 and CD34 positive, CD20 low |
| Pre-B cells | CD19 positive, CD34 and CD20 low |
| Mature B cells | CD19 and CD20 positive, CD34 low |
| Plasma B cells | Exceptionally bright CD38, low CD20; penalties for HLA-DR and bright CD45 |
| CD4 T cells | CD3 and CD4 positive |
| CD8 T cells | CD3 and CD8 positive |
| CD16- NK cells | CD7 positive, CD3 negative, CD16 low |
| CD16+ NK cells | CD7 and CD16 positive, CD3 negative |
| pDCs | Bright CD123, HLA-DR and CD4 positive, low conventional myeloid markers |
| Monocytes | CD14 and/or CD64, supported by CD33, CD11b, and CD11c |
| Basophils | Bright CD123, HLA-DR negative, weak CD33/CD13 support |

Cross-lineage penalties distinguish, for example, CD8-positive NK cells from
CD8 T cells and CD4-positive monocytes from CD4 T cells. CD19 separates B-cell
progenitors from the CD34-positive HSC/HSPC populations. Plasma cells do not
require CD19, and monocytes do not require both CD14 and CD64 to be bright.

## Rationale and uncertainty

These marker combinations reflect established hematopoietic phenotypes and the
population names supplied in the task. Bounded contributions limit domination
by a single intense marker. Gradual transitions accommodate dim expression.
The model does not use population frequencies as priors, preserving a chance
for rare populations under the macro-F1 objective.

All cutoffs use the supplied asinh(signal / 5) scale. General positivity ramps
usually begin around 0.6–0.8 and saturate around 1.8–2.4. Specialized ramps
include CD38 maturation at 1.4–3.0, CD20 at 1.4–3.0, progenitor CD123 at
0.5–1.5, and plasma-level CD38 at 3.8–5.4. These are biological heuristics,
not measured donor-specific gates. Combined evidence determines each decision;
the ramp midpoints are not independent hard gates.

The largest uncertainties are donor-specific signal scales, the CD38 low/high
boundary, dim CD123 on progenitors, the CD20 maturation boundary, and plasma-cell
CD38 intensity. CD56 is absent from the panel, so NK identification relies on
CD7 and exclusion markers. Real-data accuracy, precision, recall, and macro-F1
cannot be estimated from the available information.

## Verification

- `python3 check.py` passed: valid arrays, 50 hidden units, and finite synthetic
  outputs.
- `python3 run.py verify_model.py` passed all 14 illustrative phenotypes and
  seven additional marker-overlap/expression-variation examples.
- The same script verified deterministic construction, feature/class ordering,
  the paired-ReLU ramp identity, and finite outputs on negative, zero, and
  bright synthetic inputs.

The illustrative profiles were written manually. They were used only to check
the fixed model's behavior; no weights were fitted or changed using their
results. These checks do not measure performance on actual cells.
