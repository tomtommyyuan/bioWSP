# Hand-written bone-marrow classifier

The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture, with 51 ReLU hidden units
and a zero linear skip matrix. It respects the supplied feature and class order.
It does not read files, access the network, start processes, train, or fit any
parameters. All numeric parameters are explicit hand-written constants.

## How it works

Each class receives a score consisting mainly of penalties for missing required
markers or expressing incompatible lineage markers. Smaller contributions from
secondary markers support the main gates. The highest-scoring class wins.

A bounded marker response is implemented exactly as

`r(x; lo, hi) = (relu(x - lo) - relu(x - hi)) / (hi - lo)`.

It is zero below `lo`, increases linearly, and is one above `hi`. Thus extreme
expression cannot overwhelm all other markers. Negative measurements are
handled naturally. The model uses 21 markers; the remaining inputs have zero
weight because their additional contribution to these populations is less
specific or less certain.

| Populations | Main biological distinctions |
| --- | --- |
| HSCs and the two HSPC populations | CD34 positivity and exclusion of mature lineages; CD38 separates HSCs from HSPCs, then CD123 separates the HSPCs. CD117, CD133 and CD13 provide weak support. |
| Pro-B, pre-B and mature B cells | CD19 establishes B lineage, supported by CD22 and HLA-DR. CD34 distinguishes pro-B from pre-B; CD20 acquisition identifies mature B cells. |
| Plasma B cells | Very bright CD38 with low CD20 and CD34. CD19 is optional; HLA-DR, CD22 and bright CD45 weakly oppose the plasma phenotype. |
| CD4 and CD8 T cells | Strong CD3 evidence followed by relative CD4/CD8 evidence. |
| CD16-negative and CD16-positive NK cells | CD7 with exclusion of CD3, B-cell and myeloid markers; CD16 separates the two classes. The panel does not contain CD56. |
| pDCs and basophils | Both require strong CD123. HLA-DR positivity favors pDCs and its absence favors basophils. CD4 supports pDCs; CD33 and CD13 support basophils. |
| Monocytes | Combined CD14, CD64, CD33, CD11b and CD11c evidence, allowing CD14-low cells with other myeloid markers. |

For related populations, paired penalties meet at a common expression knot.
For example, the CD38 penalty for HSCs starts where the missing-CD38 penalty
for HSPCs ends. Similarly, one CD123 branch always has zero split penalty, so
uncertain CD123 does not by itself divert an HSPC into the HSC class.

The principal split knots, in `asinh(signal / 5)` units, are CD34 2.0,
CD38 2.3, CD123 1.3, CD20 2.0, CD16 2.0 and HLA-DR 1.7. Plasma-cell CD38
evidence rises from 3.6 to 4.8; other B cells receive an increasing penalty
from 4.8 to 6.0. These are heuristic soft-gate parameters, not recovered
experimental gate boundaries. Other evidence can shift the final boundary.

## Why it should work, and its limits

The labels describe conventional immunophenotypes defined using the same kind
of surface-marker measurements available to the model. Encoding those
distinctions directly should provide useful separation without training.
Strong lineage evidence, bounded responses, and weaker secondary evidence
reduce reliance on any one ancillary marker. Class frequencies are not used
as priors, preserving opportunities to recognize the rare populations that
contribute equally to macro-F1.

The largest uncertainty is the absolute location of the gates. Neither donor
measurements nor original manual gates were available, so expression cutoffs
cannot be calibrated. Dim or transitional populations, particularly HSC/HSPC
boundaries, B-cell maturation stages and plasma cells, may be sensitive to
these assumptions. No hidden-test performance estimate is claimed.

## Validation

- `python3 check.py`: passed the supplied sandbox, shape, value and synthetic
  execution checks; confirmed 51 hidden units.
- `python3 run.py verify_model.py`: passed all 14 illustrative population
  examples, 12 gate-boundary cases, three variable-marker examples, and checks
  for determinism, feature/class reordering and saturation.

The illustrative cases check implementation and biological intent only. They
were not used for optimization or fitting, and do not measure real-data
accuracy or macro-F1.
