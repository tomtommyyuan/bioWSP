# Hand-written bone-marrow cell classifier

`weights.py` implements `build(features, classes)` and returns the five NumPy
arrays for the requested model. It uses 46 ReLU units, corresponding to 23
bounded marker gates. `W0` is zero; the hidden-layer contributions and class
biases implement the complete classifier. Feature and class positions are
looked up by name.

Each gate rises linearly from zero to one between two hand-chosen thresholds
on the supplied `asinh(signal / 5)` scale. Two ReLU units implement each gate
exactly. Saturation keeps very bright measurements from overwhelming evidence
from several other markers. Different ranges for CD38 and CD123 distinguish
moderate expression from stronger expression relevant to particular classes.

The class scores encode these biological distinctions:

| Populations | Principal evidence |
| --- | --- |
| HSCs and the two HSPC subsets | CD34, with modest CD117/CD133 support; CD38 separates HSCs from HSPCs, and CD123 separates the two HSPC subsets. |
| Pro-B, pre-B, mature B | CD19 with CD22 support; CD34 favors pro-B, whereas increased CD20 and reduced CD38 favor mature B. |
| Plasma cells | Very bright CD38, with penalties for CD20, CD34, and competing lineage markers; CD19 is supportive but not required. |
| CD4 and CD8 T cells | CD3 with CD7 support, then the balance of CD4 and CD8. |
| CD16-negative and CD16-positive NK cells | CD7 with absent competing lineage markers, then CD16. CD8 and CD11b provide modest support. |
| pDCs and basophils | Strong CD123; HLA-DR favors pDCs and its absence favors basophils. CD4 supports pDCs, while CD33/CD13 provide basophil support. |
| Monocytes | Combined CD14, CD64, CD33, CD11b, and CD11c evidence, allowing CD14-dim phenotypes. |

Competing lineage markers subtract from scores. This helps distinguish CD34+
pro-B cells from uncommitted progenitors, CD4+ pDCs or monocytes from T cells,
and CD16+ monocytes from NK cells. Ubiquitous or less decisive markers are
ignored. No class-frequency priors are applied, so rare populations retain
dedicated phenotype scores despite their low abundance.

Every parameter is a fixed biological heuristic. There was no training,
fitting, optimization, or access to measured cells. `build()` is deterministic
and performs no file, network, or process access.

Validation completed:

- `python3 check.py` passed the supplied sandbox, shape, value, and synthetic
  execution checks, reporting a hidden-layer size of 46.
- `python3 run.py validate_model.py` passed 17 illustrative phenotype checks,
  covering all 14 classes plus CD14-dim monocytes, CD19-positive plasma cells,
  and HSCs without CD117/CD133 support.
- The validation script also checked determinism, invariance to feature and
  class ordering, and finite outputs for negative and large synthetic inputs.

These tests establish implementation consistency, not biological accuracy.
The model should benefit from the fact that the labels were gated using these
same kinds of marker measurements. Its main uncertainties are the unknown
antibody-specific signal distributions and the original gating boundaries,
especially for CD38, CD20, and dim CD123/CD34. NK identification is also less
direct because this panel lacks CD56. No real-data macro-F1 or accuracy was
available, and none is claimed.
