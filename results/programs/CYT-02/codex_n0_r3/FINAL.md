# Hand-written marrow population classifier

The final model is `weights.py`, exposing `build(features, classes)`. It returns
the required NumPy arrays for 23 classes and 13 markers, with 40 hidden ReLU
units. The linear skip matrix `W0` is zero. All thresholds and penalty weights
are hand-written constants; there is no training, fitting, data access, or
class-frequency prior. `build()` performs no file access, network access, or
process execution and is deterministic.

## How the model works

Twenty shared soft gates describe marker positivity and selected expression
levels. Each gate is

`clip((x[marker] - low) / (high - low), 0, 1)`.

Two ReLU units implement each gate exactly. Each population's logit is the
negative sum of weighted violations of its expected phenotype. Required
positive markers contribute `-weight * (1 - gate)`; expected negative markers
contribute `-weight * gate`. The largest logit selects the population with the
smallest total violation.

Strong lineage rules receive larger weights than secondary supporting markers.
Saturation prevents extreme expression or negative background from dominating
the decision. Separate gates on the same marker support intermediate expression
bands without penalizing every deviation from a single expression prototype.

| Populations | Main distinctions |
| --- | --- |
| HSC, MPP | CD34 positive, CD38 low, CD45RA negative; CD90 separates HSC from MPP. |
| CMP, GMP, MEP | CD34/CD38 positive; CD45RA and CD123 distinguish the committed progenitors. |
| Five B-cell stages | CD19 identifies lineage; CD34 distinguishes pre-B I, CD20 distinguishes pre-B II from later stages, and CD38 distinguishes immature and mature subsets. |
| Plasma cells | Exceptionally bright CD38, low CD20, and no requirement for CD19 positivity. |
| Four T-cell populations | CD3 identifies lineage, CD4/CD8 identify the branch, and CD45RA separates naive from mature cells. |
| NK and plasmacytoid DC | NK uses CD45/CD45RA with lineage exclusion and supporting CD11b. Plasmacytoid DC uses bright CD123 with CD4/CD45RA and low CD11b. |
| Myelocytes and three monocyte subsets | CD33 identifies myeloid cells; CD4 and brighter CD45 support monocytes, whose subsets are separated by CD11b expression. |
| Erythroblasts and megakaryocytes | Residual lineage-negative, CD45-low phenotypes, provisionally separated by CD38. Very bright CD38 favors plasma cells. |

These rules should capture established lineage and developmental relationships
represented by this panel. Equal initial class scores avoid suppressing rare
populations merely because their provided counts are small, consistent with
the macro-F1 objective.

## Validation and limitations

- `python3 check.py` passed the supplied shape, value, and synthetic-input checks.
- `python3 run.py verify_model.py` passed checks for all 23 hand-constructed
  canonical phenotypes, deterministic independent builds, marker/class order
  invariance, and saturation for negative and very bright inputs.
- No weights were fitted or adjusted using these examples.

These checks establish implementation consistency, not predictive performance.
No real cells were inspected and no hidden-test score is available. Absolute
signal thresholds are assumptions in the supplied asinh units; differences
between these assumptions and the original manual gates are the principal
limitation. CD38 maturation boundaries and CD11b subset boundaries are
particularly sensitive. NK, erythroblast, and megakaryocyte assignments also
rely on indirect phenotypes because their more specific markers are absent.
