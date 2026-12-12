# Hand-written bone-marrow classifier

`weights.py` provides `build(features, classes)` and returns all five NumPy
arrays for the requested model. It uses 40 shared ReLU units, a zero linear
skip matrix, and 23 class scores. Feature columns and class rows follow the
names supplied to `build`.

Every constant is hand-chosen. Construction is deterministic and does not
read files, access the network, start processes, train, or fit anything.

## How it works

Each class has an expected immunophenotype. Its score is the negative sum
of weighted disagreements with that phenotype. A marker's positive signal
is `clip((x - low) / (high - low), 0, 1)`, expressed exactly as the difference
of two ReLUs. Positive-marker requirements penalize one minus this signal;
negative-marker requirements penalize the signal itself. Two such gates
can specify an intermediate expression band.

The bounded signals prevent extreme expression of a single marker from
dominating the other evidence. Strong lineage markers receive larger
weights than supporting markers. There are no class-frequency priors,
consistent with treating each population equally in macro-F1.

| Populations | Main distinguishing assumptions |
| --- | --- |
| HSC, MPP | CD34 positive, CD38 low, CD45RA low; CD90 distinguishes HSC from MPP. |
| CMP, GMP, MEP | CD34/CD38 positive; CD123 and CD45RA distinguish the progenitor branches. |
| Pre-B I, Pre-B II | CD19 positive, CD20 low, CD38 high; CD34 distinguishes I from II. |
| Immature and mature B groups | CD19/CD20 positive; decreasing CD38 separates immature, mature intermediate, and mature low groups. |
| Plasma cells | Exceptionally bright CD38, low CD20 and CD45RA; CD19 is weak supporting evidence. |
| Four T-cell groups | CD3 with CD4 versus CD8; CD45RA distinguishes the naive and mature labels. |
| NK | Bright CD45, positive CD45RA, and exclusion of other lineages; CD8 and CD11b can vary. |
| Plasmacytoid DC | Bright CD123, CD4/CD45RA positive, and low CD11b. |
| Myelocytes and monocytes | CD33 supports myeloid identity; CD4 and stronger CD33 favor monocytes. CD11b separates the three monocyte groups. |
| Erythroblasts and megakaryocytes | Low CD45 and absence of other lineage markers; assumed lower CD38 for erythroblasts and intermediate CD38 for megakaryocytes. |

For orientation, the chosen CD38 transition midpoints are 1.3 for mature
B low/intermediate, 3.3 for mature intermediate/immature B, and 4.5 for
plasma-cell brightness. The progenitor CD38 midpoint is 2.1. CD11b
transition midpoints are 1.2 and 3.2. These are assumptions on the supplied
asinh scale, not measured donor-specific gates.

## Why this may work, and limitations

The labels were defined using surface-marker expression, and this panel
contains many of the standard markers for those populations. Encoding
lineage exclusions alongside positive requirements should help distinguish
cells sharing a marker, such as CD34-positive progenitors and early B cells.
Intensity bands explicitly represent the named CD38 and CD11b subgroups.

The unknown donor-specific gate locations are the main limitation. NK
identification lacks CD56/CD16, and the erythroblast/megakaryocyte distinction
is particularly uncertain without CD235a, CD41, CD61, or size measurements.
CD45RA alone is also an incomplete description of T-cell maturation.
These rules cannot guarantee optimal macro-F1 or reproduce unspecified
manual gates exactly.

## Validation

- `python3 check.py` passed the supplied sandbox, shape, value, and synthetic
  forward-pass checks; the model uses 40 of the permitted 64 hidden units.
- `python3 run.py model_review.py` passed: all 23 explicitly written
  representative phenotypes select their intended class. Deterministic
  construction, invariance to reordering feature and class names, and
  saturation of marker effects in both tails also passed.
- No real cells were available or inspected. The synthetic examples are
  sanity checks, not training or an estimate of accuracy or macro-F1.
