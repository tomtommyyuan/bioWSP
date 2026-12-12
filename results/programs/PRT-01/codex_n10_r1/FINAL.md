# Hand-written peptide retention model

The final model is `weights.py`, restored to the version scored in dev
evaluation 9 (reported SHA-256 prefix `ee740eaae36a`). Its dev MAE was
**3.022 minutes**, the lowest of the ten evaluations. No peptide data were
read, and no optimizer, regression, gradient steps, or numerical fitting
were used. All coefficients and revisions were written manually using
chromatographic reasoning; aggregate dev scores were used to compare them.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays for the specified
linear model plus seven ReLU units. It resolves feature positions by name and
performs no file access, networking, or process creation.

The initial retention score `s` adds approximate SSRCalc-style C18 residue
coefficients, with separate corrections for the first and last residues.
Leucine, isoleucine, phenylalanine, tryptophan, methionine, and valine strongly
increase retention. Polar residues contribute little or negatively. Cysteine
receives a small coefficient appropriate to its carbamidomethylated form.
These are approximate literature-informed coefficients, not a complete
implementation of SSRCalc or an assertion that its reference scale equals
this task's calibrated minutes.

The score additionally subtracts four units for each basic residue except
a C-terminal lysine or arginine. Those terminal residues already have their
own coefficients. This represents the hydration of extra protonated sites
under acidic conditions with relatively weak formic-acid ion pairing.

Writing `r(z) = max(z, 0)` and peptide length as `L`, the final prediction is:

```text
8 + s
  - 0.27 r(s - 20) - 0.18 r(s - 30) - 0.40 r(s - 80)
  + 0.40 r(10 - s) + 0.60 r(-5 - s)
  - 0.50 r(L - 20) - 0.80 r(8 - L)
```

This continuous conversion to minutes compresses the high-retention end
of the gradient and flattens the very polar end. Before the length corrections,
the curve has a lower plateau of nine minutes. The length terms approximate
the departure from residue additivity for very short and long peptides.
Mass, Kyte-Doolittle hydropathy, and the redundant acidic/aromatic counts
receive zero direct weight: the residue coefficients already express the
chosen chemistry, including the strong retention of aromatic residues that
Kyte-Doolittle hydropathy alone does not describe well.

## All dev results

Each evaluation used 17,774 dev peptides. Changes in each row are relative to
the preceding row, except where explicitly restored.

| Eval | Manual change | MAE (min) | RMSE | R² | Spearman | Pearson |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Residue score, simple terminal corrections, saturation, length terms | 4.839 | 6.182 | 0.7323 | 0.9139 | 0.8998 |
| 2 | Stronger score compression and long-peptide correction | 4.359 | 5.610 | 0.7795 | 0.9154 | 0.8985 |
| 3 | Additional compression above score 80 | 4.353 | 5.604 | 0.7800 | 0.9154 | 0.8989 |
| 4 | Residue-specific terminal coefficient tables | 4.233 | 5.490 | 0.7888 | 0.9156 | 0.9004 |
| 5 | Two-unit penalty for extra basic sites | 3.429 | 4.723 | 0.8437 | 0.9406 | 0.9237 |
| 6 | Four-unit penalty for extra basic sites | 3.211 | 4.692 | 0.8458 | 0.9503 | 0.9299 |
| 7 | Low-score plateau; long-peptide correction reduced to 0.50 | 3.134 | 4.548 | 0.8551 | 0.9505 | 0.9329 |
| 8 | Baseline increased from 8 to 10 minutes | 3.262 | 4.378 | 0.8657 | 0.9505 | 0.9329 |
| **9** | **Baseline restored to 8; gradual flattening of low scores** | **3.022** | **4.416** | **0.8634** | **0.9504** | **0.9378** |
| 10 | Extra penalties of 3 for K/H and 5 for R | 3.104 | 4.452 | 0.8612 | 0.9475 | 0.9348 |

Evaluation 9 was retained because MAE is the stated objective. Evaluation 8
had a slightly lower RMSE but a higher MAE. All ten allowed evaluations were
used; the hidden test set was not evaluated.

## Validation and limitations

The final model was checked with `python3 check.py` for valid shapes, finite
weights, sandbox compatibility, and execution on synthetic inputs.

The representation lacks internal residue order, local hydrophobic clusters,
and conformation, so peptides with identical descriptors necessarily receive
identical predictions. The length corrections and conversion to minutes are
approximations. Dev performance was used for model selection and does not
establish the hidden-test error.
