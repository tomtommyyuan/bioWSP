# Hand-written early embryonic lethality model

The final model in `weights.py` is linear. Its score is the logit for
`before_e9_5` minus the logit for `later_window`. It uses the supplied
standardized features with these fixed coefficients:

| Feature | Score coefficient |
|---|---:|
| `avana_crispr_mean` | -1.00 |
| `log1p_tpm_brain_cortex` | -0.12 |
| `log1p_tpm_transformed_fibroblasts` | +0.16 |
| `log1p_tpm_ovary` | +0.08 |
| `log1p_tpm_testis` | +0.03 |
| `log1p_paralogues_30aa` | -0.10 |
| `log1p_transcript_length_max` | 0.00 |
| `measured_adult_tpm_panel` | 0.00 |
| `measured_transcript_length` | 0.00 |

The intercept is zero. `W0` assigns half of each score coefficient to the
early class and its negative half to the later class; `b` is zero. There is
no hidden layer. Feature and class positions are resolved by name.

## Biological reasoning

All compared knockouts are lethal before weaning. The model ranks the timing
of that lethality, not whether a gene is lethal at all.

A more negative Avana proliferation score indicates a stronger requirement
for the gene in cultured human cells. Fundamental cellular processes such as
translation, DNA replication, and cell division are also needed during rapid
early embryonic growth. This supports a strong negative Avana coefficient.
Cell-line essentiality remains a proxy: maternal products, tissue-specific
requirements, and extraembryonic defects can change the actual death window.

Paralogues may supply partial functional compensation and postpone failure.
Their small negative coefficient reflects this possibility without treating
sequence similarity as proof of compensation. This also allows an early
cellular requirement to dominate even when a gene has several paralogues.

Adult expression has deliberately weaker coefficients. The expression term
can be written as `0.12 * (fibroblasts - cortex) + 0.04 * fibroblasts +
0.08 * ovary + 0.03 * testis`, using the standardized channels. This encodes
a modest preference for general cellular and proliferation-associated
expression over relative enrichment in adult cortex. These are adult human
measurements, not embryonic expression; ovary and testis are not direct
measures of maternal provisioning or developmental stage.

Transcript length is excluded from the final score: its proposed connection
to compact housekeeping genes was indirect and did not help on dev.
Measurement masks receive zero weight because missingness itself supplies no
biological timing prior. Median-filled expression therefore contributes its
near-typical values, without a separate missingness penalty.

## Dev evaluations

Six of the ten permitted evaluations were used. Every coefficient was
hand-written from the biological hypotheses above. No optimizer, regression,
gradient calculation, or access to individual examples was used. Dev
metrics were used to compare the manually specified models. All variants
used Avana coefficient -1.00 and zero intercept. The expression coefficients
were fixed at (-0.12, +0.16, +0.08, +0.03) in cortex, fibroblasts, ovary,
testis order; the redundancy coefficient was -0.10 and the trial length
coefficient was -0.15.

| Call | Model | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | Predicted early |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Avana only | 0.9262 | 0.9364 | 0.8732 | 0.833 | 0.914 | 46.5% |
| 2 | Avana + expression + redundancy + length | 0.9254 | 0.9214 | 0.8451 | 0.833 | 0.857 | 49.3% |
| 3 | Avana + length | 0.9214 | 0.9280 | 0.8592 | 0.833 | 0.886 | 47.9% |
| 4 | Avana + redundancy | 0.9357 | 0.9397 | 0.8310 | 0.778 | 0.886 | 45.1% |
| 5 | Avana + expression | 0.9286 | 0.9333 | 0.8732 | 0.833 | 0.914 | 46.5% |
| 6 | **Avana + expression + redundancy (final)** | **0.9373** | **0.9369** | **0.8592** | **0.833** | **0.886** | **47.9%** |

The final model had the highest observed dev AUROC, the requested objective.
The gain over Avana plus redundancy is small (0.0016), so it is not strong
evidence that expression will improve performance on unseen families.
Dev contains only 71 genes (36 early, 35 later); test performance is unknown.
The fixed zero threshold has not been calibrated as a probability estimate.

`python3 check.py` validates the final model's array shapes, finite values,
and execution on synthetic inputs. `build()` is deterministic, uses NumPy,
and performs no file access, networking, or process execution.
