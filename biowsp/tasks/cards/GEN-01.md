# Task: hand-write a model that tells which human genes are haploinsufficient

Write, by hand, the weights of a small model that scores how likely a human gene is **haploinsufficient** - one
working copy is not enough, so losing one copy causes disease - rather than a gene whose dosage sensitivity is
considered unlikely. The model is never trained: you set every weight yourself, from what you know about human
genetics, gene dosage and the tissues these genes work in.

## Data (you never see it)
- Genes with an expert clinical curation of their dosage sensitivity, and nothing else: a gene with no curation,
  with little or emerging evidence, or whose disease is recessive is **not an item at all** and is never a
  negative. Only the two decided categories are items.
- One item is one gene. Four curated genes were dropped before any set was made: three the expression atlas does
  not cover, and one (a negative) whose gene identifier has no homology family in the release used for the
  grouping, so it could not be kept with its relatives. Dropping them is recorded; none of them is a negative
  anywhere in this task.
- Label: 1 `haploinsufficient` the curation found sufficient evidence that losing one copy causes disease,
  0 `dosage_sensitivity_unlikely` the curation found dosage sensitivity unlikely, mostly because healthy people
  are observed to carry loss-of-function variants of that gene. Of the 299 training genes,
  278 are haploinsufficient and 21 are not: **the negative class is small**, here
  and in the hidden test set.
- Classes, in the order of `classes.txt`: 0 `dosage_sensitivity_unlikely`, 1 `haploinsufficient`.
- The hidden test set is 74 genes of 58 **paralog families** that share no
  family with the training or dev genes, so a gene's relatives are never split across sets.
{{#dev}}
- A dev set of 88 genes of other families (80 haploinsufficient, 8 not) can be scored with `python3 eval_dev.py`
  (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 54 numbers per gene, in the order of `features.txt`: the median expression of that gene
  in each of 54 adult human tissues of one large post-mortem expression atlas, as `log1p(median TPM)`,
  standardized on the training genes only. **Each input is roughly standard-normal across genes, 0 means the
  typical training gene in that tissue, and a larger value means more expressed there.**
- No value is missing: every retained gene has a median for every tissue. A gene the atlas does not cover was
  left out of the task rather than filled in.
- These are adult tissues. Nothing here measures expression in the embryo or during development.

| index | input | tissue | median TPM in training genes (10th to 90th percentile) | training genes at 1 TPM or more | standardized value: median (1st to 99th percentile) |
|---|---|---|---|---|---|
| 0 | `log1p_tpm_adipose_subcutaneous` | Adipose - Subcutaneous | 11.7 (0.0902 to 54.4) | 74% | +0.18 (-1.48 to +2.30) |
| 1 | `log1p_tpm_adipose_visceral_omentum` | Adipose - Visceral (Omentum) | 10.2 (0.0676 to 45.9) | 76% | +0.16 (-1.47 to +2.45) |
| 2 | `log1p_tpm_adrenal_gland` | Adrenal Gland | 7.8 (0.0298 to 42.1) | 74% | +0.11 (-1.39 to +2.41) |
| 3 | `log1p_tpm_artery_aorta` | Artery - Aorta | 13.2 (0.0673 to 64.3) | 77% | +0.19 (-1.45 to +2.42) |
| 4 | `log1p_tpm_artery_coronary` | Artery - Coronary | 13 (0.0828 to 54.4) | 77% | +0.20 (-1.51 to +2.59) |
| 5 | `log1p_tpm_artery_tibial` | Artery - Tibial | 12.9 (0.058 to 65.1) | 79% | +0.15 (-1.48 to +2.39) |
| 6 | `log1p_tpm_bladder` | Bladder | 12.7 (0.0678 to 55.2) | 79% | +0.17 (-1.56 to +2.38) |
| 7 | `log1p_tpm_brain_amygdala` | Brain - Amygdala | 5.18 (0.0851 to 33.3) | 81% | -0.01 (-1.50 to +2.78) |
| 8 | `log1p_tpm_brain_anterior_cingulate_cortex_ba24` | Brain - Anterior cingulate cortex (BA24) | 6.65 (0.111 to 36.5) | 81% | +0.06 (-1.55 to +2.69) |
| 9 | `log1p_tpm_brain_caudate_basal_ganglia` | Brain - Caudate (basal ganglia) | 6.58 (0.115 to 32.8) | 80% | +0.07 (-1.56 to +2.49) |
| 10 | `log1p_tpm_brain_cerebellar_hemisphere` | Brain - Cerebellar Hemisphere | 16.8 (0.128 to 78.7) | 78% | +0.23 (-1.57 to +2.08) |
| 11 | `log1p_tpm_brain_cerebellum` | Brain - Cerebellum | 15.2 (0.134 to 80.3) | 80% | +0.18 (-1.60 to +2.17) |
| 12 | `log1p_tpm_brain_cortex` | Brain - Cortex | 8.31 (0.144 to 42) | 81% | +0.10 (-1.60 to +2.71) |
| 13 | `log1p_tpm_brain_frontal_cortex_ba9` | Brain - Frontal Cortex (BA9) | 8.58 (0.163 to 47.1) | 81% | +0.08 (-1.60 to +2.63) |
| 14 | `log1p_tpm_brain_hippocampus` | Brain - Hippocampus | 5.05 (0.106 to 28.1) | 79% | -0.03 (-1.50 to +2.62) |
| 15 | `log1p_tpm_brain_hypothalamus` | Brain - Hypothalamus | 6.26 (0.14 to 26) | 82% | +0.04 (-1.59 to +2.57) |
| 16 | `log1p_tpm_brain_nucleus_accumbens_basal_ganglia` | Brain - Nucleus accumbens (basal ganglia) | 6.65 (0.113 to 32.1) | 80% | +0.05 (-1.55 to +2.60) |
| 17 | `log1p_tpm_brain_putamen_basal_ganglia` | Brain - Putamen (basal ganglia) | 5.25 (0.0814 to 25.1) | 79% | +0.03 (-1.49 to +2.42) |
| 18 | `log1p_tpm_brain_spinal_cord_cervical_c_1` | Brain - Spinal cord (cervical c-1) | 6.38 (0.117 to 28) | 79% | +0.02 (-1.48 to +2.53) |
| 19 | `log1p_tpm_brain_substantia_nigra` | Brain - Substantia nigra | 4.9 (0.0859 to 24.5) | 79% | -0.02 (-1.49 to +2.55) |
| 20 | `log1p_tpm_breast_mammary_tissue` | Breast - Mammary Tissue | 11.4 (0.0895 to 48.4) | 76% | +0.17 (-1.52 to +2.47) |
| 21 | `log1p_tpm_cells_cultured_fibroblasts` | Cells - Cultured fibroblasts | 10.3 (0.0222 to 59.8) | 74% | +0.12 (-1.37 to +2.73) |
| 22 | `log1p_tpm_cells_ebv_transformed_lymphocytes` | Cells - EBV-transformed lymphocytes | 7.69 (0.0101 to 60.6) | 64% | +0.09 (-1.16 to +2.50) |
| 23 | `log1p_tpm_cervix_ectocervix` | Cervix - Ectocervix | 15.4 (0.15 to 72.9) | 81% | +0.17 (-1.62 to +2.51) |
| 24 | `log1p_tpm_cervix_endocervix` | Cervix - Endocervix | 16.2 (0.168 to 73.6) | 82% | +0.18 (-1.64 to +2.47) |
| 25 | `log1p_tpm_colon_sigmoid` | Colon - Sigmoid | 12.5 (0.1 to 60.3) | 79% | +0.17 (-1.54 to +2.35) |
| 26 | `log1p_tpm_colon_transverse` | Colon - Transverse | 9.3 (0.111 to 38.8) | 79% | +0.14 (-1.55 to +2.61) |
| 27 | `log1p_tpm_esophagus_gastroesophageal_junction` | Esophagus - Gastroesophageal Junction | 11.8 (0.11 to 55.7) | 78% | +0.17 (-1.50 to +2.32) |
| 28 | `log1p_tpm_esophagus_mucosa` | Esophagus - Mucosa | 8.09 (0.063 to 51.1) | 77% | +0.07 (-1.45 to +2.82) |
| 29 | `log1p_tpm_esophagus_muscularis` | Esophagus - Muscularis | 11.6 (0.0901 to 55.2) | 79% | +0.16 (-1.50 to +2.25) |
| 30 | `log1p_tpm_fallopian_tube` | Fallopian Tube | 14.3 (0.111 to 73.6) | 79% | +0.16 (-1.57 to +2.45) |
| 31 | `log1p_tpm_heart_atrial_appendage` | Heart - Atrial Appendage | 5.93 (0.0296 to 29.8) | 75% | +0.06 (-1.39 to +2.59) |
| 32 | `log1p_tpm_heart_left_ventricle` | Heart - Left Ventricle | 3.62 (0.0142 to 21.8) | 71% | -0.04 (-1.24 to +2.70) |
| 33 | `log1p_tpm_kidney_cortex` | Kidney - Cortex | 5.1 (0.0427 to 21.4) | 73% | +0.08 (-1.38 to +2.67) |
| 34 | `log1p_tpm_kidney_medulla` | Kidney - Medulla | 6.71 (0.0657 to 30.3) | 76% | +0.09 (-1.48 to +2.60) |
| 35 | `log1p_tpm_liver` | Liver | 3.04 (0.0131 to 22.2) | 68% | -0.10 (-1.21 to +2.82) |
| 36 | `log1p_tpm_lung` | Lung | 14.2 (0.0676 to 58.5) | 79% | +0.21 (-1.56 to +2.32) |
| 37 | `log1p_tpm_minor_salivary_gland` | Minor Salivary Gland | 9.13 (0.0697 to 41.4) | 77% | +0.12 (-1.53 to +2.54) |
| 38 | `log1p_tpm_muscle_skeletal` | Muscle - Skeletal | 4.35 (0.012 to 32.1) | 67% | +0.01 (-1.22 to +2.63) |
| 39 | `log1p_tpm_nerve_tibial` | Nerve - Tibial | 14.9 (0.136 to 64.6) | 81% | +0.15 (-1.67 to +2.45) |
| 40 | `log1p_tpm_ovary` | Ovary | 14.7 (0.0509 to 77.7) | 77% | +0.17 (-1.50 to +2.40) |
| 41 | `log1p_tpm_pancreas` | Pancreas | 3.63 (0.0393 to 18.9) | 71% | +0.01 (-1.28 to +3.03) |
| 42 | `log1p_tpm_pituitary` | Pituitary | 11 (0.137 to 49.9) | 82% | +0.14 (-1.67 to +2.40) |
| 43 | `log1p_tpm_prostate` | Prostate | 11.8 (0.113 to 51.2) | 81% | +0.13 (-1.62 to +2.62) |
| 44 | `log1p_tpm_skin_not_sun_exposed_suprapubic` | Skin - Not Sun Exposed (Suprapubic) | 9.24 (0.0848 to 50) | 77% | +0.07 (-1.47 to +2.84) |
| 45 | `log1p_tpm_skin_sun_exposed_lower_leg` | Skin - Sun Exposed (Lower leg) | 9.49 (0.096 to 51.2) | 77% | +0.06 (-1.48 to +2.79) |
| 46 | `log1p_tpm_small_intestine_terminal_ileum` | Small Intestine - Terminal Ileum | 9.97 (0.0983 to 38.7) | 80% | +0.15 (-1.59 to +2.64) |
| 47 | `log1p_tpm_spleen` | Spleen | 8.9 (0.0158 to 49.2) | 73% | +0.10 (-1.40 to +2.54) |
| 48 | `log1p_tpm_stomach` | Stomach | 6.4 (0.0744 to 31.2) | 76% | +0.04 (-1.46 to +2.78) |
| 49 | `log1p_tpm_testis` | Testis | 10.3 (0.758 to 53.3) | 88% | +0.05 (-1.75 to +2.27) |
| 50 | `log1p_tpm_thyroid` | Thyroid | 13.3 (0.0541 to 56.9) | 78% | +0.17 (-1.56 to +2.28) |
| 51 | `log1p_tpm_uterus` | Uterus | 17 (0.0573 to 76.4) | 78% | +0.21 (-1.54 to +2.30) |
| 52 | `log1p_tpm_vagina` | Vagina | 13.2 (0.162 to 57.2) | 83% | +0.15 (-1.66 to +2.59) |
| 53 | `log1p_tpm_whole_blood` | Whole Blood | 1.42 (0 to 24.8) | 55% | -0.34 (-0.99 to +2.92) |

- Nothing else is an input: not the label or the curation, not any population-constraint score (no pLI, no
  LOEUF, no allele frequency), not any published or predicted dosage score, not the gene's name or identifier,
  and not its family or split. A model here has to work from where the gene is expressed and how strongly.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 54), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 54), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score over the genes of the hidden test set; only the
ranking of the genes matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0
as a predicted haploinsufficient gene, AUPRC, accuracy, sensitivity, specificity and the share predicted
haploinsufficient.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.
