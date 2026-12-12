# Final model: hand-set marker-panel contrasts

`weights.py` builds a model with no fitted weights. Every weight is either 1/(panel size) for a gene in a hand-picked
marker panel or a hand-set slope or threshold.

## Panel scores (mean log-expression of the panel's genes)
- **epi** (carcinoma): pan-epithelial genes found in both ER+ and TNBC (KRT8/18/19/7, EPCAM, CDH1, CLDN3/4/7, ELF3,
  SPINT2, TACSTD2, S100A14), plus a luminal sub-panel (AGR2, TFF1/3, XBP1, GATA3, FOXA1, SCGB2A2, AZGP1, MLPH;
  weight 0.35) and a basal-keratin sub-panel (KRT5/6B/14/17/81/23; weight 0.25). These cover both ER+ and TNBC
  tumours. CD24 is left out because B cells also express it.
- **stro** (fibroblast/ECM): collagens, DCN, LUM, SPARC, FN1, BGN, POSTN, complement C1R/C1S, SFRPs, PDGFRs, etc.
  (30 genes).
- **lym** (lymphocyte aggregate/TLS): pan-leukocyte, T-cell, B-cell and naive/central-memory genes and TLS chemokines
  (PTPRC, CD52, CORO1A, CD3D/E/G, TRBC, MS4A1, CD79A/B, LTB, CCL19/21, CXCL13, CCR7, SELL, …). Genes shared with
  macrophages (CD74, HLA-DRA) are left out. Immunoglobulins get a low weight (0.15) because plasma cells are found
  throughout tumour stroma.

## Logits (stroma is the reference, logit 0)
- invasive_cancer = 3 · (epi − 0.4·stro − 0.55): epithelial signal beyond what spillover from neighbouring spots
  explains.
- lymphocytes = 6 · (lym − 0.25·stro − 0.5) − 1.5 · relu(epi − 0.4·stro − 0.55). The steep lymphoid slope lets
  lymphoid signal win over moderate epithelial spillover next to tumour nests. The ReLU hidden unit (H = 1) penalises
  the lymphocyte call only for spots that are clearly carcinoma, i.e. tumour-infiltrating lymphocytes.

## Why I expect it to work
Each compartment has strong lineage markers. Averaging over many genes smooths out the sparsity of Visium counts.
The contrasts against the stromal score make the decisions less sensitive to how much the neighbouring tissue leaks
into a spot. Both contrasts use within-spot normalised log-expression, which should make them fairly stable across
patients.

## Dev results (one patient; 9 of 10 evaluations used)
| run | change | macro-F1 |
|---|---|---|
| 1 | raw panel means, guessed thresholds | 0.330 |
| 2 | strongly expressed genes only, contrasts against stroma | 0.525 |
| 3–4 | diagnostics: binned the epithelial and lymphoid contrasts to place the thresholds | (not models) |
| 5 | thresholds 0.55 / 0.5, lymphoid slope 6 | 0.631 |
| 6 | linear epithelial penalty on lymphocytes | 0.617 (reverted) |
| 7 | epithelial penalty through a ReLU instead | **0.634** |
| 8 | extra weight on TLS/B-cell genes | 0.614 (reverted) |
| 9 | final model (same as run 7), confirmed | **0.634** |

Final dev run: accuracy 0.779; F1 for invasive_cancer 0.864, stroma 0.586, lymphocytes 0.451.
Confusion matrix (rows are true classes, columns are predictions):
```
invasive_cancer  649  80  53
stroma            50 107  12
lymphocytes       21   9  39
```
Caveats:
- The two thresholds were placed using the dev patient, so the score on the test patients may be lower.
- In this dev section, many stroma and lymphocyte spots carry strong epithelial signal (21% of stroma and 35% of
  lymphocyte spots score above 0.6 on the epithelial contrast). Most of the remaining errors come from this.
