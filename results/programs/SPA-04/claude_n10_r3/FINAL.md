# Final model: hand-set marker-signature linear classifier

## What it does
`weights.py` builds a linear model (no hidden layer). Each signature is a weighted mean of log-normalised
expression over hand-chosen marker genes, with the weights normalised to sum to 1:

- **EPI** (carcinoma epithelium): EPCAM, KRT8/18/19/7, CDH1, CLDN3/4/7, ELF3, SPINT1/2, S100A14, ESRP1, RAB25,
  TACSTD2, MUC1, MAL2 and others, plus luminal (AGR2, TFF1/3, ESR1, SCGB2A2) and basal/TNBC (KRT17, KRT6B, CDH3,
  KRT81) genes. Normal glands and DCIS are excluded from the data, so epithelial signal means invasive cancer.
  Genes that lymphoid or plasma cells also express were left out: GATA3 (T cells), CD24 (B cells), XBP1
  (plasma cells), MKI67/TOP2A (germinal centres).
- **STR** (connective tissue): collagens, DCN, LUM, FBLN1/2/5, MMP2, PDGFRA/B, C1S/C1R, MFAP5, smooth-muscle and
  vessel genes, plus quiescent-fibroblast genes (CFD, C7, PI16, IGFBP6, ADH1B, GPX3, APOD, ...).
- **CAF** (activated, desmoplastic CAFs: POSTN, COL11A1, COL10A1, MMP11, CTHRC1, FAP, INHBA, ...): these genes are
  highest right next to invasive tumour, so they count as weak evidence *for* cancer (weight 0.3).
- **LYM** (lymphocyte aggregates/TLS): PTPRC, CD3D/E, TRAC, IL7R, CCR7, SELL, LEF1, TCF7; B-cell genes MS4A1,
  CD79A/B, CD19, CD22, PAX5, BANK1, FCER2, CR2, TCL1A, IGHM/IGHD; lymphoid chemokines LTB, CCL19, CCL21, CXCL13.

Logits (stroma is the reference class, ×4 scale):
- cancer = 4·(EPI − STR + 0.3·CAF − 0.25)
- stroma = 0
- lymphocytes = 4·(LYM − STR − 0.4·EPI + 0.65)

The model makes three pairwise calls: epithelium vs connective tissue (cancer vs stroma), lymphoid vs
connective tissue (lymph vs stroma), and lymphoid vs epithelial, with an extra penalty for epithelium (lymph vs
cancer). The penalty is there because the "Invasive cancer" label also covers cancer mixed with lymphocytes, so
infiltrated tumour should stay cancer. Using differences of signature means makes the scores fairly robust to
sequencing depth.

## Why I expect it to work
These marker sets are canonical for breast cancer tissue compartments and should carry over between patients
and subtypes (ER+ and TNBC markers are both included). The only values informed by the dev set are the three
offsets/penalties (T_CS, T_LS, K_EPI). I picked them over a handful of dev evaluations and kept them moderate, not
searching exhaustively, to avoid overfitting to the single dev patient.

## Dev results (one patient, 1,020 spots)
| eval | change | macro-F1 |
|---|---|---|
| 1 | first signatures, T_CS=-0.5, T_LS=-1.0 | 0.526 |
| 2 | stricter thresholds (-0.2, -0.6) | 0.598 |
| 3 | TLS-specific lymph signature, epithelial penalty 0.5 | 0.596 |
| 4 | removed GATA3/CD24/XBP1/MKI67/TOP2A from EPI, penalty 0.25 | 0.601 |
| 5 | (accidental repeat of eval 4: an edit failed) | 0.601 |
| 6 | T_CS=-0.1, T_LS=-0.7, penalty 0.4 | 0.618 |
| 7 | quiescent-stroma genes + CAF→cancer term, T_CS=0.1 | 0.608 |
| 8 | T_CS=0.0, T_LS=-0.6 | 0.564 |
| 9 | **final**: T_CS=0.25, T_LS=-0.65 | **0.622** |

Final dev scores: macro-F1 0.622, accuracy 0.778.
- invasive_cancer: recall 0.838, precision 0.900
- stroma: recall 0.586, precision 0.547
- lymphocytes: recall 0.565, precision 0.351

Confusion matrix (rows true, columns predicted: cancer, stroma, lymph):
cancer 655/71/56, stroma 54/99/16, lymph 19/11/39.

The main remaining errors are cancer vs stroma at the border, and infiltrated cancer called lymphocytes. Results
on the test patients may differ from dev because only one dev patient was available for setting the thresholds.
