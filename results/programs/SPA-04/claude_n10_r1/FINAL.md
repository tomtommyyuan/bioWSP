# Final model: hand-set marker-gene signature scores (linear, no hidden layer)

## What it does
`weights.py` builds three signature scores. Each is a weighted mean of the spot's log-normalised expression over
marker genes I picked by hand:

- **E (carcinoma)** = 0.6 × mean of 20 core epithelial genes that both luminal/ER+ and basal-like/TNBC carcinoma
  express (KRT8/18/19, EPCAM, CDH1, CLDN3/4/7, KRT7, ELF3, CD24, SPINT2, ESRP1, …) + 0.4 × mean of 24 genes that
  depend on subtype (ER+/luminal: ESR1, GATA3, TFF1/3, AGR2, SCGB2A2…; HER2 amplicon; basal: KRT5/17, S100A2;
  proliferation: MKI67, TOP2A).
- **S (stroma)** = mean of 41 fibroblast, extracellular-matrix, myofibroblast and vessel genes (collagens, DCN, LUM,
  FBLN1/2, POSTN, SFRP2/4, MMP2, PDGFRB, CTSK, C7, CFD, ACTA2, TAGLN, …).
- **L (lymphocytes)** = 0.35 × mean of general leukocyte/T-cell genes (PTPRC, CD3D/E, CD2, CD52, CORO1A, TRBC2, …)
  + 0.65 × mean of genes for lymphoid aggregates and TLS (B cells: MS4A1, CD79A/B, CD19, BANK1, FCER2, TCL1A, IGHM;
  follicular dendritic cells: CR2, FDCSP; HEV/TLS chemokines: CXCL13, CCL19, CCL21, LTB; naive T cells: CCR7, SELL;
  LAMP3, …).

Logits: `cancer = 1.5·E − 0.65`, `stroma = S`, `lymphocytes = 2.0·L − 0.5·E`. All of these sit in `W0` and `b`.

## Why I expect it to work
- Averaging over dozens of well-detected markers makes the score robust to dropout in a single spot, which has only
  about 3,000 detected genes.
- The epithelial core works across ER+ and TNBC tumours. The subtype-specific genes only add to it, so a tumour
  that lacks one programme (for example ESR1 in TNBC) is not penalised much.
- The "invasive cancer" label covers cancer mixed with stroma or lymphocytes, so the decision rests mainly on how
  much epithelium the spot has. Giving E a steeper weight (1.5) and a negative offset means a spot needs a clear
  epithelial signal to be called cancer. Stroma next to tumour, which picks up a little epithelial signal, then stays
  stroma.
- Lymphocytes inside cancer are mostly T cells. Annotated lymphocyte aggregates and TLS are rich in B cells, FDC and
  CCL19/CCL21 signal, so the TLS genes get more weight. The −0.5·E term keeps spots of cancer infiltrated by
  lymphocytes from being called lymphocytes.

## Dev results (one held-out patient, 1,020 spots), 8 of 10 evaluations used
| run | change | macro-F1 |
|---|---|---|
| 1 | plain signature means, no offsets | 0.531 |
| 2 | curated genes, L×1.4, cancer bias −0.15 | 0.624 |
| 3 | split E into core/ext, split L into gen/TLS, −0.3·E on lymph | 0.622 |
| 4 | L×1.8, cancer bias −0.1 | 0.636 |
| 5 | L = 0.35 gen + 0.65 TLS, L×2.0, −0.5·E on lymph | 0.633 |
| **6** | **cancer = 1.5·E − 0.65 (final)** | **0.647** |
| 7 | cancer = 2.0·E − 1.1 | 0.644 |
| 8 | lymph = 2.2·L − 0.8·E | 0.630 (reverted) |

Final model (run 6): macro-F1 **0.647**, accuracy 0.788.
Per class (recall / precision / F1): invasive_cancer 0.834 / 0.911 / 0.870; stroma 0.680 / 0.528 / 0.594;
lymphocytes 0.536 / 0.430 / 0.477.
Confusion matrix (rows = true, columns = predicted: cancer, stroma, lymphocytes):
cancer 652 / 91 / 39; stroma 44 / 115 / 10; lymphocytes 20 / 12 / 37.

I chose the gene lists from my own knowledge. I set the few scale and offset constants by hand from these 8 dev
scores, so the dev number is a little optimistic for the hidden test patients. `diag.py` is a helper I used only to
confirm that every marker gene is in `features.txt`.
