# Final model: interferon module minus bacterial/neutrophil module (hand-set, linear)

## What it does
`weights.py` builds a linear model (no hidden layer, bias 0). Every gene is looked up by name, and missing genes are
skipped. The score is

    score = mean_w(z of viral genes) - 1.0 * mean_w(z of bacterial genes)

Here `mean_w` is a weighted mean with hand-set weights per gene, renormalised over the genes that are present. The
logits are `+score/2` for `viral` and `-score/2` for `bacterial`, so `logits[1] - logits[0] = score`.

- **Viral module (38 genes):** type I interferon-stimulated genes. Respiratory viruses induce these strongly in blood
  through plasmacytoid DC / type I IFN signalling, while typical bacterial pneumonia barely does. The highest weights
  go to the most viral-specific genes reported in the literature: IFI27 and IFI44L (Herberg 2016 two-gene signature,
  Tang 2017), then RSAD2 and IFI44. Then ISG15, MX1, OAS1/2/3/L, IFIT1/2/3/5, HERC5/6, SIGLEC1, IFI6, SERPING1, LY6E,
  XAF1, USP18, LAMP3, the RIG-I/MDA5 pathway, and others. JUP and LAX1 (viral-up genes of Sweeney's 2016 seven-gene
  set) are included with small weight. I left out IFN-gamma/STAT1-driven genes (GBP1, STAT1, FCGR1A/CD64), because
  bacterial sepsis raises them too.
- **Bacterial module (20 genes):** the bacterial-up genes of Sweeney's set (HK3, TNIP1, GPAA1, CTSB), plus markers of
  neutrophilia, left shift and emergency granulopoiesis (CD177, MMP8, MMP9, LCN2, OLFM4, CEACAM8, ARG1, TCN1). Also
  acute-phase and IL-1-axis genes (HP, ORM1, IL1R2, IL1RN, ANXA3, S100A12, VNN1, SOCS3). Bacterial pneumonia drives
  these more than viral infection does.

## Why I expect it to work
- The type I IFN response is the most reproducible host-response difference between viral and bacterial infections
  across cohorts and platforms.
- The bacterial module adds complementary information. It helps rank viral patients with a weak IFN response (for
  example those sampled late) and bacterial patients with some ISG signal.
- Each module is an average over many co-regulated genes, so per-gene noise and leftover gene-by-gene batch shifts
  mostly average out.
- The score is a difference between two modules, so a shift common to both cancels. This partly guards against the
  project and batch offsets described in TASK.md.
- Weights are set on biology, not tuned. On dev I changed only one number: the weight of the bacterial module, tried
  at 0, 0.8 and 1.2, then set to 1.0.

## Dev results (36 patients, 55.6% viral)
| version | AUPRC | AUROC | acc | sens | spec |
|---|---|---|---|---|---|
| bacterial weight 0.8 | 0.925 | 0.922 | 0.833 | 0.80 | 0.875 |
| IFN module only (bacterial weight 0) | 0.882 | 0.881 | 0.833 | 0.80 | 0.875 |
| bacterial weight 1.2 | 0.927 | 0.916 | 0.861 | 0.85 | 0.875 |
| **final, bacterial weight 1.0** | **0.930** | **0.922** | 0.861 | 0.85 | 0.875 |

In dev, class and laboratory project go together, so these numbers may be somewhat optimistic for the test batch. The
model uses no batch-specific information.
