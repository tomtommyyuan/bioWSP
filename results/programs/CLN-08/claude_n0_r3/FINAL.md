# Final model: hand-set linear viral-vs-bacterial score

Nothing in this model was trained or fitted. Every weight was written by hand from published host-response biology.

## What it computes
`score = 1.0 * A - 0.7 * B + 0.25`

- **A: viral (type-I interferon) module.** A weighted mean of the z-scored expression of interferon-stimulated genes
  that rise in the blood during viral infection: IFI27 (weight 2), IFI44L and RSAD2 (1.5), ISG15 and IFI44 (1.2),
  MX1, OAS1/2/3, OASL, IFIT1/3, IFI6, HERC5 and SIGLEC1 (1.0), plus smaller weights for LY6E, XAF1, USP18, SERPING1,
  LAMP3, RTP4, HERC6, MX2, IFIT2/5, OTOF, DDX60, EIF2AK2 and SPATS2L. JUP and LAX1, the viral-side genes of Sweeney's
  7-gene signature, are in it too. I left out GBP1 and STAT1, which interferon-gamma also induces and which also rise in
  bacterial infection.
- **B: bacterial module.** A weighted mean of the bacterial-side genes of Sweeney's signature (HK3, TNIP1, GPAA1,
  CTSB) together with genes of neutrophil activation and the acute phase (CD177, MMP8, MMP9, ARG1, ANXA3, IL1R2, HP,
  LCN2, S100A12, KCNJ15, ORM1, VNN1, PFKFB2). It also includes granule genes of immature granulocytes, which reflect
  the "left shift" (OLFM4, LTF, CEACAM8, DEFA4, TCN1, CAMP, CEACAM6, ELANE, MPO), at lower weights.
- Genes are looked up by name, and missing names are skipped. Each module's weights are renormalised over the genes
  that are present. The score is split ±1/2 between the two logits, so `logits[1] - logits[0] = score`. In total 114
  genes have non-zero weight.

## Why I expect it to work
- The interferon-stimulated gene response is the most consistent blood marker of acute viral respiratory infection.
  It holds across studies, including Tsalik et al. 2016, Zaas et al. and the Sweeney meta-analysis, and it separates
  viral from bacterial cases with a large effect. Averaging about 30 strongly co-regulated genes reduces the noise
  from any single probe.
- Bacterial pneumonia shows neutrophil activation and the emergency release of immature granulocytes. Viral
  infections show these less, especially the mild infections of the students. This gives a second signal, partly
  independent of the first, that pushes the score the other way.
- **Robust to the batch and project problems.** The model is linear, and it was not fitted to training data in which
  class and laboratory project are confounded. A per-gene offset left over from the batch correction therefore adds
  the same constant to every test patient's score. That changes nothing in the ranking, so AUPRC and AUROC are
  unaffected. Only the threshold, and with it accuracy, sensitivity and specificity, could shift.
- **Bias +0.25.** x = 0 is the average training patient, and 62% of training patients are viral. So the midpoint
  between the two class means sits slightly below zero: about −0.12 × the class separation, which I guessed to be
  about 2 units. Setting the bias to +0.25 puts the threshold roughly at that midpoint. Because of the leftover batch
  offset, the threshold is the least certain part of the model.

## Limitations
- I could not test the model on any real data. `check.py` only confirms that the weights have the right shapes and
  that the model runs on synthetic inputs.
- Some patients will be misranked. A viral patient whose interferon response has not started yet or has already
  faded will score low. So will a viral patient with a bacterial-looking neutrophil response, for example severe
  influenza. In the other direction, a patient with an undetected viral co-infection may show interferon activity
  despite a bacterial label.
