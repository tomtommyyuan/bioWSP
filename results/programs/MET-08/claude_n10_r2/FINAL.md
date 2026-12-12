# Final model

`weights.py` is a hand-set **linear** model with no hidden layer. The score is `sum_j w_j * x_j`, and a positive score
means lung adenocarcinoma. `W0[adeno] = w/2`, `W0[benign] = -w/2`, `b = 0`. No weight was fitted.

| group | metabolites | weight each | reasoning |
|---|---|---|---|
| Glycolysis / energy | lactate, pyruvate, alanine, 2-ketobutyrate | +0.30 | Warburg-type glycolytic spill-over and higher anaplerotic flux in a growing tumour |
| Purine / pyrimidine turnover | hypoxanthine, xanthine, arabinosylhypoxanthine, dihydrothymine | +0.10 | nucleotide salvage and breakdown in proliferating tissue (weak) |
| Sulfated pregnenolone steroids | pregnenolone sulfate, 17-OH-pregnenolone sulfate | +0.25 | weak; my prior said negative, the dev check said positive |
| Medium-chain acylcarnitines | C8, C8:1, C10, C10:2, C10-OH | −0.35 | lower in cancer: fatty-acid oxidation is rewired and carnitine esters are drawn down |
| Inflammation markers | kynurenine (IDO), 3-chlorotyrosine (myeloperoxidase), 1-methylnicotinamide (NNMT) | −0.60 | higher in benign nodules, which are often inflammatory or granulomatous; my prior said the opposite |
| Uncertain or exogenous | serotonin, homoarginine, DHA, TMAO, choline sulfate, cyclohexaneacetic acid, ecgonine, ethyl 3-oxohexanoate, eleostearic acid | 0 | no reliable prior; diet- or annotation-driven |

## Why I expect it to work
- I only set directions for whole groups of related metabolites, never for single features, and used a few
  rounded weight sizes. This limits how far the model can overfit to the 104 dev patients.
- The groups with the most weight are biologically coherent: lower acylcarnitines and higher glycolytic
  intermediates in cancer, and an inflammation signature in benign nodules. Each is backed by several metabolites,
  so it should carry over to the other hospital and its later batch better than single-feature effects would.
- The ratio to the reference serum in each batch removes most of the batch-level shift. Only the ranking matters for
  AUROC, so the bias of 0 does not affect it.

## Dev results (internal validation set, 104 patients, 30 adenocarcinoma)
I used 9 of the 10 allowed evaluations.
1. First prior model, before any dev feedback: AUROC 0.649.
2. One group scored alone, to check its direction (AUROC with weight +1, or with the prior signs):
   - acylcarnitines: 0.262, so they are lower in adenocarcinoma
   - steroid sulfates: 0.592
   - glycolysis: 0.651
   - purines and dihydrothymine: 0.544
   - tryptophan/inflammation group with the prior signs: 0.381
   - kynurenine, 3-chlorotyrosine and 1-methylnicotinamide with weight +1: 0.231, so they are lower in adenocarcinoma
3. **Final model: AUROC 0.818**, accuracy 0.750, sensitivity 0.633, specificity 0.797, 32.7% predicted to be
   adenocarcinoma.
4. Variant that adds −0.25 for serotonin, homoarginine and DHA: AUROC 0.817 (no gain), so I dropped it.

Caveat: the group directions were read from the dev set, so 0.818 is an optimistic estimate. I expect the AUROC on the
hidden external test set to be somewhat lower.
