# Final model

`weights.py` is a **linear model** (no hidden layer): `score = sum_j w_j * x_j`, with `b = 0`.
The 27 metabolites are grouped by biochemistry. Each group has one direction (higher or lower
in stage I adenocarcinoma) and one hand-set strength. Within a group, the relative weights are my
prior confidence in each metabolite.

| group | direction in adenocarcinoma | per-feature weight |
|---|---|---|
| Free fatty acids (DHA, eleostearic acid, ethyl 3-oxohexanoate) | lower | 0.6 |
| Exogenous or diet-derived (cyclohexaneacetic acid, choline sulfate, ecgonine) | lower | 0.4 |
| Medium-chain acylcarnitines (C8, C8:1, C10, C10:2, C10-OH) | lower | 0.3 |
| Glycolytic overflow (lactate, pyruvate, 2-ketobutyrate, alanine) | higher | 0.12–0.21 |
| Amines and amino-acid derivatives | as a block: kynurenine, chlorotyrosine, TMAO, 1-methylnicotinamide and dihydrothymine lower; serotonin and homoarginine higher | 0.09–0.18 |
| Sulfated pregnenolones | higher | 0.2 |
| Purines (hypoxanthine, xanthine, arabinosylhypoxanthine) | higher | 0.06–0.12 |

## How the weights were set, and why I expect it to work
My first model used only literature priors: the Warburg effect, purine turnover, kynurenine from
the IDO enzyme, NNMT, lower steroid sulfates, and acylcarnitines left at zero. It scored at chance
on dev (AUROC 0.517). Several of the priors were wrong or cancelled each other.

I then used dev evaluations to check **one direction per group**, scoring each group on its own
with the others set to zero. I never tuned individual metabolites or fine weights. Single-group
dev AUROCs, after setting the direction:
- fatty acids 0.84
- acylcarnitines 0.74 (my guess of higher was wrong)
- exogenous compounds 0.72
- amines 0.69 (my priors were reversed)
- glycolysis 0.65 (prior confirmed)
- steroid sulfates 0.59 (prior reversed)
- purines 0.57 (prior confirmed)

The group strengths roughly follow these separations, so the strongest groups carry the most weight.

I expect this to hold on the test hospital for three reasons:
- Each group direction is a consistent shift across several related metabolites.
- The model has only 7 group-level choices made with dev data, plus fixed priors.
- The features are normalised to a pooled reference serum in every batch, which limits batch shifts.

Lower circulating fatty acids and acylcarnitines in the cancer patients fit with tumours taking
up lipids and with cancer-related metabolic changes. Part of the signal may also reflect how and
where samples were collected: cancer patients were sampled before surgery, benign cases at health
examinations. That could carry over less well to another hospital.

## Dev results (python3 eval_dev.py, 9 of 10 runs used)
| run | model | AUROC |
|---|---|---|
| 1 | prior-only model | 0.517 |
| 2–8 | single-group checks | see above |
| 9 | **final model** | **0.869** |

The final model also scored accuracy 0.817, sensitivity 0.700, specificity 0.865, and predicted 29.8% adenocarcinoma.

Caveat: the group directions were picked with dev, so the dev AUROC of the final model is
optimistically biased. The test AUROC will probably be somewhat lower.
