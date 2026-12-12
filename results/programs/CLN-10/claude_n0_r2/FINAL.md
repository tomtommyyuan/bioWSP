# Hand-written model: 5-year all-cause mortality after breast-cancer diagnosis

## Structure
`score = logits[1] - logits[0]`. The `alive_at_5y` logit is fixed at 0. All the risk sits in the
`died_within_5y` row. The model has a linear part and 5 ReLU "hinge" units that bend the response to single
inputs. I set every weight by hand from published prognostic knowledge. Nothing was fitted. The biases are 0
because AUROC depends only on the ranking.

## Linear terms (log-odds per training SD)
- **Age, +0.50.** The outcome is death from *any* cause, and in an older cohort like this one a large share of
  deaths within five years come from other causes. That makes age the strongest single predictor.
- **Positive nodes, +0.85 over 0–3 nodes.** Two hinges flatten the slope after about 3 nodes and again after
  about 10, so the response is roughly log(1 + nodes).
- **Tumour size, +0.25,** flattening for very large tumours. **Grade, +0.12.**
- **Receptors.** ER+ −0.15, PR+ −0.15, HER2+ +0.12. Most of this cohort was treated before trastuzumab, so HER2+
  carries real risk. ER-negative disease accounts for many early relapses and deaths.
- **Gene expression, with Oncotype-like directions and small weights.** The clinical variables already carry
  much of the same information, so each gene gets little weight.
  - Proliferation genes (MKI67, AURKA, BIRC5, CCNB1, MYBL2): +0.07 each, about +0.35 for the module as a whole.
  - HER2 amplicon (ERBB2, GRB7): +0.06 each.
  - Luminal / ER group (ESR1, PGR, BCL2, SCUBE2): −0.05 to −0.10.
  - BAG1 and GSTM1: −0.03 each. MMP11 (invasion) +0.03. CD68 (macrophage) +0.05.
- **Missing values.** Missing tumour size or missing node count adds +0.15, because unrecorded staging tends to
  go with older or less fully worked-up patients. Missing grade adds nothing.

## Hinges
- Age above about 72 years: +0.40 extra slope. Background mortality rises steeply at older ages.
- Age below about 44 years: +0.25. Very young patients tend to have more aggressive tumours.
- Nodes: −0.58 extra slope beyond about 3, and −0.16 more beyond about 10.
- Size: −0.10 extra slope beyond 1.5 SD.

## Why I expect it to work
Age, nodal burden, tumour size, grade and proliferation, and ER/HER2 status are the established
independent predictors of early death after breast cancer. Their directions are very consistent across
cohorts. A sensible hand-set linear combination of them usually gets close to what a fitted model achieves
(AUROC of about 0.70–0.75 for all-cause death). The gene weights are deliberately small. They mostly add
proliferation and luminal information beyond grade and receptor status, and they cannot overwhelm the clinical
signal.

## How it was checked
`python3 check.py` passes: the weight shapes and values are valid and the model runs on the checker's random
synthetic inputs. That is the only test it has had. Neither of the two commands I'm allowed to run touches real
data, and I didn't write any extra tests with `run.py`. The weights are therefore untested on actual patients,
and the AUROC range above is what I expect, not something I measured.
