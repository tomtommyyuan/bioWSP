# Hand-set model: five-year all-cause mortality after breast-cancer diagnosis

## What it does
`weights.py` is a mostly linear risk score with 4 ReLU hidden units, all weights set by hand (no fitting).
Weights are approximate log-odds of death per training SD. They are split as ±w/2 between the two class logits,
so `score = logit[died] - logit[alive]` equals the risk score.

**Linear terms (per SD):**
- **Age +0.45.** The label counts deaths from any cause, and in an older cohort (median age about 61) age is one of
  the strongest predictors of dying within five years.
- **Positive nodes +0.95.** This is the strongest tumour factor (Nottingham Prognostic Index (NPI) and TNM staging).
  Tumour size +0.28, histologic grade +0.18.
- **Receptors.** ER-positive −0.18 and PR-positive −0.10, because ER-negative disease relapses and kills early.
  HER2-positive +0.15, because most of this cohort was treated before trastuzumab.
- **Gene modules, following the Oncotype DX recurrence score.**
  - Proliferation genes (MKI67, AURKA, BIRC5, CCNB1, MYBL2): +0.07 to +0.09 each. Together they form a strong
    proliferation signal that adds to grade.
  - HER2 amplicon (ERBB2, GRB7): +0.06 each.
  - Oestrogen module (ESR1, PGR, BCL2, SCUBE2): protective, −0.06 to −0.10 each.
  - Invasion and macrophage genes (MMP11, CD68): +0.05 each.
  - BAG1 −0.04, GSTM1 −0.03.
- **Missing values.** Missing node count gets +0.10, a small weight because those people may not have had a full
  node workup. The other missingness flags get 0.

**Hidden units:**
1. **Node count levels off.** Above about 2 nodes the slope drops from 0.95 to 0.40 per SD, which matches
   published hazard ratios for 0, 1–3, 4–9 and 10+ nodes.
2. **Tumour size levels off** for very large tumours (above about +1.5 SD).
3. **Extra risk after about 70.** Above +0.6 SD (roughly age 70) there is an extra +0.45 per SD, because
   other-cause mortality rises steeply at that age.
4. **Small extra risk for very young women** (under about 40), who tend to have more aggressive disease.

## Why I expect it to work
Nodes, size and grade (the NPI) plus receptor status are well established and strong predictors of five-year
outcome in this kind of cohort. The Oncotype-style gene modules add independent proliferation and ER-pathway
information. Age is included at a high weight because the endpoint is death from any cause, not just from breast
cancer. The weight signs and sizes follow published hazard ratios, so the ranking should be sensible.

I also tested the model on a few made-up profiles (in `sanity.py`), and they rank in the expected order. These are
synthetic inputs, not real data, so the test AUC is unknown. I would expect roughly 0.70–0.75.
