# Hand-written classifier for the 23 Levine_13dim bone-marrow populations

## What the model does
`weights.py` is a **linear model** (no hidden layer). It works like a nearest-prototype classifier
(a Gaussian discriminant with one shared diagonal covariance):

- Each population has a hand-written **prototype**: the marker level I expect on the asinh(v/5) scale for each of
  the 13 markers. Roughly, 0 means negative, 1 dim, 2–3 positive and 4–5 bright. The values come from
  textbook immunophenotypes:
  - HSC / MPP: CD34+ CD45RA−. HSC are CD90+, MPP are CD90−.
  - CMP / MEP / GMP: CD34+ CD38+. CD123 and CD45RA tell them apart, and GMP are CD45RA+.
  - B-cell series: Pre-B I (CD34+ CD19+), Pre-B II (CD34− CD19+ CD20−), immature and mature B cells
    (CD20+, with CD38 high, intermediate or low), and plasma cells (CD38 very bright, CD19 low, CD20−).
  - T cells: CD3+ with CD4 or CD8. Naive and mature cells are told apart by CD45RA.
  - NK cells: CD3− CD45RA+ CD38+, with dim CD8 and CD11b.
  - pDC: CD123 bright, CD4+, CD45RA+.
  - Monocytes: CD33 bright, CD4 dim. The three monocyte classes are told apart by CD11b level.
  - Myelocytes: dim CD45 and CD33.
  - Erythroblasts and megakaryocytes: CD45 negative or dim, and almost no other markers.
- Every marker is assumed to have the same noise SD, σ = 0.7. The logit is
  `logit_c = Σ_m (μ_cm x_m − μ_cm²/2)/σ² + log prior_c`. The prior comes from the class sizes given in TASK.md.
- Nothing was fitted. All numbers are constants written by hand.

## How it was refined
I used 9 of the 10 allowed dev evaluations. After each one I read the confusion matrix and moved prototypes by
judgement. No probe models or fitting procedures were used. The main changes:
- **B-cell CD38 levels.** In this data, CD38 on B cells is higher than I first assumed. I moved CD38 to about
  2.0 for CD38lo B, 3.2 for CD38mid B and about 4 for Pre-B cells.
- **CMP and MEP were swapped on every run.** In the first versions, CMP cells were predicted as MEP and MEP cells
  as CMP. Giving CMP the low CD123 level and MEP the higher one fixed this. That is the opposite of the textbook
  CD123 pattern, so the evidence won over my prior assumption.
- **NK cells.** I raised CD38 to 3.2 and lowered CD11b and CD8, which stopped NK cells being predicted as plasma
  cells.
- **HSC.** Within CD34+ cells, CD38 was not much lower than in CMP and MEP. I gave HSC a dim CD90 of 1.0 and a
  CD38 close to CMP/MEP, so CD90 alone separates HSC from MEP.
- **Prior weight.** Using the full log-prior (weight 1.0 instead of 0.5) helped both accuracy and macro-F1.

## Dev results (weights.py sha256 d97fa6b4a3b3, the final model)
**Macro-F1 0.6915, accuracy 0.8827** (16,350 cells).

How macro-F1 changed over the runs: 0.523 → 0.562 → 0.567 → 0.644 → 0.661 → 0.659 → 0.677 → 0.677 → 0.692.

| Performance | Classes (F1) |
|---|---|
| Very good (F1 ≥ 0.97) | All four T-cell classes, CD38lo B cells, CD11bhi monocytes |
| Good (F1 0.85–0.91) | NK 0.91, Pre-B I 0.91, CD11b− monocytes 0.87, CD11bmid monocytes 0.89 |
| Moderate (F1 0.53–0.76) | CMP, MEP, HSC, Pre-B II, CD38mid B, plasma cells, pDC, myelocytes, erythroblasts |
| Weak (F1 0.00–0.28) | MPP, GMP, immature B, megakaryocytes |

Notes on the weaker classes:
- **MPP:** F1 0. MPP cells look like CMP/MEP on these markers.
- **GMP:** F1 0.12. GMP cells look NK-like on these markers.
- **Immature B:** F1 0.05. These cells are scattered across many classes.
- **Megakaryocytes:** F1 0.28. They are hard to tell from erythroblasts, because both are almost negative for all
  13 markers. Several prototype variants barely changed the split.
- **pDC:** precision is 0.48, because about 30 NK cells per run are predicted as pDC.
- **Plasma cells and Pre-B II:** these overlap.

I expect the hidden test set to give a similar score, around 0.68–0.69 macro-F1. It is a random draw from the same
populations, and the model has only 23 hand-set prototypes, so there is little room to overfit the dev set.
