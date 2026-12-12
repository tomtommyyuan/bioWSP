# Hand-written classifier for the 14 Levine_32dim bone-marrow populations

## What the model does
`weights.py` builds a one-hidden-layer model (H = 64). No weight is fitted; every number is a constant I wrote.

1. **Positivity ramps (hidden layer).** Each pair of ReLUs computes
   `p = clip((x - lo) / (hi - lo), 0, 1)` as `s*relu(x-lo) - s*relu(x-hi)`. So each pair is a soft gate saying
   "how clearly is this cell positive for marker m above a threshold". There are 32 ramps. Most markers get one ramp
   (roughly 0.3–2.0 on the asinh scale). Markers whose *level* defines a population get several ramps:
   CD38 (dim / bright / very bright / extra bright), CD45 (dim / bright), CD123 (dim / bright), HLA-DR, CD20 and
   CD19 (positive / bright). Clipping makes the score robust to how bright "positive" really is. The very first,
   un-clipped version (a plain nearest centroid in asinh space) only reached 0.51 because my guessed brightness
   levels were off.
2. **Nearest gating phenotype (output layer).** Each class has a target positivity `t` in [0,1] on every ramp,
   written from textbook immunophenotypes. For example: HSC = CD34+ CD38lo CD133+ CD45RA- CD45dim; CD38+ HSPCs
   split by CD123; pro-B = CD34+ CD19+; pre-B = CD34- CD19+ CD20- CD38hi CD44lo; mature B = CD19+ CD20hi CD22+
   HLA-DRhi CD45hi; plasma cells = CD38 extra-bright with CD19 low and HLA-DR low; T = CD3+ CD4/CD8; NK = CD3- CD7+
   CD45RA+, split by CD16; pDC = CD123hi HLA-DR+ CD4+ CD45RA+; monocytes = CD33+ CD14+ CD64+ CD11b/c+ HLA-DR+;
   basophils = CD123hi HLA-DR- CD33+ CD11b+. The score is `logit_c = sum_r w_r (2 t_cr p_r - t_cr^2)`, which is
   `-sum_r w_r (p_r - t_cr)^2` minus a term that is the same for every class. In other words, it is a weighted
   distance to each class's gate pattern.
3. **Small linear corrections (W0).** Myeloid-only markers (CD33, CD14, CD64) count directly against the NK, T and
   plasma classes. CD14, HLA-DR and CD64 count against basophils, and CD11b and CD13 against pDCs.
4. **Priors.** `0.15 * log(rough bone-marrow abundance)`. This is kept weak because the goal is macro-F1.
   Monocyte targets are softened (0.5–0.8) on markers that vary within the population (classical vs non-classical).

## Why I expect it to work
The labels come from hand-drawn gates on these same markers, and the model is a soft version of those gates. The
clipped ramps make it depend mostly on whether a cell is positive or negative, not on exact intensities, so it
should carry over from one donor to the other.

## Dev results (all 10 evaluations used)
Macro-F1 by evaluation: 0.513 (plain centroid) → 0.773 (ramps) → 0.802 → 0.833 → 0.842 → 0.889 → 0.894 → 0.904
→ 0.910 → **0.916** (final `weights.py`, accuracy 0.974).

Final per-class F1: HSC 0.86, HSPC CD123- 0.93, HSPC CD123+ 0.70, pro-B 0.93, pre-B 0.90, mature B 0.98,
plasma 0.80, CD4 T 0.99, CD8 T 0.99, NK CD16- 0.92, NK CD16+ 0.98, pDC 0.91, monocytes 0.99, basophils 0.95.

Main remaining errors:
- pre-B → mature B (144) and pre-B → plasma (30).
- HSC ↔ CD123- HSPC, and CD123- HSPC → CD123+ HSPC (a CD38 or CD123 threshold sitting inside a continuum).
- monocytes → CD16- NK (105).
- basophils → pDC (24).

Caveat: I adjusted thresholds and targets by hand after looking at the dev confusion matrices, so the dev score is
somewhat optimistic for the test donor. The test set also has many more pre-B cells relative to plasma cells, so
plasma precision may be lower on test.
