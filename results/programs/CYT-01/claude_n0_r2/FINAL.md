# Final model: hand-set prototype (LDA-style) classifier with clipped inputs

## What it does
- Every class has a hand-written expected level (asinh(v/5) scale) for each of the 24 markers that carry lineage
  information: CD45RA, CD133, CD19, CD22, CD11b, CD4, CD8, CD34, Flt3, CD20, CXCR4, CD45, CD123, CD14, CD33, CD11c,
  CD7, CD16, CD38, CD13, CD3, CD117, HLA-DR, CD64. The levels are on a rough scale: negative about 0.2–0.3, dim about
  1–2, positive about 3–4, bright about 4.5–5.5. The other 8 markers (CD235ab, CD321, CD47, CD15, CD44, CD61, CD49d,
  CD41) either don't separate these 14 populations or I can't guess their levels reliably, so they get weight 0.
- Each marker has one noise sd shared by all classes (0.7–1.3; markers I'm less sure of get a larger sd, for example
  CXCR4 and Flt3). With a diagonal Gaussian per class and shared variances, the log-likelihood is linear:
  `logit_c = Σ_m (μ_cm·x_m − μ_cm²/2)/sd_m² + 0.5·log(class count)`. I use half the log class frequency (from the
  counts in TASK.md) as the prior, so rare classes give fewer false positives but are not drowned out, which matters
  for macro-F1.
- The hidden layer only clips each used marker to [0, max-prototype + 0.7], computed as `relu(x) − relu(x − cap)`
  with 2 units per marker (48 of the 64 units). This stops one very bright or noisy channel from driving the
  decision. `W0` is zero, and all class scores come through `W2`.

## Why I expect it to work
The labels come from hand-drawn gates on these same markers, and the prototypes follow the standard gating logic:
- **CD34+ compartment:** CD34+ CD38lo means HSC. CD34+ CD38+ is split by CD123 (and CD45RA/Flt3, which are higher
  on CD123+ CMP/GMP-like cells). Pro-B cells are CD34+ CD19+ with no myeloid markers (CD33, CD13, CD117).
- **B lineage:** pre-B cells are CD19+ CD34− CD20lo CD38hi. Mature B cells are CD19+ CD20hi CD22hi CD45RAhi
  CD38lo. Plasma cells are CD38 very bright, with CD19, CD20 and CD22 low, HLA-DR and CD45 lower.
- **T and NK cells:** T cells are CD3+ CD7+, split by CD4 vs CD8. NK cells are CD3− CD7+ CD45RA+ HLA-DR−, split by
  CD16 (CD16+ NK cells also have more CD11b and CD11c).
- **Other populations:** pDCs are CD123 bright, HLA-DR+, CD4 dim, CD34−, CD33/CD11c low. Basophils are CD123 bright,
  HLA-DR−. Monocytes are CD14+ CD33++ CD13+ CD11b+ CD11c+ CD64+ HLA-DR+.

Every pair of classes differs by several prototype standard deviations on at least one gating marker. The clipping
and the conservative sds keep the model from relying on any single noisy marker.

## Checks
- `python3 check.py` passes.
- `sanity.py` (run with `python3 run.py sanity.py`) is a consistency check of my own prototypes, not real data. Each
  clean prototype maps to its own class. When I add noise (sd 0.9) to the prototypes, the confusions are mostly
  within the CD34+ subsets and pre-B/pro-B/plasma, as I expected. This doesn't say whether the prototype levels match
  the real data. That is the main risk, mostly for the boundaries that depend on exact thresholds: CD38lo vs CD38+
  among CD34+ cells, the CD123 cut among HSPCs, the CD20 cut between pre-B and mature B cells, and the CD16 cut among
  NK cells.
