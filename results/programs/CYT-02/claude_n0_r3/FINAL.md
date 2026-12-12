# Final model: a hand-written prototype (nearest-centroid) classifier

## What it does
`weights.py` gives each of the 23 populations an expected marker profile `mu[k]` on the asinh(v/5) scale, written by
hand from textbook immunophenotypes. The scale I used: about 0.3 for negative, about 1.5 for dim, 2.5–3 for
intermediate and 3.5–5 for bright. Cells are scored with a shared-diagonal-Gaussian discriminant, which is linear
(no hidden layer):

    logit_k = sum_m (mu_km * x_m - mu_km^2 / 2) / sigma_m^2  +  0.3 * log(prior_k)

So `W0 = mu / sigma^2` and `b = -|mu|^2_sigma / 2 + 0.3 log prior`. This is nearest-centroid classification, with a
small push toward the larger classes. The class sizes come from the test-set counts listed in TASK.md. I set sigma to
0.8–0.85 for most markers and 1.0 for CD45, because I am less sure of CD45's absolute level.

## Main phenotypes encoded
- **Progenitors** are CD34+ and CD45-dim.
  - HSC: CD38lo, CD90+
  - MPP: CD38lo, CD90−
  - CMP: CD38+, CD45RA−, CD123 intermediate
  - GMP: CD38+, CD45RA+, CD123 intermediate
  - MEP: CD38+, CD45RA−, CD123−
- **B lineage** is CD19+.
  - Pre-B I: CD34+, CD38 bright, CD20−
  - Pre-B II: CD34−, CD38 bright, CD20 low
  - Immature B: CD20+, CD38 high
  - Mature B: CD20 bright, CD45RA+. The CD38mid and CD38lo groups differ only in CD38 level.
  - Plasma cells: CD38 very bright, CD45 dim, CD19 low, CD20−, CD45RA−
- **T cells** are CD3+ and CD45 bright. CD4 or CD8 gives the lineage. Naive cells are CD45RA+ with higher CD38;
  mature (memory) cells are CD45RA low with lower CD38.
- **NK cells**: CD3−, CD45RA+, CD38+, CD8 dim, CD11b dim.
- **pDC**: CD123 bright, CD45RA+, CD4 intermediate, CD33 low.
- **Myeloid cells**
  - Monocytes: CD33 bright, CD4 dim to intermediate. The three monocyte groups differ only in CD11b
    (low, mid or high).
  - Myelocytes: CD33 intermediate, CD11b+, CD4−, CD45RA−
- **Erythroblasts**: CD45 negative, every marker negative.
- **Megakaryocytes**: CD45 dim, slightly raised background on several markers.

## Why I expect it to work, and where it may not
The populations were gated by hand on these same protein signals, so a profile per population with a distance rule
follows the gating logic directly. As a sanity check, I ran the model on synthetic cells drawn around the prototypes
(`selftest.py`). This only shows the model is consistent with its own prototypes, not that it fits the real data:

- With noise at half the assumed sigma, 98% of synthetic cells were assigned to the right class.
- At 0.8× the assumed sigma, 90% were.

The remaining confusions were between neighbours that differ on a single marker: CD38mid vs CD38lo mature B, the
three CD11b monocyte groups, HSC vs MPP, and Erythroblast vs Megakaryocyte.

On real data, the main risks are:
- The true brightness of each antibody may differ from my assumed levels.
- The gate thresholds between neighbouring groups are unknown. This affects CD38mid vs CD38lo B, the CD11b-graded
  monocytes, and naive vs mature T cells.
- Megakaryocytes vs erythroblasts is the least certain call, because the defining markers (CD61/CD41, CD235/CD71)
  are not in this panel.
