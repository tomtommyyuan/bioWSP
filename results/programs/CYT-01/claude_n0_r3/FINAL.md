# Hand-written classifier for the 14 Levine_32dim bone-marrow populations

## What the model does
`weights.py` builds `logits = W0 x + b + W2 relu(W1 x + b1)` with H = 56 hidden units, and no weight is learned.

1. **Nearest-centroid part (W0, b, and the first 32 hidden units).** For each class I wrote down a typical
   asinh(v/5) level for 27 informative markers, using knowledge of haematopoiesis. Examples: HSCs CD34 4, CD38 1.2,
   CD133 3. Mature B cells CD19 3.5, CD20 4.5, CD22 3. Monocytes CD14/CD33/CD11c/CD64 around 4. Basophils CD123 4,
   HLA-DR around 0. pDCs CD123 4.5, HLA-DR 4.5, CD4 2.5. Unlisted markers default to a background level for that marker.
   Each marker has a hand-set spread σ_m: about 0.7 for decisive lineage markers (CD3, CD4, CD8, CD19, CD34, CD123),
   up to 1.5 for less certain ones (CXCR4, CD44, CD49d). Markers I judged uninformative get weight 0: CD235ab, CD61,
   CD41, CD47 and CD321.
   The logit is the Gaussian shared-diagonal-variance discriminant `Σ_m (μ_cm s_m − μ_cm²/2)/σ_m²`. Here
   `s_m = min(x_m, max_c μ_cm + 0.5)` is the marker clipped from above by one ReLU per marker, so an extreme
   signal cannot dominate the sum.
2. **Soft gates (24 hidden units).** Manual gating hinges on a few markers, so for each of 12 of them I add a
   saturating ramp `clip((x − lo)/(hi − lo), 0, 1)` built from two ReLUs. Each ramp pushes the classes that should be
   positive up and the classes that should be negative down, by a bounded amount:
   - CD3: T cells vs everything else.
   - CD19: B lineage.
   - CD34: progenitors and pro-B cells.
   - CD38: HSC vs CD38+ HSPCs.
   - CD123: CD123− vs CD123+ HSPCs, and pDC/basophils.
   - CD16: NK split.
   - CD4 and CD8: CD4 vs CD8 T cells.
   - CD20: pre-B vs mature B.
   - HLA-DR: basophils vs pDCs and monocytes.
   - CD14: monocytes.
   - CD7: NK cells.
   Each gate's thresholds sit at the low/high boundary I'd expect for that marker, about asinh 1.2–3.
3. **Prior.** Half of the log class frequency from the test counts given in TASK.md (0.5 × log count). It is only
   half-weighted because macro-F1 rewards the small classes.

## Why I expect it to work
The labels come from hand-drawn gates on these same protein signals. Most populations differ by large,
well-known on/off patterns: CD3/CD4/CD8 for T cells, CD19/CD20/CD34/CD38 for the B stages, CD7/CD16 without CD3 for
NK cells, CD123 with or without HLA-DR for pDCs vs basophils, and CD14/CD33/CD64/CD11b for monocytes. A
centroid classifier with sensible levels should separate these.

The soft gates put the decision boundaries for the gate-defined splits near plausible gate positions. On my own
prototype cells the boundaries fall at about: HSC/HSPC at CD38 ≈ 2.3, HSPC CD123− vs CD123+ at CD123 ≈ 1.8,
pro-B/pre-B at CD34 ≈ 1.8, NK CD16−/+ at CD16 ≈ 1.8, and T/NK at CD3 ≈ 0.8. Noisy versions of every prototype
(σ = 0.6 per marker) were classified 95–100% correctly. That is only a consistency check on my own numbers
(`sanity.py`), not evidence about real data.

## Expected weak points
Accuracy depends on how close my guessed marker levels are to the real ones, which I could not see. These are the
splits most at risk:
- The HSC/HSPC and CD123± HSPC boundaries, because the real gate positions are unknown.
- Pre-B vs plasma cells, which both have high CD38.
- Pro-B vs pre-B cells.
- CD16− NK cells vs CD3-dim T cells.
