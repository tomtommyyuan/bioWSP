# Hand-written classifier for 14 bone-marrow populations (Levine_32dim)

## What the model does
`weights.py` is a nearest-centroid classifier in a hand-defined "positivity" space. It is written exactly
in the form `W0 x + b + W2 relu(W1 x + b1)` with H = 33.

1. **Positivity per marker.** Each marker is rescaled to `p_m = (min(x_m, hi_m) - lo_m) / (hi_m - lo_m)`:
   about 0 when negative and 1 when clearly positive. Signal brighter than `hi_m` is ignored, so a cell
   brighter than I guessed is not penalised. Since `min(x, hi) = x - relu(x - hi)`, this takes one ReLU unit
   per marker (`W1 = I`, `b1 = -hi`). Most markers use the range asinh 0.5–2.3. Markers that every cell
   expresses at different brightness get their own ranges: CD45 3–5.5, CD38 1–4.5, CD44 2–5, CD45RA 0.5–3,
   CD8 0.8–2.8, CD123 0.5–3 and CD16 0.4–2.
2. **Class prototypes.** For each population I wrote the expected positivity of each marker from standard
   haematopoietic immunophenotypes. Some examples: HSC CD34+ CD38lo; HSPC CD34+ CD38+ with or without CD123;
   pro-B CD34+ CD19+; pre-B CD19+ CD20− CD38hi; mature B CD19+ CD20+ CD22+ HLA-DR+ CD38lo; T cells CD3+ CD7+
   with CD4 or CD8; NK cells CD3− CD7+ CD45RA+, with or without CD16; pDC CD123hi HLA-DR+ CD4+ CD45RA+;
   monocytes CD14+ CD33+ CD11b/c+ CD64+ CD13+; basophils CD123hi HLA-DR−.
3. **Shared per-marker precision** (importance), so that the Gaussian log-likelihood is linear in `p`.
   Lineage-defining markers are weighted most (CD3, CD19, CD34, CD20, CD16, CD7, CD38, CD123, CD14, HLA-DR).
   Markers that every cell or no cell expresses get weight 0 (CD47, CD321, CD235ab, CD61, CD41).
4. **Plasma-cell unit.** Plasma cells are the brightest CD38 cells in the marrow. One extra ReLU unit,
   `relu(CD38 − 5.3)`, adds 3 logits per asinh unit to the plasma class, and the plasma class gets a bias of
   −1.5. Without this, plasma acted as a catch-all for cells that were dim on everything.
5. **Small prior biases:** +0.5 for monocytes, which are common, and −0.25 for basophils.

Every number is a hand-set constant. Nothing is fitted, and `build()` only builds matrices from these tables.

## Why I expect it to work
The labels come from manual gates on these same markers. The classes are mostly separated by a few
lineage markers that are either clearly on or clearly off. Clipping signals into on/off positivity makes the
model robust to errors in my guesses of absolute intensity. Those errors were the main failure of my first,
unclipped version: monocytes came out far dimmer than I expected.

## Dev results (other donor; 9 of the 10 allowed evaluations used)
| step | change | macro-F1 | accuracy |
|---|---|---|---|
| 1 | linear nearest centroid on raw asinh levels | 0.530 | 0.634 |
| 2 | clipped positivity space (hidden ReLUs) | 0.612 | 0.655 |
| 3 | lower positivity ranges, plasma bright-CD38 unit | 0.692 | 0.782 |
| 4 | softer monocyte prototype, monocyte prior, stronger CD20/CD7 | 0.873 | 0.934 |
| 5 | pro-B/HSPC tweaks, CD8 range | 0.890 | 0.935 |
| 6 | CD38 weighted more for pre-B vs mature B, CD123 range | 0.920 | 0.951 |
| 7 | CD38 weighted further for B cells, HSPC CD38, CD16 range | 0.937 | 0.970 |
| 8 | plasma threshold 5.3, basophil CD45RA 0.5 | 0.941 | 0.970 |
| 9 | basophil CD45RA back to 0.2 (**final**) | **0.942** | **0.970** |

Final per-class F1 on dev: HSC 0.903, HSPC CD123− 0.959, HSPC CD123+ 0.909, pro-B 0.898, pre-B 0.820,
mature B 0.942, plasma 0.975, CD4 T 0.993, CD8 T 0.990, CD16− NK 0.969, CD16+ NK 0.974, pDC 0.912,
monocytes 0.995, basophils 0.945.

The largest remaining error is between mature B and pre-B: 389 mature B cells are called pre-B, and 62
pre-B cells are called mature B. Smaller errors are HSPC→HSC (29) and basophil→pDC (25). The test donor has
far more pre-B cells relative to mature B (2,783 vs 4,200, against 1,117 vs 4,107 on dev). So I expect pre-B
precision on test to be higher than on dev.

Caveat: the prototypes were adjusted by hand between dev evaluations based on the dev confusion matrices,
so the dev score is somewhat optimistic for the held-out donor.
