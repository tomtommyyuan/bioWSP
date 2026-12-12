# Hand-written classifier for the 14 Levine_32dim bone-marrow populations

## What the model does
1. **Linear part: a nearest-centroid / shared-diagonal-Gaussian discriminant.**
   For each of the 14 populations I wrote the level I expect each of the 32 markers to have on the
   asinh(v/5) scale (`PROFILE` in `weights.py`). As a rough guide, about 0.3 means negative, 1–2.5 means dim and 3.5–5.5 means positive or bright.
   Any marker I did not set for a class takes one shared default value, so it has no effect on the
   decision. Every marker also gets one within-class SD that all classes share (`SD`).
   Markers I am unsure of (CXCR4, CD44, CD49d, CD47, CD321, Flt3, CD45RA) get a larger SD, so they
   count for less. The markers the gates are drawn on (CD38, CD123, CD20, CD16) get a smaller SD,
   so they count for more. Then
   `W0[k] = mu_k / s^2` and `b[k] = -0.5 * sum(mu_k^2 / s^2) + 0.5 * log(prior_k)`.
   The priors come from the class counts in TASK.md. I use only half the log-prior so that rare
   classes, which carry as much weight in macro-F1 as common ones, are not swamped.
2. **Hidden layer: 12 ReLU "gate vetoes".** Each unit is `relu(±(marker − threshold))` on one gating
   marker. It lowers the logits of classes whose defining gate is clearly on the wrong side, for example:
   - a cell with CD34 < 2 cannot be an HSC, an HSPC or a pro-B cell;
   - a cell with CD34 > 2.8 cannot be in any of the CD34− classes;
   - T cells need CD3; a CD3+ cell cannot be in any non-T class;
   - B-lineage classes need CD19, and HSPCs must be CD19−;
   - pDCs and basophils need CD123; pDCs, monocytes and mature B cells need HLA-DR, and basophils must be HLA-DR−;
   - monocytes need CD14; CD8 T cells need CD8 and CD4 T cells need CD4.

   These units make the model act more like the manual gating hierarchy. They stop a cell from being
   pulled into a class because its other markers look right while its defining marker is wrong.

## Biology encoded (main points)
- HSC vs. CD38+ HSPC: they differ almost only in CD38. The boundary is near asinh ≈ 2.2.
- CD123− vs. CD123+ HSPC: they differ almost only in CD123. The boundary is near 2.2.
- B lineage:
  - pro-B = CD19+ CD34+ CD38hi;
  - pre-B = CD19+ CD34− CD20lo, CD38hi, CD44lo, CD45 dim;
  - mature B = CD20hi, CD22hi, CD45RA+, HLA-DR very bright, CD45 bright;
  - plasma cells = CD38 very bright, CD19 dim, CD20− and CD22−, HLA-DR and CD45 lower.
- T and NK cells:
  - CD4 T and CD8 T are CD3+ CD7+ and are split by CD4 vs. CD8;
  - NK cells are CD3− CD7+ CD45RA+ and are split by CD16 (boundary near 2.6);
  - CD16+ NK cells also have more CD11b, CD11c and CD8.
- Myeloid cells:
  - pDCs = CD123 very bright, HLA-DR+, CD45RA+, CD4 dim, CD34−;
  - basophils = CD123 bright, HLA-DR−, CD33+, CD11b+, CD13+, CD38+;
  - monocytes = CD14, CD33, CD11b, CD11c, CD13, CD64 and HLA-DR bright, CD4 dim.

## Why I expect it to work
The populations were gated by hand on these same markers, and most pairs of classes are separated by
one or two strongly expressed lineage markers (CD3, CD19, CD34, CD14, CD123/HLA-DR, CD16, CD4/CD8).
Linear boundaries handle that well, and the vetoes enforce the gate logic. I checked the model only
on synthetic cells drawn around my own prototypes (`test_proto.py`):
- each prototype is assigned to its own class;
- with Gaussian noise added, nearly all synthetic cells land in their own class;
- the boundaries on the gating markers sit where intended.

## Main risks
- My guesses for absolute marker levels may be off, especially for the dim markers.
- The real gate thresholds are unknown; this matters most for HSC vs. HSPC on CD38, the two HSPC
  classes on CD123, pre-B vs. mature B on CD20, and the two NK classes on CD16.
- Neighbouring classes on the same continuum will probably absorb some of each other's cells.
