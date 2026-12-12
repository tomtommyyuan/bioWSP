# Hand-written PBMC classifier

The final model is in `weights.py`. Its `build(features, classes)` returns
deterministic NumPy `float32` arrays with the required dimensions. Every weight
is a written biological heuristic. No observations were accessed, no parameters
were fitted, and the supplied class frequencies were not used as priors.

## Biological design

The model combines independent markers rather than depending on detection of
the transcript encoding a single surface antigen.

| Decision | Main RNA evidence |
| --- | --- |
| B cell | CD79A/B, MS4A1, BANK1, CD19, CD22, with weaker support from antigen-presentation genes |
| CD14 monocyte | FCN1, CD14, VCAN, S100A8/A9/A12, LYZ, and a broad myeloid program |
| NK cell | NKG7, GNLY, KLRD1, PRF1, granzymes and FGFBP2; CD3/TCR expression supplies counterevidence |
| T-cell lineage | CD3D/E/G, TRAC, TRBC1/2, CD2, LCK, CD6 and LAT |
| Naive versus memory CD4 | CCR7, LEF1, TCF7 and MAL favor naive; S100A4, GZMK, KLRB1, ANXA1 and related genes favor memory |
| CD8 identity | CD8B and CD8A, with modest CD4/helper counterevidence |
| Treg | FOXP3, IL2RA, CTLA4, IKZF2 and RTKN2, supported by several regulatory markers; IL7R supplies counterevidence |

IL7R dropout alone cannot produce a Treg prediction: positive regulatory
evidence must overcome a negative regulatory-score intercept. Conversely,
several regulatory markers can compensate for undetected FOXP3.

## Architecture

There are 49 hidden units. Forty-eight implement caps on selected marker
contributions using `min(x, c) = x - relu(x - c)`. This limits the influence
of exceptionally abundant individual transcripts while retaining evidence
from multiple genes. The maturation contrast remains linear.

Let `T` be shared T-lineage evidence, `D` the naive-minus-memory contrast,
`C` CD8 evidence, and `R` regulatory evidence, including their intercepts.
The four T-cell logits are:

- CD4 memory: `T - D/2`
- CD4 naive: `T + D/2`
- CD8 naive: `T + abs(D)/2 + C`
- Treg: `T + abs(D)/2 + R`

The final hidden unit implements the shared maximum using
`abs(D)/2 = -D/2 + relu(D)`. This lets regulatory evidence identify both naive
and memory Tregs. It also preserves CD8 identity in cells with an effector
RNA program: the protein-defined CD45RA-positive category can include such
cells, and the task has only one CD8 class.

## Validation and limits

- `python3 check.py` passed the sandbox, shape, value and execution checks.
- `python3 run.py validate_model.py` passed 16 fixed biological examples,
  including marker dropout, both Treg maturation states, and NK versus
  cytotoxic CD8 distinctions.
- Reversing feature and class order preserved the corresponding logits;
  repeated builds returned identical arrays.
- The weights were not adjusted using these examples.

These are implementation and biological-consistency checks, not an estimate
of hidden-test performance. RNA dropout and imperfect RNA/protein agreement
remain limitations, especially for Tregs and central-memory versus naive
CD4 cells. Gene-level PTPRC counts cannot distinguish CD45RA from CD45RO,
so the model uses maturation programs rather than treating PTPRC as an
isoform-specific marker. Hidden-test macro-F1 and accuracy are unknown.
