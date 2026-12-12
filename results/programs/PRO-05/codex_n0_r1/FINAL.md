# Hand-written protein compartment model

`weights.py` supplies `build(features, classes)` and returns 64 convolutional
filters, a 6-by-64 output matrix, and six score offsets. Filter widths range
from 1 to 32. The implementation uses NumPy, is deterministic, and performs
no file access, network access, or process creation in `build()`. Every weight
and output coefficient is specified by hand. There is no training or fitting.

## What the model recognizes

- **Cell membrane:** sustained hydrophobic helices, additional internal helices,
  helix density, terminal lipid-attachment motifs, and weaker PDZ-binding and
  signaling-domain evidence. An early signal peptide offsets membrane evidence
  because secreted proteins can also have that peptide.
- **Endoplasmic reticulum:** signal peptides and cleavage context, tail anchors,
  KDEL-family and dilysine retrieval signals, and protein-disulfide-isomerase
  active-site context. Cysteines and potential N-glycosylation sites add weaker
  evidence of secretory-pathway proteins.
- **Golgi apparatus:** short early membrane anchors with basic cytosolic tails
  and polar exits, Rab prenylation tails, and small contributions from coiled
  coils and secretory-pathway composition. Long membrane helices provide a
  counterweight to the short-anchor preference.
- **Mitochondrion:** arginine-rich, acid-poor N-terminal sequences and
  amphipathic import helices. The polar face of an import helix penalizes
  hydrophobic residues; strongly hydrophobic signal peptides supply opposing
  evidence. Internal mitochondrial-carrier and c-type cytochrome motifs help
  proteins without a visible presequence.
- **Nucleus:** compact and bipartite basic clusters, lysine-rich regions, RS
  and RGG repeats, C2H2 zinc fingers, RNA-recognition motifs, AT hooks,
  homeodomain recognition helices, and weaker disorder/composition evidence.
- **Cytoplasm:** primarily the absence of stronger sorting signals, supplemented
  by composition and kinase, small-GTPase, tubulin, and HSP70 domain motifs.
  Family motifs can support several outputs, reflecting shared localization.

## Input handling and rationale

Membrane-span searches stay within individual 500-position windows, so the
artificial join cannot create a membrane helix. Terminal motifs use the exact
coordinates of the provided record's ends. Most other motifs use maximum
pooling, which does not count a duplicated motif twice. Mean-pooled features
represent soft densities rather than unnormalized occurrence counts.

Composition contributions are centered using a residue-occupancy filter and
rough hand-specified background fractions. Padding therefore contributes no
composition evidence; shorter records contribute less evidence. All filter
biases are nonpositive, and a completely empty input activates no filters.

The six scores are independent, allowing multiple compartments. Log-odds of
the supplied approximate training prevalences set score offsets only; these
offsets cannot change within-compartment rankings or AUPRC. The zero threshold
is not calibrated on experimental observations.

These features should help because they encode physical requirements for
membrane insertion, protein import, retention, and nucleic-acid binding.
Internal motifs and broad composition provide some evidence when a partial
record omits its biological termini. Missing terminal signals are not treated
as proof that a compartment is impossible.

## Validation and limitations

Both permitted checks passed on the final model:

- `python3 check.py`: accepted 64 filters with widths 1–32, valid shapes and
  values, and execution on the supplied random synthetic inputs.
- `python3 run.py weights.py`: passed hand-constructed mechanism checks for
  nuclear import, internal membrane helices, ER retrieval, mitochondrial import,
  prenylation, Rab and peroxisomal tails, padding, deterministic construction,
  and avoidance of artificial membrane spans across the window boundary.

The synthetic checks verify implementation and qualitative behavior; they do
not estimate predictive performance. No real sequences, labels, or scoring
feedback were available. Localization through binding partners, regulation,
and missing sequence regions remains difficult. Golgi specificity is especially
limited because its architectural cues overlap with other membranes. The
linear output cannot enforce arbitrary combinations of distant signals, and
the microscopy-versus-curated-annotation shift remains unresolved.
