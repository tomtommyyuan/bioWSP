# Hand-written pancreatic cell classifier

`weights.py` implements `build(features, classes)` with NumPy arrays for the
specified model. It has 22 ReLU hidden units, a zero linear bypass, and zero
output biases. Every coefficient is a fixed, hand-written biological heuristic;
there is no training, fitting, randomness, file access, network access, or
process creation in `build()`.

The four endocrine classes use GCG, INS, SST, and PPY, respectively. Hormone
evidence starts above a fixed expression threshold to discount ambient RNA;
INS has the highest threshold because insulin transcripts are particularly
abundant. Shared endocrine markers, including CHGA, CHGB, CPE, and secretogranins,
support all four endocrine classes. Additional subtype markers include TTR/ARX
for alpha, IAPP/G6PC2/PCSK1 for beta, HHEX/GHSR for delta, and PYY for gamma.

The remaining classes combine multiple markers: digestive enzymes and acinar
regulators; ductal keratins, CFTR, and epithelial transport genes; vascular
endothelial adhesion and receptor genes; and stellate extracellular-matrix,
retinoid, and mural-cell genes. The stellate panel covers both activated and
quiescent states. Broad or overlapping markers receive relatively small weights.

Marker modules subtract a background allowance and reduce their slope above a
fixed score. This limits domination by large sets of correlated markers while
retaining distinctions between strong profiles. Acinar markers have a larger
background allowance because digestive-enzyme RNA can contaminate other cells.
No frequency-based class priors penalize the rarer populations.

These markers should distinguish the eight major pancreatic lineages, while
redundant supporting genes provide some tolerance to dropout. Exact thresholds
and scales are assumptions, not estimates from this dataset. Mixed cells,
unusual states, and severe contamination remain potential sources of error.

Validation passed with `python3 check.py` and
`python3 run.py validate_model.py`.
The latter checks deterministic construction, finite values, name-order
invariance, and fixed synthetic examples covering all eight classes, quiescent
stellates, ambient transcripts, and loss of hormone-supporting genes. These are
sanity checks only: no real-data accuracy or macro-F1 has been measured.
