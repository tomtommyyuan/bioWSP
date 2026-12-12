# Hand-written cortical-layer classifier

`weights.py` implements `build(features, classes)` using only NumPy and
hand-specified constants. It returns the required linear weights and one
ReLU hidden layer with 61 units and 63 active genes. It performs no fitting, file access, network access,
process creation, or random sampling. Gene and class names determine all
indices; unselected genes have zero weight.

The classifier combines overlapping biological evidence:

| Class | Main evidence |
| --- | --- |
| L1 | AQP4/GFAP/GJA1 astrocyte and glia-limitans signal; RELN, NDNF, CXCL14; relatively little neuronal signal |
| L2 | HPCAL1, CUX2, CALB1/CALB2, LINC00507, CBLN2 |
| L3 | FREM3, CARTPT, SCN3B, RASGRF2, with weaker neurofilament and upper-layer evidence |
| L4 | RORB and TRABD2A, supported by RPRM and SCN4B |
| L5 | PCP4, FEZF2, BCL11B, ETV1, HTR2C, CRYM |
| L6 | KRT17, TLE4, FOXP2, SYT6, THEMIS, with additional deep-layer and subplate-like evidence |
| WM | MBP, PLP1, MOBP and other mature oligodendrocyte/myelin genes, relative to neuronal expression |

These are enrichment cues, not claims that each gene is exclusive to one
layer. Shared markers contribute to neighboring layers, and selected
superficial/deep markers provide modest negative evidence against distant
layers. PCP4 and MBP also align with the annotation procedure described in
`TASK.md`.

Each selected marker contributes a capped linear function of its supplied
log-normalized expression. The identity
`min(x, cap) = x - relu(x - cap)` compiles this directly into the permitted
architecture. Caps are lower for sparse regulatory/laminar markers and
higher for abundant structural or myelin transcripts. This limits the
influence of a single strongly expressing cell in a mixed-cell spot.

A broad neuronal module reduces L1 and WM scores in neuron-rich tissue.
Two bounded ramps add evidence for myelin or astrocyte expression that is
high relative to neuronal expression. Small class intercepts set evidence
thresholds; L3 is the fallback for an entirely zero profile. Intercepts are
not fitted to the disclosed class counts, and logits are not calibrated
probabilities.

The model is expected to exploit laminar gene enrichment and the strong
gray/white-matter distinction. Its chief limitations are dropout, mixed
cell populations, shared expression across neighboring layers, donor
variation, and imperfect manual labels. It has no spatial coordinates or
neighbor information. No real profiles or validation scores were used, so
hidden-test accuracy or macro-F1 cannot be estimated from this work.

Both `python3 check.py` and `python3 run.py verify_model.py` passed.
The returned shapes are `W0=(7,33538)`, `b=(7,)`, `W1=(61,33538)`,
`b1=(61,)`, and `W2=(7,61)`; all arrays use finite float32 values.
The local verification checks shapes, finite values, determinism, name-based
indexing, marker saturation, and fixed illustrative marker signatures.
Those signatures are implementation checks only, not a performance test;
they are not used to fit or select weights.
