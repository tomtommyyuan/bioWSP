# Hand-written intrinsic-disorder model

The final model is in `weights.py`, exposing `build(features, classes)`. It is
candidate 8, selected by the highest observed dev AUPRC: **0.8885**. Its AUROC is
**0.9011**, sensitivity **0.7477**, and specificity **0.9431**. The evaluated
source SHA-256 prefix is `c25c2b3a2f0a`.

## How it works

The model has 30 convolutional filters and uses only amino-acid identity. Every
weight, threshold, and output coefficient is specified by hand. It uses NumPy,
is deterministic, and performs no file access, network access, subprocess calls,
training, optimization, or regression in `build()`.

- **Disorder propensity:** the published TOP-IDP amino-acid scale supplies the
  main signal. Explicit biochemical adjustments lower Cys and His propensity
  and modestly raise Arg and Asn propensity. These adjustments reflect compact
  Cys/His-containing domains and polar or basic mammalian disordered regions.
- **Sequence context:** most propensity weight goes to a 31-residue convolution
  averaged over a 65-residue window, giving a maximum span of 95 residues.
  Smaller contributions at widths 31, 9, and 1 preserve some local information.
  Opposite pairs of rectifiers implement signed linear averages exactly.
- **Hydropathy and charge:** normalized Kyte-Doolittle hydropathy rewards
  hydrophobic depletion. Separate positive and negative net-charge filters
  activate beyond an absolute local imbalance of 0.10.
- **Low complexity:** thresholded enrichment in P, S, Q, N, G, A, T and several
  residue groups rewards compositionally repetitive segments. Activation is
  averaged over broader context to reduce isolated fluctuations.
- **Evidence for order:** hydrophobic clusters, strongly hydrophobic segments,
  Cys enrichment, and a four-heptad hydrophobic pattern lower the score. The
  heptad filter penalizes proline and glycine and takes a maximum across seven
  alignments, helping recognize coiled coils despite their charged composition.
- **Folding-core scarcity:** a separate nonlinear filter rewards a low local
  fraction of bulky hydrophobic residues. This also helps neutral polar and
  glycine-rich sequences that lack enough hydrophobic material for a core.
- **Protein ends:** constant-channel filters detect missing context and provide
  a modest terminal-disorder prior, partially compensating for zero padding.

The ordered output is zero; the disordered output is a weighted sum of these
features with bias -0.95. Its difference from the ordered output determines the
ranking. The scores are not calibrated probabilities.

These signals should distinguish long polar, charged, repetitive regions from
segments capable of stabilizing a compact fold. Coiled-coil and hydrophobic
filters address some exceptions to simple composition-based prediction. The
model cannot represent long-range contacts, binding partners, or experimental
conditions; the dev results do not establish hidden-test performance.

## All dev evaluations

Exactly 10 successful dev evaluations were used, each on 14,846 residues with
known labels. No training, dev, or test sequences or residue labels were
inspected. Changes were manually specified biochemical variants; the aggregate
dev scores were used to compare and select them.

| Call | Variant | AUPRC | AUROC | Sensitivity | Specificity |
|---:|---|---:|---:|---:|---:|
| 1 | Initial multiscale chemistry model | 0.8541 | 0.8785 | 0.6816 | 0.9261 |
| 2 | More broad context; charge and repeat pooling widened | 0.8686 | 0.8874 | 0.6921 | 0.9424 |
| 3 | Further emphasis on broad context | 0.8756 | 0.8918 | 0.7012 | 0.9509 |
| 4 | Add hydrophobic heptad/coiled-coil filter | 0.8764 | 0.8917 | 0.7012 | 0.9520 |
| 5 | Adjust Cys, His, Arg, and Asn propensities | 0.8787 | 0.8946 | 0.7115 | 0.9473 |
| 6 | Broad context dominates; hydropathy entirely broadly averaged | 0.8833 | 0.8956 | 0.7156 | 0.9548 |
| 7 | Add terminal-context correction | 0.8855 | 0.8987 | 0.7268 | 0.9494 |
| **8** | **Add folding-core scarcity; final model** | **0.8885** | **0.9011** | **0.7477** | **0.9431** |
| 9 | Add individual D/E/K/R/His enrichment filters to 8 | 0.8881 | 0.9010 | 0.7484 | 0.9425 |
| 10 | From 8: all propensity broadly averaged; broaden structural signals | 0.8856 | 0.8955 | 0.7460 | 0.9465 |

Variants 1–9 are cumulative; variant 10 starts from variant 8. Variant 8 was
restored unchanged after the final evaluation.

## Validation

`python3 check.py` validates the final model's dimensions, finite values,
sandboxed construction, and synthetic forward execution.

`python3 run.py synthetic_checks.py` independently evaluates the specified
forward calculation on constructed sequences. Acidic, Ser/Pro-rich, Gln-rich,
Gly-rich, and basic sequences score as disordered and rank above hydrophobic,
amphipathic-heptad, and Cys-rich controls, which score as ordered. Lengths
1, 2, 9, 31, 32, 65, and 97 also produce finite scores of the expected shape.
These are illustrative biochemical checks, not additional performance data.
