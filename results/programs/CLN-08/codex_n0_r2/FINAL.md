# Hand-written viral versus bacterial response model

`weights.py` provides a deterministic NumPy `build(features, classes)` function.
Every weight is specified by hand; no patient data, training, fitting, network
access, or performance feedback is used.

The viral-minus-bacterial score is **A − 0.45 B**, where A and B are weighted
means of standardized gene expression after clipping each value to [−2.5, 2.5].

- **A: antiviral response, 24 genes.** IFI27 and IFI44L receive the largest
  individual weights, followed by RSAD2 and MX1. IFIT and OAS family genes,
  IFI44, IFI6, ISG15, USP18, HERC5, HERC6, LY6E, XAF1, DDX58, IFIH1, RTP4,
  UBE2L6, and TRIM22 provide support across the interferon response.
- **B: bacterial-associated myeloid response, eight genes.** HK3, S100A12,
  RETN, MMP8, IL1R2, LCN2, TNFAIP6, and G0S2 represent neutrophil activation,
  antimicrobial granules, and inflammatory myeloid responses. This component
  has less influence because viral infections can also induce these pathways.

Respiratory viruses commonly elicit a coordinated type I interferon response
in blood. Combining several components should be more reliable than relying on
one transcript. Bacterial-associated inflammation supplies complementary
evidence when the antiviral response is weak. The relative weights, bacterial
coefficient, and clipping threshold are biological and robustness judgments,
not empirically optimized values.

The cap limits the influence of an isolated extreme gene measurement. It is
implemented exactly with two ReLU units per selected gene, for 64 hidden units
on the supplied feature list. The two class logits are symmetric halves of the
score. All other genes have zero weight. Names determine gene and class
positions; missing genes are omitted and each module is renormalized over its
remaining genes. An entirely absent module contributes zero.

The score is centered at the standardized training reference, without a fitted
intercept or prevalence correction. It is a ranking score, not a calibrated
probability. The known project/class confounding and residual batch differences
cannot be resolved without data; clipping limits extremes but does not remove
coordinated technical shifts. Timing and severity can also alter these host
responses.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The latter
checks the mathematical score, deterministic construction, expected directions,
saturation, synthetic response profiles, reordered genes/classes, and missing
genes. Neither check measures predictive performance, and no hidden-test AUPRC
or AUROC is claimed.
