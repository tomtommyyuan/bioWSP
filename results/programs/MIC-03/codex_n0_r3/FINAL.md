The final classifier is in `weights.py`. Its `build(features, classes)` function
returns deterministic NumPy arrays for the specified model: `W0` has shape
`(5, 2077)`, and the optional hidden layer has 64 units. Every coefficient and
threshold was chosen by hand from microbiome ecology. No training, fitting,
optimization, real sample access, or network access was used. The function only
uses its arguments and NumPy; it performs no file access or process creation.

The linear branch accumulates body-site evidence from species and genus names.
Bias offsets make each species contribute in proportion to `x + 5`, so an
undetected species contributes exactly zero. Species-specific rules override
genus defaults, including older names and species assigned to placeholder
genera. This matters for organisms such as Eubacterium rectale and for genera
whose members occupy different sites, especially Prevotella, Corynebacterium,
Streptococcus, and Lactobacillus.

The biological evidence includes:

- Stool: Bacteroides, Alistipes, common intestinal anaerobes, bifidobacteria,
  intestinal archaea, and selected enteric organisms. Explicit abundance signals
  also support low-diversity infant or enteric communities.
- Oral cavity: oral streptococci, Rothia, oral Prevotella, Veillonella,
  Haemophilus parainfluenzae, Neisseria, Actinomyces, and plaque-associated taxa.
  Species explicitly designated as oral taxa provide additional evidence.
- Skin: Cutibacterium, several coagulase-negative staphylococci, selected
  corynebacteria, Micrococcus, Dermabacter, Lawsonella, and Malassezia.
- Vagina: the characteristic vaginal lactobacilli, plus Gardnerella,
  Atopobium vaginae, Sneathia, Mobiluncus, and other associated anaerobes. This
  supports both Lactobacillus-dominated and diverse vaginal communities.
- Nasal cavity: Dolosigranulum pigrum, Corynebacterium accolens and
  C. pseudodiphtheriticum, selected Moraxella species, and Staphylococcus aureus.
  Shared skin/nasal organisms contribute to both scores with different weights.

Two hidden units reduce the marginal contribution of very large gut and oral
community scores. Above 24 evidence units, additional evidence retains 20% of
its original slope for stool and 30% for oral cavity. The other 62 units reward
substantial abundance of selected species through `relu(x + 3)`, which begins
near 0.1% relative abundance. Cutibacterium acnes uses `relu(x + 2.5)`, beginning
near 0.315%, to reduce sensitivity to trace detection. These terms distinguish
abundant community members from small incidental signals.

Small class biases resolve weak-evidence cases without reproducing the extreme
stool frequency in the dataset. Shannon diversity contributes only weakly;
observed species count has zero weight because it is sensitive to measurement
depth. The model is expected to work because communities at these sites differ
in both their characteristic species and their dominant organisms.

Validation completed successfully with `python3 check.py`. The additional
`python3 run.py validate_model.py` check passed 20 fixed illustrative profiles
covering all five classes, including shared organisms and mixed communities.
It also checked finite weights, deterministic construction, nondetection-floor
centering, and invariance to feature and class ordering. These examples were
used for smoke checks, not fitting; the weights were unchanged after validation.

There is no estimate of hidden-test performance. Skin and anterior-nares
communities overlap substantially, and unusual dominant organisms, strong
contamination, or mixed-site profiles can defeat these rules. Synthetic checks
establish implementation consistency and behavior on the stated examples;
they do not establish macro-F1 or real-world accuracy.
