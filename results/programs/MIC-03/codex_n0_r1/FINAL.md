# Hand-written microbiome body-site classifier

`weights.py` defines `build(features, classes)` and returns NumPy arrays for
the requested five-class linear model with a 64-unit ReLU hidden layer.
Every coefficient is a fixed ecological judgment; no training, fitting,
sample profiles, labels, or evaluation feedback were used.

The linear part accumulates species evidence using `x + 5`, so an undetected
organism contributes zero. Rules use both taxonomic groups and explicit
species exceptions, including older MetaPhlAn3 names. Small intercepts provide
a stool fallback without imposing the strongly imbalanced class frequencies.
The hidden units strengthen abundant markers and coherent communities.
For example, `relu(x + 3)` begins contributing at approximately 0.1% relative
abundance; other thresholds emphasize roughly 0.3%, 1%, or 10% abundance.

- **Stool:** diverse intestinal anaerobes, Bacteroides, gut-associated
  Prevotella, bifidobacteria, and other intestinal specialists. Abundance
  bonuses also support low-diversity enteric and infant-like communities.
- **Oral cavity:** oral streptococci, Neisseria, Rothia, Haemophilus,
  Actinomyces, and periodontal anaerobes. Oral and intestinal species within
  the same genus receive different weights.
- **Skin:** Cutibacterium, skin-associated staphylococci and corynebacteria,
  Micrococcus, selected Acinetobacter, and Malassezia. Common environmental
  organisms contribute only weak evidence.
- **Vagina:** the principal vaginal Lactobacillus species, plus Gardnerella,
  Atopobium vaginae, Sneathia, Mobiluncus, and other anaerobic vaginal markers.
  This covers both Lactobacillus-dominated and bacterial-vaginosis-associated
  community compositions.
- **Nasal cavity:** Dolosigranulum pigrum, Corynebacterium accolens and
  C. pseudodiphtheriticum, selected Moraxella, and abundant S. aureus.
  Shared skin/nasal organisms support both classes, with species-specific
  weights and abundance bonuses resolving their competition.

The model should work because community composition reflects substantial
ecological differences between these sites. Presence across several related
markers supports diverse gut and oral communities, while abundance thresholds
help recognize sites dominated by just a few species. Shannon diversity and
observed species count are deliberately unused to limit reliance on sequencing
depth and study-specific detection patterns.

`build()` is deterministic and performs no file access, network access, or
process creation. It resolves features and classes by name, rather than fixed
column or output indices. Unrecognized species remain neutral unless they
match one of the documented taxonomic rules.

Validation passed with `python3 check.py` and
`python3 run.py verify_weights.py`. The latter passed all 18 fixed illustrative
compositions and checks for determinism, finite arrays, the hidden-unit budget,
absence centering, and feature/class permutation invariance. These synthetic
checks verify implementation and expected basic behavior; they cannot
establish accuracy or macro-F1 on real samples.

The main uncertainty is skin versus anterior nares: both can be dominated by
the same organisms. Mixed samples, contamination, and unusual low-diversity
communities can also be ambiguous. No hidden-test performance is claimed.
