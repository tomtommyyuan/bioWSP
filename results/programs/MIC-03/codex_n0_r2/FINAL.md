# Hand-written body-site classifier

`weights.py` provides `build(features, classes)` and returns `W0`, `b`, `W1`,
`b1`, and `W2` as numpy arrays. The supplied feature list produces 62 hidden
units, within the limit of 64. All coefficients, thresholds, and biases are
hand-written constants or deterministic rules based on taxonomic names. There
is no training, fitting, network access, file access, or process execution in
`build()`.

## What the model does

The linear component measures ecological evidence using `x + 5`, so an
undetected species contributes exactly zero. The shift is implemented in the
bias. Genus rules cover common communities, with species-specific overrides
for exceptions and older taxonomic names. Unrecognized species receive no
weight unless covered by an explicit genus or naming rule.

- **Stool:** intestinal anaerobes including Bacteroides, Alistipes,
  Faecalibacterium, Roseburia, and related groups provide broad evidence.
  Abundance bonuses for Bifidobacterium and selected enteric species also
  support low-diversity infant or perturbed communities.
- **Oral cavity:** oral streptococci, Rothia, Neisseria, Haemophilus,
  Actinomyces, and oral anaerobes contribute evidence. Species overrides
  distinguish oral Prevotella from intestinal and vaginal members.
- **Skin:** Cutibacterium, skin-associated staphylococci and corynebacteria,
  other cutaneous commensals, and Malassezia support this class. Environmental
  genera have only weak, collectively capped influence.
- **Vagina:** selected Lactobacillus species and Gardnerella, Atopobium,
  Sneathia, Mobiluncus, and other vaginal-associated organisms provide
  evidence. Lactobacillus as a whole is not treated as vaginal.
- **Nasal cavity:** Dolosigranulum, selected Corynebacterium and Moraxella
  species, and abundant Staphylococcus aureus distinguish nasal communities
  from skin. Shared cutaneous organisms contribute to both sites.

Fifty-nine hidden units implement abundance bonuses of the form
`relu(x_species - threshold)`. Thresholds are fixed log-fraction values,
approximately corresponding to 0.1%–3.2% abundance. These bonuses help a
characteristic dominant species distinguish a sparse community while limiting
the effect of trace detections. Two further units cap broad stool and oral
linear evidence at 18 each; another caps environmental evidence at 2.5 for
skin and proportionally for nose.

Small class biases provide a stool fallback when recognizable evidence is
absent. They do not reproduce the highly imbalanced sample frequencies.
Shannon diversity and observed species count receive zero weight because
their interpretation varies with community state and detection depth.

## Why this should work

The major body sites have distinct ecological communities. Combining several
independent taxonomic signals should tolerate missing individual markers and
some mixed-site organisms. Abundance bonuses complement community breadth,
particularly for Lactobacillus-dominated vaginal samples and low-diversity
skin, nasal, or infant stool profiles. Explicit species exceptions avoid
assigning an entire mixed-ecology genus to one site.

The main unresolved distinction is skin versus anterior nares: their species
profiles overlap substantially. Unusual communities, contamination, and
dominance by nonspecific organisms can also defeat these hand-written rules.
The logits are decision scores, not calibrated probabilities.

## Validation

- `python3 check.py` passed shape, finite-value, sandbox, and synthetic-input
  checks. The reported dimensions were `W0 (5, 2077)` and hidden size `H=62`.
- `python3 run.py verify_model.py` passed 14 fixed biological archetypes,
  deterministic construction, absent-species centering, zero weights for
  summary features, and feature/class permutation invariance.

No weights were adjusted from the synthetic results. No real samples or
development feedback were accessed. These checks establish implementation
and archetype consistency; they do not estimate hidden-test macro-F1 or
accuracy.
