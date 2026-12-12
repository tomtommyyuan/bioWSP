# Final hand-written body-site classifier

The final model is `weights.py`, evaluation 10, with reported SHA-256 prefix
`9d3fe9964b01`. Development macro-F1 is **0.9122** and accuracy is **0.9916**
(4,619 correct predictions among 4,658 samples). All 10 permitted development
evaluations were used. The hidden test set was not accessed.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays for the specified
linear-plus-ReLU model. Every coefficient is a hand-written constant or follows
an explicit rule based on species, genus, family, or class names. The function
does not read files, access the network, or launch processes. No optimizer,
regression, gradient updates, or automated parameter search was used. Rules were
manually revised after inspecting the permitted aggregate development reports.

The linear component scores species using `x + 5`. Its centering is incorporated
into the bias, making undetected species contribute zero evidence. The model
uses taxonomy rules with species-level exceptions to distinguish gut anaerobes,
oral communities, skin residents, vaginal communities, and nasal residents.
Exceptions cover old taxonomy and species filed under a different genus.

The 64 hidden units consist of 62 individual abundance thresholds and two units
that provide a bounded gut-community bonus. Individual thresholds usually start
at `x = -2`, approximately 1% abundance. The more broadly distributed
Lactobacillus gasseri and L. paragasseri have a higher threshold of `x = -1.5`,
approximately 3.16%. The community units add
`2 * relu(G - 3) - 2 * relu(G - 6)`, where G sums centered log-abundance evidence
from selected core gut taxa. This bonus is bounded between zero and six for
valid inputs.

The main ecological rules are:

- Stool: diverse obligate gut anaerobes, enteric facultative organisms, and
  dominant bifidobacteria or enteric organisms in sparse communities.
- Oral cavity: oral streptococci, Neisseria, Rothia, oral Prevotella,
  periodontal organisms, and explicitly named oral taxa. Organisms commonly
  shared with the gut receive weaker oral abundance bonuses.
- Skin: Cutibacterium, selected staphylococci and corynebacteria, other recognized
  skin residents, and Malassezia. Species-level rules help separate skin from
  the nasal cavity.
- Vagina: dominant characteristic lactobacilli, Gardnerella, Atopobium vaginae,
  and anaerobic vaginal-community organisms. Trace detections have less
  influence than dominant organisms.
- Nasal cavity: Dolosigranulum, Corynebacterium accolens and C. pseudodiphtheriticum,
  selected Moraxella, and appropriate staphylococcal/corynebacterial abundance
  patterns.

Shannon diversity and observed species count have zero weights. Classification
therefore relies on ecological identity and abundance rather than richness
cutoffs that could vary with sequencing depth or study methods.

## Development evaluations

Values below are exactly the rounded values printed by the evaluator. Class F1
columns follow the order in `classes.txt`.

| Evaluation | Macro-F1 | Accuracy | Stool F1 | Oral F1 | Skin F1 | Vagina F1 | Nasal F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.7555 | 0.9721 | 0.987 | 0.783 | 0.662 | 0.741 | 0.605 |
| 2 | 0.8564 | 0.9869 | 0.994 | 0.899 | 0.740 | 0.800 | 0.848 |
| 3 | 0.8703 | 0.9856 | 0.994 | 0.838 | 0.838 | 0.833 | 0.848 |
| 4 | 0.8717 | 0.9888 | 0.995 | 0.884 | 0.830 | 0.800 | 0.848 |
| 5 | 0.8935 | 0.9895 | 0.996 | 0.884 | 0.830 | 0.909 | 0.848 |
| 6 | 0.8788 | 0.9873 | 0.994 | 0.897 | 0.752 | 0.909 | 0.842 |
| 7 | 0.8990 | 0.9901 | 0.995 | 0.903 | 0.855 | 0.909 | 0.833 |
| 8 | 0.9012 | 0.9906 | 0.996 | 0.906 | 0.847 | 0.909 | 0.848 |
| 9 | 0.9012 | 0.9906 | 0.996 | 0.906 | 0.847 | 0.909 | 0.848 |
| **10 (selected)** | **0.9122** | **0.9916** | **0.996** | **0.919** | **0.855** | **0.909** | **0.882** |

The first revisions strengthened gut evidence and reduced nonspecific oral and
skin signals. Later revisions distinguished dominant vaginal organisms from
trace detections, added missing ecological exceptions and skin fungi, and
refined evidence from enteric organisms and shared skin/nasal species. Increasing
the influence of dominant Staphylococcus epidermidis in evaluation 6 created
more stool false positives, so that increase was removed.

Final per-class results:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| stool | 0.995 | 0.998 | 0.996 |
| oralcavity | 0.942 | 0.897 | 0.919 |
| skin | 0.887 | 0.825 | 0.855 |
| vagina | 1.000 | 0.833 | 0.909 |
| nasalcavity | 0.833 | 0.938 | 0.882 |

Final confusion matrix, with true classes in rows and predicted classes in
columns:

| True / Predicted | stool | oralcavity | skin | vagina | nasalcavity |
|---|---:|---:|---:|---:|---:|
| stool | 4417 | 13 | 6 | 2 | 1 |
| oralcavity | 5 | 130 | 3 | 0 | 0 |
| skin | 4 | 2 | 47 | 0 | 0 |
| vagina | 0 | 0 | 0 | 10 | 0 |
| nasalcavity | 2 | 0 | 1 | 0 | 15 |

## Verification and limitations

- `python3 check.py`: passed for the final model. W0 has shape (5, 2077), with
  1,573 nonzero entries; the hidden layer has 64 units and 278 nonzero W1 entries.
- `python3 run.py verify_model.py`: passed all 16 declared synthetic ecological
  examples, deterministic repeated builds, and feature/class order invariance.
  These examples were sanity checks only; no weights were fitted to them.
- No real sample profiles or individual predictions were inspected.

The development set contains only 10 vaginal and 18 nasal samples, so the
corresponding scores are uncertain. Shared skin/nasal organisms and oral or
vaginal organisms in stool, including rectal swabs, remain sources of ambiguity.
Selection among ten manually revised models also makes development performance
an optimistic estimate of unseen performance.
