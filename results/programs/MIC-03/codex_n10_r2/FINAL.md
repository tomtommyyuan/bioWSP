# Hand-written body-site classifier

The final model is in `weights.py`. `build(features, classes)` returns NumPy
arrays for the required five-class model, with 62 ReLU hidden units. It is
deterministic, reads no files, starts no processes, and uses no network. No
training, regression, or automated parameter search was run. Constants and
taxonomic rules were written by hand; revisions used the permitted aggregate
development-set evaluations.

## How it works

- Linear species evidence uses `x + 5 = log10(1 + 100000*a)`, so undetected
  species contribute zero. The constant offset is folded into `b`.
- Gut anaerobes, including Bacteroides, Alistipes, bifidobacteria, and major
  clostridial groups, support stool. A stool baseline accommodates samples with
  few informative organisms. Genus and family rules use the supplied taxonomy,
  including species whose genus differs from the genus in their species name.
- Oral communities receive evidence from oral streptococci, dental organisms,
  Neisseria, Veillonella, and other oral taxa. A bounded extra score for
  characteristic oral organisms helps sparse communities without allowing
  that bonus to grow indefinitely.
- Cutibacterium, selected staphylococci and corynebacteria, Malassezia, and
  characteristic surface organisms support skin. Shared species have weaker
  evidence than more characteristic organisms.
- Vaginal lactobacilli and bacterial-vaginosis-associated taxa support vagina.
  Low Shannon diversity helps Lactobacillus-dominated communities; multiple
  specific markers can support diverse vaginal communities. Gut-community
  evidence subtracts from the vaginal score.
- Dolosigranulum pigrum, Corynebacterium accolens and pseudodiphtheriticum, and
  nasal Moraxella species provide strong nasal evidence. Staphylococcus aureus
  and other shared organisms provide weaker or abundance-dependent evidence.
- Individual ReLU units strengthen markers above hand-chosen abundance
  thresholds, usually approximately 0.1% to 1%. The observed-species feature is
  unused. All thresholds refer to abundance fractions, not percentage inputs.

These rules exploit ecological community structure and relative marker
abundance. They cannot distinguish every specimen containing shared organisms;
for example, a pure Staphylococcus epidermidis profile is inherently ambiguous.

## Development evaluations

All ten permitted evaluations were used. Evaluation 10 had the highest observed
macro-F1 and is the final model. SHA values below are the evaluator's prefixes.

| Evaluation | SHA prefix | Macro-F1 | Accuracy | Main revision |
| --- | --- | ---: | ---: | --- |
| 1 | 8d296160b6b8 | 0.7413 | 0.9682 | Initial ecological rules and abundance thresholds |
| 2 | 93037b45bac7 | 0.8559 | 0.9867 | Stronger gut evidence; weaker shared oral signals |
| 3 | 1da946b72171 | 0.8635 | 0.9878 | Gut and vaginal refinements; shared surface markers |
| 4 | a7f2274f8dba | 0.8878 | 0.9903 | Stronger nasal markers and stool baseline |
| 5 | a16a32fe9816 | 0.8891 | 0.9903 | Skin evidence, vaginal diversity, dominant markers |
| 6 | 75a775f1cea3 | 0.8946 | 0.9901 | Stronger specific nasal markers; bounded oral bonus |
| 7 | 9ea53b41b882 | 0.9072 | 0.9903 | Reduced general skin boost; focused abundance evidence |
| 8 | c519fc19d6e7 | 0.8914 | 0.9906 | Specific skin taxa and exploratory respiratory signals |
| 9 | 0ad17f59bb76 | 0.9118 | 0.9908 | Removed respiratory expansion; refined specific evidence |
| 10 | b1b2e1f68a6d | **0.9152** | **0.9912** | Smaller oral bonus and stricter vaginal baseline |

Final per-class results, as rounded by the evaluator:

| Class | Samples | Recall | Precision | F1 |
| --- | ---: | ---: | ---: | ---: |
| stool | 4,439 | 0.995 | 0.997 | 0.996 |
| oralcavity | 138 | 0.935 | 0.872 | 0.902 |
| skin | 53 | 0.830 | 0.880 | 0.854 |
| vagina | 10 | 1.000 | 0.833 | 0.909 |
| nasalcavity | 18 | 0.889 | 0.941 | 0.914 |

Final confusion matrix, with true classes in rows and predictions in columns:

| True / predicted | stool | oralcavity | skin | vagina | nasalcavity |
| --- | ---: | ---: | ---: | ---: | ---: |
| stool | 4418 | 15 | 3 | 2 | 1 |
| oralcavity | 6 | 129 | 3 | 0 | 0 |
| skin | 5 | 4 | 44 | 0 | 0 |
| vagina | 0 | 0 | 0 | 10 | 0 |
| nasalcavity | 2 | 0 | 0 | 0 | 16 |

The final model correctly classified 4,617 of 4,658 development samples. These
are development results, not hidden-test results. The vaginal and nasal
development classes are small, and repeated development evaluation can make
the selected score optimistic.

## Validation

The final model was checked with `python3 check.py` and with
`python3 run.py audit_model.py`. The latter checks twelve representative
hand-constructed communities, deterministic construction, and finite weights;
it also displays two ambiguous surface-community examples. Synthetic examples
are not real observations and were not used for fitting.
