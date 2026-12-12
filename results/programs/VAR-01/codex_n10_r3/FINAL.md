# Final model

`weights.py` implements `build(features, classes)` using deterministic NumPy
operations and hand-written constants. It returns 58 convolutional filters,
`V` with shape `(1, 58)`, and a zero bias with shape `(1,)`. The function does
not read files, access the network, launch processes, or fit parameters.

Higher output means stronger exon inclusion. The supplied evaluation therefore
uses `f(natural) - f(variant)` as the strong-loss score.

## Recognition rules

- **Donor:** a nine-position matrix approximates human `MAG|GTRAGT` recognition.
  Its values are log2 odds derived from explicitly listed, approximate base
  preferences, not frequencies estimated from this task's data. Max pooling
  searches the possible donor region. Three copies with different biases give
  diminishing returns: for the best raw donor score `s`, the contribution is
  `2*relu(s) - relu(s-6) - relu(s-10)`. This reduces penalties for changes that
  leave an already strong donor well supported. GC donors receive weaker,
  nonzero support through the donor matrix.
- **Acceptor:** a 27-position matrix combines the terminal AG, the preferred
  preceding pyrimidine, an upstream polypyrimidine tract, and the first exonic
  base. Max pooling searches the possible acceptor region.
- **Exon regulation:** twelve enhancer patterns represent purine-rich and
  SR-protein recognition; six silencer patterns represent hnRNP-associated
  recognition. Exact IUPAC motif matches pass a ReLU threshold. Mean pooling
  multiplied by the number of candidate positions counts their occurrences.
  Each motif has three nested positional bands: the central sequence receives
  full weight, while uncertain exon shoulders receive less. Enhancer counts
  contribute positively and silencer counts negatively.

These mechanisms cover loss of splice-site recognition, loss of enhancer
motifs, and gain of silencer motifs. Relative weights and thresholds are
biological heuristics. There was no optimization, regression, gradient-based
training, or fitting on synthetic sequences. Aggregate dev evaluations were
used to compare manually specified model designs.

## Dev results

All 10 permitted evaluations were used. Each evaluated 4,005 variants.

| Call | Design | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Donor and acceptor only | 0.2658 | 0.6996 | 0.4586 | 0.9470 |
| 2 | Core sites plus local boundary pools | 0.2644 | 0.7022 | 0.4841 | 0.9236 |
| 3 | Core sites plus enhancer/silencer counts | 0.2939 | 0.7761 | 0.6815 | 0.7903 |
| **4** | **Call 3 plus donor diminishing returns; final model** | **0.3315** | **0.7764** | **0.6815** | **0.7887** |
| 5 | Call 4 plus acceptor diminishing returns | 0.3196 | 0.7751 | 0.6752 | 0.7926 |
| 6 | Call 4 plus GGGT and TGTGT silencers | 0.3315 | 0.7722 | 0.6815 | 0.7869 |
| 7 | Call 4 with enhancer presence instead of counts | 0.3193 | 0.7338 | 0.5414 | 0.8963 |
| 8 | Call 4 plus internal competing splice-site penalties | 0.3287 | 0.7756 | 0.6879 | 0.7856 |
| 9 | Call 4 plus acceptor-linked branch-point motifs | 0.3314 | 0.7832 | 0.7006 | 0.7781 |
| 10 | Call 9 plus downstream intronic G runs | 0.3282 | 0.7824 | 0.7070 | 0.7664 |

The final weights restore call 4's model. It had the highest reported AUPRC,
tied to four decimal places with call 6, and the better AUROC of those two.
Call 4's reported source hash prefix was `56973e340522`.

## Checks and limits

`python3 check.py` passed for the final model: 58 filters, widths 4–27, and
source hash prefix `56973e340522`, identical to the selected dev evaluation.
`python3 run.py synthetic_checks.py` also passed. It checks loss-score direction after canonical
splice-site substitutions at several exon positions, enhancer/silencer effects,
and deterministic construction, using invented sequences only.

Boundary selection and exon membership remain approximate. The shallow model
cannot fully represent cooperation between distant sites, RNA structure,
cell-specific protein expression, or alternative isoforms. The reported dev
scores were used for model selection and are not an independent test estimate.
