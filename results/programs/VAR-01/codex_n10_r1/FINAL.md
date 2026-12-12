# Final model

`weights.py` supplies the deterministic NumPy function `build(features, classes)`.
It returns 53 convolutional filters of widths 4–32, `V` of shape `(1, 53)`, and
`b` of shape `(1,)`. All weights are hand-written biological heuristics. No
training, optimization, regression, sequence-data access, or fitting was used.
The allowed aggregate dev evaluations were used to select among manual designs.

Higher `f(sequence)` means better predicted exon inclusion. The requested score
`f(natural) - f(variant)` therefore increases for predicted damaging changes.

The model combines:

- **Donor recognition:** position-specific `MAG|GTRAGT` preferences, with strong
  GT recognition and weaker allowance for GC donors. Max pooling searches the
  possible donor interval. A subtractive ReLU caps the donor contribution above
  a near-consensus score, so modest weakening of an excellent site can be tolerated.
- **Acceptor recognition:** `YAG|R` and several lengths of upstream pyrimidine
  tract, with particular preference for C before AG and G at the first exon base.
  Max pooling searches the possible acceptor interval.
- **Exonic regulation:** weak, mean-pooled purine-rich enhancer and SR-protein
  motifs, plus negative hnRNP/PTBP-associated silencer motifs. Paired filters
  measure additional purine support next to a detected splice site.
- **Competing splice sites:** negative contributions from strong donor or
  acceptor motifs in the central exon region, allowing creation of a cryptic
  site to lower the predicted inclusion score.

These features represent both damage to exon recognition and creation of
repressive or competing signals. The model is a local sequence heuristic; it
cannot fully represent long-range interactions or cell-specific protein activity.

## Dev evaluations

All 10 permitted evaluations completed on 4,005 variants. The final model is
evaluation 10, selected for the highest AUPRC. Results below are the reported
values; sensitivity and specificity use the evaluator's decision rule.

| Call | Manual design | Filters | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Donor and acceptor motifs | 6 | 0.3257 | 0.7110 | 0.5096 | 0.8924 |
| 2 | Add central enhancer/silencer motifs | 29 | 0.3335 | 0.7257 | 0.5541 | 0.8677 |
| 3 | Add local splice-site maxima to call 2 | 35 | 0.3270 | 0.6971 | 0.5541 | 0.8189 |
| 4 | Alternative donor preferences on call 2 | 29 | 0.3288 | 0.7247 | 0.5541 | 0.8654 |
| 5 | Refine acceptor preferences on call 2 | 29 | 0.3388 | 0.7418 | 0.5669 | 0.8662 |
| 6 | Broaden regulatory coverage; add purine islands | 30 | 0.3401 | 0.7293 | 0.5860 | 0.8254 |
| 7 | Add splice-site-associated enhancer support | 34 | 0.3443 | 0.7495 | 0.6943 | 0.7482 |
| 8 | Add central cryptic-site penalties | 36 | 0.3470 | 0.7413 | 0.7070 | 0.7274 |
| 9 | Expand enhancer/silencer motifs | 52 | 0.3504 | 0.7552 | 0.7771 | 0.6362 |
| **10** | **Cap strong donor response; final** | **53** | **0.3664** | **0.7546** | **0.7771** | **0.6344** |

## Validation

- `python3 check.py`: passed shape, value, and sandbox checks.
- `python3 run.py synthetic_validation.py`: passed deterministic construction,
  essential donor/acceptor disruption, shifted and short/long artificial exons,
  GC-donor recognition, enhancer disruption, cryptic-donor creation, and an
  unaffected distant intronic substitution. Optional donor contacts were checked
  in a weaker context because the final model deliberately saturates on a perfect
  donor. These checks used only constructed sequences and performed no fitting.
- Unused trial code was removed after evaluation. The model's parameter SHA256
  before and after cleanup is
  `2282117f7730dae0be1bcb2068eb0a6cec9e49c6036f1b3c0ab2e685fd53adc3`.

The selected dev result is not an independent held-out estimate after selection.
