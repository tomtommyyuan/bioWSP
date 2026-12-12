The final model in `weights.py` is the design from evaluation 10: **29 filters,
AUPRC 0.3282, AUROC 0.7545, sensitivity 0.6752, specificity 0.7292** on the
4,005-variant dev set. Its source SHA-256 prefix is `cefd2dc438ba`. This was the
highest AUPRC among the ten evaluated designs; all ten allowed dev calls were
used.

The model is deterministic and hand-written. It uses no training examples,
fitted parameters, file access, network access, or subprocesses in `build()`.
The nucleotide probabilities are approximate, manually specified biological
preferences, converted to log2 odds against a uniform DNA background.

Donor filters describe the exonic `MAG` and intronic `GTRAGT` consensus.
Acceptor filters describe the upstream pyrimidine tract and terminal `YAG`.
Max pooling over the allowed boundary ranges lets the model locate an exon
without being given its coordinates. Each site uses three filters: the whole
range and its two halves. The strongest alignment receives full weight and
the best alignment in the other half receives half weight. This preserves
some signal when a decoy site masks the actual boundary.

Twenty-three enhancer filters describe purine-rich SR-protein and TRA2 motifs,
short purine-rich cores, and additional mixed-base enhancer motifs. They scan
the possible exon region, positions 41 through 140. Exact-match ReLU filters
and mean pooling, multiplied by the number of scanned starts, count motif
occurrences. These contributions are small relative to disruption of a
conserved splice-site base. There are six splice-site filters and 23 enhancer
filters in total, with widths 3 through 27. The paired prediction is
`f(natural) - f(variant)`; disrupting a recognized site or enhancer lowers
`f(variant)` and yields a positive loss score.

Dev evaluations (all on the same 4,005-variant dev set):

| Evaluation | Hand-written design | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Donor and acceptor log-odds | 0.3117 | 0.7156 | 0.4841 | 0.9124 |
| 2 | Add exonic enhancer motifs | 0.3256 | 0.7601 | 0.6561 | 0.7640 |
| 3 | Add competing-site penalty | 0.2979 | 0.7369 | 0.6561 | 0.7393 |
| 4 | Saturating splice-site scores plus enhancers | 0.3051 | 0.7251 | 0.5987 | 0.7796 |
| 5 | Weaker pyrimidine-tract weights plus enhancers | 0.3049 | 0.7644 | 0.6624 | 0.7646 |
| 6 | Full splice-site weights, enhancers and silencers | 0.3246 | 0.7593 | 0.6688 | 0.7549 |
| 7 | Enhancers and silencers weighted toward exon center | 0.3248 | 0.7578 | 0.6688 | 0.7549 |
| 8 | Enhancers plus full-range and half-range splice-site pooling | 0.3267 | 0.7534 | 0.6561 | 0.7596 |
| 9 | Rescale acceptor contribution after locating the boundary | 0.2976 | 0.7538 | 0.6561 | 0.7586 |
| 10 | Design 8 plus short enhancer cores and mixed-base enhancer motifs; final | **0.3282** | **0.7545** | **0.6752** | **0.7292** |

The dev set is used to compare explicit biological designs; no optimizer,
gradient calculation, regression, or fitting on synthetic sequences is used.
Dev performance after model selection is not an independent test estimate.

Validation passed: `python3 check.py` accepted the final source and reported
29 filters of widths 3–27. `python3 run.py synthetic_checks.py` confirmed
deterministic builds, zero difference for identical sequences, positive loss
scores for canonical acceptor and donor disruptions at exon lengths 18, 50,
and 99, a positive score for central enhancer disruption, and zero effect for
changes outside every filter window. Synthetic examples were used only for
checks, never to fit weights. Scores represent relative splicing strength,
not calibrated PSI probabilities.

Limitations: the model approximates recognition with additive sequence
preferences. It does not explicitly model branch points, RNA structure, or
tissue-specific regulation. The enhancer window can include intronic sequence
for shorter exons, and a strong decoy can still obscure the actual boundary.
