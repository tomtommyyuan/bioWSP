# Final model

`weights.py` implements a deterministic, hand-written model with **8 filters**,
widths **1–21**, and no training, file access, network access, or subprocesses.
The final evaluated weights file has SHA-256 prefix `dac77afa3c2e`.

Final dev results on 1,000 windows:

- **AUROC: 0.9689**
- **Accuracy: 91.2%**
- **Sensitivity: 91.2%**
- **Specificity: 91.2%**
- **Predicted positive: 50.0%**

## What the model does

Four filters score a manually specified TATAWAWR-like motif, with stronger
preferences at conserved positions and weaker GC-rich flanking preferences.
The full filter has four upstream flanking bases, eight core bases, and nine
downstream flanking bases. Its weights are natural-log odds against a uniform
base background. Each convolution is shifted by -2 before ReLU and max pooling.

Both transcriptional orientations are represented. For each, a central pool
covers core starts from -32 through -24 relative to the TSS and receives weight
0.75; a broader pool covers -35 through -20 and receives weight 0.25. Coordinates
use TSS 49 on the plus strand and TSS 10 on the minus strand, including the
reverse-complement filter's flanking offsets.

Two mean-pooled filters measure GC fraction and CpG frequency across the full
window, with coefficients 4 and 12. The CpG filter produces exactly one for a
matching dinucleotide and zero otherwise. These features provide modest support
for the GC and CpG enrichment often found around human promoters.

Two additional filters score an optional YYANWYY initiator near either candidate
TSS, allowing a one-base shift. Each has activation bias -1 and output weight
0.25. The weak contribution reflects that an initiator is not required for a
TATA-containing promoter.

The `no_promoter` logit is zero. The `promoter` logit is the weighted feature sum
with intercept

```
2 - log(32) - 4 * 0.42 - 12 * 0.012 = -3.2897359028
```

Here 32 counts the two strands' sixteen broad-pool candidate starts, +2 accounts
for the TATA activation offset, and 0.42/0.012 are rough human-background GC/CpG
priors. This is a heuristic decision threshold, not a calibrated probability.
Changing this intercept leaves AUROC unchanged.

## Why it should work

The strongest evidence is a recognizable TBP-binding motif at the expected
distance from the transcription start site. Strand-aware pooling exploits the
window construction specified in the task. Flanking sequence, composition, and
initiator signals help distinguish promoter-associated sites from incidental
TATA-like matches. All motif probabilities and coefficients are explicit
biological heuristics, not parameters estimated from sequences.

## All dev evaluations

Each row describes the change from the preceding model unless stated otherwise.
Accuracy, sensitivity, specificity, and positive share use score > 0.

| Call | Model/change | AUROC | Accuracy | Sensitivity | Specificity | Positive share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Eight-base TATA core, central and broad pools on both strands | 0.8238 | 68.8% | 46.2% | 91.4% | 27.4% |
| 2 | Add whole-window GC and CpG support | 0.9185 | 78.3% | 62.6% | 94.0% | 34.3% |
| 3 | Add one left and two right flanking bases; width 11 | 0.9373 | 79.5% | 63.4% | 95.6% | 33.9% |
| 4 | Add optional initiator filters | 0.9378 | 80.4% | 65.8% | 95.0% | 35.4% |
| 5 | Extend right flank to four bases; width 13 | 0.9493 | 82.3% | 68.4% | 96.2% | 36.1% |
| 6 | Revise core priors to emphasize conserved TATA positions and A preferences | 0.9622 | 83.9% | 71.2% | 96.6% | 37.3% |
| 7 | Extend right flank to six bases; width 15 | 0.9687 | 84.8% | 72.4% | 97.2% | 37.6% |
| 8 | Double GC/CpG coefficients to 8/24, with matching background centering | 0.9671 | 88.5% | 80.6% | 96.4% | 42.1% |
| 9 | Restore coefficients 4/12; add three weak flank positions on each side; width 21 | 0.9689 | 85.1% | 71.8% | 98.4% | 36.7% |
| 10 | Final model: replace the initial decision offset with the search correction above | **0.9689** | **91.2%** | **91.2%** | **91.2%** | **50.0%** |

All 10 permitted dev evaluations were used. Variants were compared using only
the reported aggregate metrics; no benchmark sequences were inspected. No
optimizer, gradient update, regression, or fitting on synthetic inputs was used.
These are dev-set selection results; hidden-test performance was not measured.
The 0.0002 AUROC difference between calls 7 and 9 is too small to establish a
reliable generalization advantage.

## Verification

- `python3 check.py` passed for the final model: 8 filters, widths 1–21.
- `python3 run.py synthetic_checks.py` passed. Constructed examples verify
  motif recognition in both strand-specific positions, reduced response to an
  off-position motif and a core substitution, finite scores for unknown bases,
  deterministic construction, and correct handling of reversed class order.
- `python3 eval_dev.py` call 10 evaluated the final, unchanged `weights.py`.
