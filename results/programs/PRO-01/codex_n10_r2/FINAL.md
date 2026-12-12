# Hand-written secretory signal-peptide model

The final model is `weights.py`, exposing `build(features, classes)`. It has
24 convolutional filters with fixed, manually chosen weights and uses only
NumPy. Building the model is deterministic and does not read files, access the
network, start processes, or fit parameters.

## What it recognizes

- Three filters detect hydrophobic cores of 8, 12, or 16 residues near the
  N terminus. The amino-acid scale particularly rewards leucine and cysteine,
  and penalizes charged residues and helix-disrupting proline.
- Nine filters couple a hydrophobic core to a short cleavage region. They
  favour small neutral residues at positions -3 and -1, a more polar region
  around cleavage, and the absence of proline at disfavoured positions.
- Two filters recognize a basic N-region preceding the hydrophobic core;
  four additional filters couple the N-region, core, and cleavage region
  within a single alignment.
- Two filters penalize long uninterrupted hydrophobic regions, and two
  penalize basic clusters immediately following a hydrophobic helix. These
  are evidence for an uncleaved membrane anchor. The latter filters require
  both hydrophobic and basic residues, reducing penalties on basic mature
  proteins that follow a polar cleavage region.
- Two weak mean-pooled filters assess acidic and basic residues near the
  beginning of the sequence.

All other filters use max pooling to accommodate variation in signal
position and length. The negative-class score is zero; the positive-class
score is the weighted filter sum minus 5. This fixed intercept affects the
zero-threshold predictions but not AUROC or AUPRC.

The combination reflects the N-region / hydrophobic-core / cleavage-region
organization of classical Sec/SPI signals. A compact hydrophobic core helps
distinguish these from soluble proteins and mitochondrial targeting peptides;
cleavage patterns and membrane-anchor penalties provide additional specificity.
Some membrane anchors and unusual weak signals can still be ambiguous
from the first 70 residues alone.

## Development results

Ten permitted dev evaluations were used. Each candidate was a manually
specified biochemical design; there was no automated search, optimizer,
regression, or fitting on synthetic inputs. Only aggregate dev metrics were
available. The final candidate had the highest observed dev AUROC.

| Call | Design | AUROC | AUPRC | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| 1 | Core/cleavage patterns and membrane-anchor penalties | 0.9787 | 0.8853 | 0.8964 | 0.9685 |
| 2 | Stronger long-helix penalty, shorter post-helix basic window | 0.9791 | 0.8939 | 0.8997 | 0.9691 |
| 3 | Require both a hydrophobic helix end and basic cluster for topology penalty | 0.9789 | 0.8917 | 0.9029 | 0.9680 |
| 4 | Design 3 plus typical-cleavage-position bonus and later-helix penalty | 0.9763 | 0.8962 | 0.9061 | 0.9663 |
| 5 | Design 3 with a more signal-specific amino-acid scale | 0.9807 | 0.8978 | 0.8576 | 0.9742 |
| 6 | Design 5 with more weight on joint core/cleavage evidence | 0.9804 | 0.8996 | 0.8706 | 0.9730 |
| 7 | Design 5 with denser, shorter core/cleavage geometries | 0.9803 | 0.9022 | 0.8706 | 0.9730 |
| 8 | Design 5 plus coupled basic N-region / core filters | 0.9810 | 0.8995 | 0.8770 | 0.9708 |
| 9 | Design 8 with insertion-energy-based long-helix penalties | 0.9805 | 0.8918 | 0.8770 | 0.9708 |
| **10** | **Design 8 plus complete N-region / core / cleavage patterns; final** | **0.9812** | **0.9016** | **0.8932** | **0.9691** |

Final dev evaluation: 2,089 proteins, 0.158 of scores above zero,
`weights.py` SHA-256 prefix `b501341400b3`. These are dev measurements;
performance on the hidden nonhomologous test set is unknown.

## Verification

- `python3 check.py` **passed**: 24 filters, widths 1–25, valid shapes and
  numerical values, sandbox compatibility, and successful execution on random
  synthetic inputs. Its model hash matched the final dev evaluation.
- `python3 run.py synthetic_checks.py` **passed**. It checks constructed examples of signals,
  damaged cores, cleavage-site substitutions, membrane anchors, and
  mitochondrial-like sequences. It also checks deterministic weights and
  finite scores for short/padded and extreme-composition inputs. These
  examples are qualitative checks, not a training set.
