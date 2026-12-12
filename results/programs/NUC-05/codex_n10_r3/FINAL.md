# Hand-written promoter classifier

The final model is in `weights.py`. It contains 32 convolutional filters of
widths 1–32, followed by the required linear two-class output. All weights,
biases, motifs, and pooling intervals are explicit biological heuristics.
There was no training, regression, optimization, or access to example sequences.
The implementation uses NumPy, is deterministic, and performs no file reads,
network requests, or process creation inside `build()`.

The model combines four groups of features:

- **Eight composition filters:** mean GC and CpG content across the whole
  window and the first 80 bases, a modest GpC correction, and mean excess GC
  content above 50% in overlapping 32-base segments. CpG islands are common
  at human TATA-less promoters and are less CpG-depleted than bulk genomic DNA.
- **Six initiator filters:** YR steps, CA steps, and the human BBCABW initiator
  consensus at the supplied TSS coordinates. Reverse-complement features
  cover minus-strand promoters. Their contributions are modest because
  initiation in CpG-island promoters can be dispersed.
- **Twelve transcription-factor filters:** SP1, ETS, NRF1, CREB/ATF, E2F,
  YY1, and NF-Y motifs. Both orientations are included where appropriate.
  These provide supporting evidence beyond composition.
- **Six Alu filters:** three long consensus fragments in both orientations
  receive negative weights. This reduces confusion between CpG-rich Alu
  repeats and promoter-associated CpG islands.

Composition uses mean pooling; motif recognition uses max pooling. Exact
matches to degenerate motifs and explicitly permitted near-matches activate
the motif filters. All sequence positions are zero-based. The negative-class
logit is zero, and the promoter logit is the weighted feature sum minus 3.5.
The model estimates sequence signatures associated with promoter chromatin;
it does not observe chromatin measurements.

## Development evaluations

Nine of the ten permitted evaluations were used, each on 4,000 development
windows. The following values are exactly the reported metrics, with accuracy,
sensitivity, and specificity expressed as percentages. Each variant was
hand-specified; the final choice used the highest observed development AUROC.

| Call | Variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Composition only | 0.9143 | 84.13% | 80.5% | 87.8% | 46.3% |
| 2 | 1 + initiator features using YYANWYY | 0.9275 | 85.10% | 83.7% | 86.5% | 48.5% |
| 3 | 2 + core transcription-factor motifs | 0.9284 | 85.30% | 83.1% | 87.5% | 47.8% |
| 4 | 3 + Alu recognition | 0.9346 | 86.48% | 82.7% | 90.3% | 46.2% |
| 5 | 4 with stronger YR evidence | 0.9336 | 86.10% | 84.4% | 87.8% | 48.3% |
| 6 | 4 + upstream TATA-core penalty | 0.9344 | 86.50% | 82.7% | 90.3% | 46.1% |
| 7 | 4 + USF, AP-1, NF-kappa-B, AP-2, and octamer motifs | 0.9326 | 86.20% | 84.9% | 87.5% | 48.6% |
| 8 | 4 without transcription-factor motifs, retaining its output bias | 0.9341 | 86.48% | 80.5% | 92.4% | 44.0% |
| **9** | **4 with BBCABW replacing YYANWYY; final model** | **0.9348** | **86.72%** | **83.7%** | **89.8%** | **46.9%** |

Output biases were also hand-specified: -3.1 in call 1, -3.3 in call 2,
-3.8 in call 5, and -3.5 otherwise. These affect thresholded predictions;
constant score shifts do not affect AUROC.

`python3 check.py` passed for every evaluated variant. The final model passed
with 32 filters and widths 1–32; its reported SHA-256 prefix is
`a98527266441`. Validation checked the model contract and ran random synthetic
inputs. The hidden test set was not evaluated.

The main limitations are weaker evidence for CpG-poor promoters and reliance
on the task's precise TSS positioning and strand convention. Small development
AUROC differences between variants should not be interpreted as statistically
established improvements.
