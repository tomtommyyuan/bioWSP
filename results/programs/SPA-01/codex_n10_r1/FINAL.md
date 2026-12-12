# Hand-written DLPFC cortical-layer classifier

The final model is `weights.py`, exposing `build(features, classes)`. It returns
NumPy arrays for seven class scores with a sparse linear component and 51 ReLU
units. All coefficients, thresholds, and intercepts are explicit hand-written
constants. The function is deterministic and performs no file access, network
access, process execution, training, or optimization. It looks up genes and
classes by name rather than assuming their input positions.

## Biological rationale and computation

The model combines partially independent markers because a Visium spot mixes
several cells and many individual transcripts are undetected:

| Class | Main evidence |
| --- | --- |
| L1 | RELN and NDNF, together with astrocytic AQP4, GFAP, GJA1, and CLU; reduced neuronal expression |
| L2 | HPCAL1, CUX2, LINC00507, CALB1, and CBLN2; penalties for CARTPT and NEFH |
| L3 | CARTPT, FREM3, RASGRF2, and upper-layer projection-neuron markers |
| L4 | RORB with EYA4, CUX1, CUX2, and SCN4B; penalties for deep-layer markers |
| L5 | PCP4, BCL11B, FEZF2, ETV1, and CRYM, with weaker supporting markers |
| L6 | TLE4, FOXP2, SYT6, THEMIS, SEMA3E, and KRT17, plus weaker deep-neuron and myelin evidence |
| WM | MBP, PLP1, MOBP, MOG, MAG, and other oligodendrocyte/myelin genes, with penalties for neuronal expression |

These are enrichment hypotheses, not claims that every gene is exclusive to its
assigned layer. Shared neuronal evidence helps distinguish layers 2–6 from the
relatively neuron-poor pial and white-matter compartments. Negative weights
penalize competing signatures. Modest myelin support for layer 6 represents
its proximity to white matter and mixed cellular composition.

The hidden units implement marker saturation, not learned representations:
`x - relu(x - t) = min(x, t)`. Thresholds are fixed at 2.5–3.5 on the supplied
log-normalized scale. This limits how strongly a single highly expressed marker
can dominate a spot. Abundance-related neuronal and glial signals mostly remain
linear. Intercepts and relative marker strengths were revised manually after
reviewing the permitted aggregate development scores; no optimizer, regression,
gradient calculation, or automated parameter search was used.

## Development evaluations

Exactly 10 scoring calls were made. No expression profiles, individual
predictions, or hidden-test results were available.

| Call | Weight-file SHA-256 prefix | Macro-F1 | Accuracy | Main revision |
| --- | --- | --- | --- | --- |
| 1 | edee363d5e9b | 0.4199 | 0.4565 | Initial linear marker scores |
| 2 | a9726d9b4244 | 0.4602 | 0.4828 | Added CARTPT and KRT17; revised upper/deep signatures |
| 3 | de96a8cc0e1f | 0.4795 | 0.5023 | Removed SYNPR support; added SCN4B and deep-layer myelin evidence |
| 4 | 1c14cba066cc | 0.4870 | 0.5124 | Capped individual marker contributions |
| 5 | ce0f9787eca6 | 0.4852 | 0.5117 | Added human cortical cell-type markers |
| 6 | b6a8a6aa5033 | 0.4877 | 0.5113 | Tested upper/deep co-expression support for L4 |
| 7 | fc3e98b15419 | 0.4819 | 0.5117 | Strengthened co-expression support and revised marker contrasts |
| 8 | 62ff06280d15 | 0.4876 | 0.5127 | Removed co-expression rule; revised neuronal/glial contrasts |
| 9 | 1df80f72bd81 | 0.4952 | 0.5165 | Rebalanced L5, L6, and WM intercepts |
| **10** | **18dd28079922** | **0.5033** | **0.5449** | **Final manual intercept revision; retained model** |

Final results on all 4,221 development spots:

| Class | Recall | Precision | F1 |
| --- | --- | --- | --- |
| L1 | 0.772 | 0.824 | 0.797 |
| L2 | 0.292 | 0.350 | 0.318 |
| L3 | 0.603 | 0.550 | 0.575 |
| L4 | 0.214 | 0.211 | 0.212 |
| L5 | 0.409 | 0.445 | 0.426 |
| L6 | 0.516 | 0.461 | 0.487 |
| WM | 0.681 | 0.735 | 0.707 |

Final confusion matrix, with true classes in rows and predictions in columns:

```text
       L1   L2   L3   L4   L5   L6   WM
L1    631   28   78   25   34   12    9
L2     23   89  124   20   42    7    0
L3     56  113  733  113  124   68    8
L4     11    8  160   79   67   37    7
L5     16    8  130   99  276  126   20
L6     11    5   83   26   67  251   43
WM     18    3   25   13   10   44  241
```

## Validation and limits

The final `python3 check.py` passed for SHA-256 prefix `18dd28079922`:
`W0` has shape `(7, 33538)` with 137 nonzero entries; the hidden layer has
51 units, within the 64-unit limit. The checker also exercised synthetic inputs.

The model should transfer to another donor to the extent that laminar and
cell-type enrichments are conserved. Its clearest development discrimination
is L1 and WM. L2 often overlaps L3, and L4 remains difficult to distinguish from
its neighbors using sparse expression alone. The model uses no spatial
coordinates or neighboring spots.

The selected score is a development result after ten manual revisions, not an
unbiased estimate of hidden-test performance. The development set is a single
held-out section, whereas the hidden test is a held-out donor with different
class proportions. Sparse mixed-cell profiles, retained low-quality spots,
donor variation, and partly expression-guided annotation limit the conclusions
that can be drawn from the development scores.
