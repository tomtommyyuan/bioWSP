# Final cortical-layer classifier

The final model is `weights.py`, selected from development evaluation **9 of 10**. Its development **macro-F1 is 0.5033** and **accuracy is 0.5285** on 4,221 spots. The tenth model scored lower and was discarded; the selected source was restored and checked.

## Model and biological rationale

`build(features, classes)` returns deterministic NumPy arrays for the specified model: `W0`, `b`, `W1`, `b1`, and `W2`. It uses **82 genes**, **198 nonzero direct weights**, and **64 hidden units**. All coefficients, thresholds, and offsets are manually specified constants. The function performs no file access, network access, process execution, training, or parameter fitting. Development reports informed manual revisions and the final selection; individual development samples were never available.

The class scores combine several types of evidence:

- **L1:** RELN/NDNF and superficial astroglial markers, including GFAP, AQP4, and SLC1A3, together with negative evidence from excitatory neuronal somata and myelin.
- **L2:** HPCAL1, CUX2, LINC00507, CBLN2, CALB1, LAMP5, and supporting superficial neuron subtype markers.
- **L3:** FREM3, CARTPT, RASGRF2, upper-layer markers, and neurofilaments associated with larger pyramidal neurons.
- **L4:** RORB-centered middle-layer evidence, with supporting markers and a modest contribution from the PVALB/SYT2/KCNC1 fast-spiking interneuron program.
- **L5:** PCP4, FEZF2, BCL11B, and supporting deep projection-neuron markers.
- **L6:** TLE4, FOXP2, SYT6, TBR1, THEMIS, and other deep-layer markers, with bounded support from intermediate myelin expression.
- **WM:** MBP, PLP1, MOBP, and other myelin genes, opposed by neuronal expression.

These are overlapping biological programs, not exclusive labels. Combining markers should make the scores less dependent on whether a single transcript is captured in a spot. Shared neuronal evidence helps distinguish layers 2–6 from the molecular layer and white matter.

Of the 64 hidden units, 62 cap individual marker contributions using `x - relu(x - t) = min(x, t)`. Sparse markers generally have a cap of 3; abundant markers have explicitly larger caps, up to 5 for PCP4. The remaining two units add `min(max(M - 4.5, 0), 2)` to the L6 score, where `M` is the weighted myelin-gene sum defined in the source. This gives intermediate myelin a limited deep-gray-matter vote while allowing strong myelin evidence to favor WM.

## Development evaluations

All **10 of 10** permitted scoring calls were used. No hidden-test evaluation was performed. [DEV_RESULTS.md](DEV_RESULTS.md) records every evaluation's per-class metrics, confusion matrix, source-hash prefix, and manual revision.

| Evaluation | Macro-F1 | Accuracy |
|---|---:|---:|
| 1 | 0.4310 | 0.5060 |
| 2 | 0.4325 | 0.4423 |
| 3 | 0.4725 | 0.5051 |
| 4 | 0.4850 | 0.5037 |
| 5 | 0.4857 | 0.5267 |
| 6 | 0.4793 | 0.4925 |
| 7 | 0.4916 | 0.5345 |
| 8 | 0.4902 | 0.5364 |
| **9 — selected** | **0.5033** | **0.5285** |
| 10 | 0.4996 | 0.5255 |

Selected model:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| L1 | 0.787 | 0.811 | 0.799 |
| L2 | 0.420 | 0.332 | 0.371 |
| L3 | 0.519 | 0.543 | 0.531 |
| L4 | 0.241 | 0.190 | 0.212 |
| L5 | 0.396 | 0.427 | 0.410 |
| L6 | 0.479 | 0.505 | 0.492 |
| WM | 0.678 | 0.741 | 0.708 |

The selected confusion matrix has true classes in rows and predictions in columns:

```text
       L1   L2   L3   L4   L5   L6   WM
L1    643   40   54   26   34    6   14
L2     23  128   83   23   42    6    0
L3     58  186  631  162  132   38    8
L4     12   12  144   89   79   27    6
L5     19    4  143  120  267  107   15
L6     16   10   85   35   66  233   41
WM     22    5   23   14    6   44  240
```

## Validation and limitations

- `python3 check.py`: passed on the restored final source; shapes and values are valid, including the 64-unit hidden layer.
- `python3 run.py validate_model.py`: passed determinism, finiteness, dimensions, and prediction invariance under gene/class reordering. Seven illustrative marker-rich synthetic profiles each predicted their intended class. These examples are sanity checks, not evidence of biological accuracy; no weights were fitted to them.
- Final `weights.py` SHA256: `628b3e612ad1966e3d731e8de47a404f21f59670e2eb6a341c1d8c4ec0111343`.

L4 remains the weakest class, with substantial confusion among neighboring cortical layers. Mixed cells, sparse transcript capture, and the absence of spatial context limit this classifier. The development section was consulted repeatedly, so its score is a model-selection result rather than an independent estimate. Performance on the hidden donor is unknown. The original labels were partly guided by PCP4 and MBP, which the model also uses.
