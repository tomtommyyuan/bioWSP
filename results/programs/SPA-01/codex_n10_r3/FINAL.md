# Hand-written cortical layer classifier

The final model is in `weights.py`. It was selected from ten manually specified
candidates and achieved **macro-F1 0.4623** and **accuracy 0.4923** on the 4,221-spot
dev section. Its evaluated SHA-256 prefix is `509a3445822d`.

## Model and biological rationale

`build(features, classes)` returns NumPy arrays for the specified model. It looks
up gene and class names, uses fixed coefficients, and is deterministic. It does
not read files, access a network, launch processes, or perform fitting. No real
expression vectors were inspected. Revisions were made by hand using biological
marker knowledge and the aggregate feedback from the ten permitted evaluations;
there was no optimizer, regression, gradient calculation, or synthetic training.

The linear scores combine positive marker evidence with opposing evidence:

| Class | Main positive evidence | Rationale |
| --- | --- | --- |
| L1 | RELN, NDNF, LAMP5, CXCL14, AQP4, GFAP, HOPX | Superficial interneuron and astrocyte signals, opposed by excitatory-neuron and myelin markers. |
| L2 | CUX2, LINC00507, HPCAL1, CALB1, CBLN2 | Superficial cortical programs, with neurofilament and myelin penalties. |
| L3 | NEFH, NEFM, FREM3, LINC00507, CUX2, RASGRF2 | Supragranular pyramidal-neuron evidence, opposed by RORB, PCP4, and myelin. |
| L4 | RORB, SCN4B, TRABD2A, KCNH8, DAPK2, CUX1 | RORB-associated middle-layer programs, supported by neuronal evidence and opposed by deep-layer markers. |
| L5 | PCP4, FEZF2, BCL11B, ETV1, CRYM | Deep projection-neuron evidence, opposed by superficial programs. PCP4 also reflects a marker used during the original annotation. |
| L6 | TLE4, FOXP2, SYT6, SULF1, TSHZ2, THEMIS, KRT17 | Deep cortical marker evidence together with moderate myelination. |
| WM | MBP, PLP1, MOBP, MOG, MAG, CLDN11 | Multiple oligodendrocyte/myelin markers, opposed by neuronal expression. |

These are overlapping, imperfect marker programs, not exclusive cell-type or
layer identities. Summing several markers helps tolerate sparse transcript
capture and the mixture of cells within a spot. The scores are relative evidence,
not calibrated probabilities. Fixed class offsets balance the different programs.
Missing gene names are skipped; both matrix axes follow the supplied name lists.

The hidden layer implements two interpretable operations:

1. Each marker is capped using `x - relu(x - cap)`. The cap is 4 for most markers
   and 6 for the six principal myelin markers. This bounds individual transcript
   contributions while retaining stronger myelin evidence in white matter.
2. Let `m = 0.4*x[MBP] + 0.3*x[PLP1] + 0.3*x[MOBP]`. Layer 6 receives
   `0.8 * (relu(m - 1.8) - relu(m - 3.3))`. This gives moderate intracortical
   myelination a bonus that stops growing at 1.2, so extreme myelination does not
   produce an indefinitely increasing layer-6 bonus.

All coefficients, caps, thresholds, and offsets are explicit constants in the
source. The model uses only named genes and a small hidden layer within the
64-unit limit.

## All dev evaluations

Exactly ten scoring calls were used. The final candidate had the highest
macro-F1, the requested selection criterion. The notes describe the main manual
changes, not an automated search.

| Call | SHA-256 prefix | Macro-F1 | Accuracy | Main change |
| ---: | --- | ---: | ---: | --- |
| 1 | `6bb8936e005e` | 0.3429 | 0.3928 | Initial capped marker scores. |
| 2 | `72ad1b47dd37` | 0.3325 | 0.3651 | Large offset changes; layer 6 became overpredicted. |
| 3 | `304a81bcad47` | 0.4196 | 0.4636 | More moderate offsets. |
| 4 | `4ba4446ba627` | 0.4447 | 0.4750 | Revised layer-2/4/6 markers and a layer-6 myelin bonus. |
| 5 | `d07266660c6b` | 0.4496 | 0.4693 | Stronger opposing superficial/deep markers and PCP4 evidence. |
| 6 | `b6644fd6731e` | 0.4522 | 0.4835 | Upper-layer myelin penalties and shared neuronal support in layer 4. |
| 7 | `66d90daa6bd9` | 0.4528 | 0.4710 | Stronger neuronal penalties for WM and superficial penalties for layer 5. |
| 8 | `585e97d4f6a0` | 0.4520 | 0.4674 | Bounded layer-6 myelin bonus, higher myelin caps, and marker adjustments. |
| 9 | `efcc078259e7` | 0.4561 | 0.4861 | Stronger specific deep-layer markers and revised offsets. |
| 10 | `509a3445822d` | **0.4623** | **0.4923** | Stronger astrocyte support for L1, revised opposing L4 markers, and a modest L6 offset increase. |

### Final per-class results

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| L1 | 0.670 | 0.702 | 0.685 |
| L2 | 0.344 | 0.297 | 0.319 |
| L3 | 0.475 | 0.543 | 0.507 |
| L4 | 0.214 | 0.199 | 0.206 |
| L5 | 0.410 | 0.453 | 0.431 |
| L6 | 0.506 | 0.420 | 0.459 |
| WM | 0.698 | 0.573 | 0.629 |

Confusion matrix: rows are true classes; columns are predictions.

| True / predicted | L1 | L2 | L3 | L4 | L5 | L6 | WM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 547 | 60 | 64 | 30 | 37 | 37 | 42 |
| L2 | 42 | 105 | 90 | 23 | 33 | 12 | 0 |
| L3 | 118 | 170 | 577 | 124 | 115 | 87 | 24 |
| L4 | 25 | 6 | 144 | 79 | 66 | 36 | 13 |
| L5 | 22 | 6 | 120 | 99 | 277 | 113 | 38 |
| L6 | 7 | 4 | 55 | 30 | 77 | 246 | 67 |
| WM | 18 | 3 | 13 | 12 | 6 | 55 | 247 |

## Validation and limitations

The final `python3 check.py` passed the sandbox, array-shape/value, and random
synthetic-input checks. These checks establish implementation validity, not
biological accuracy. The reported dev metrics come from `python3 eval_dev.py`.

Layer 4 remains the weakest class: many of its spots are called L3 or L5.
Layers 2 and 3 also share substantial expression programs, and the model cannot
use spatial adjacency or histological structure to resolve ambiguous mixed-cell
spots. Low-count and retained QC-excluded spots are especially difficult because
absence of a marker need not mean absence of the corresponding cell type.

The dev results informed manual revisions and candidate selection, so they are
not an untouched estimate of generalization. The hidden test set is from a
different donor; its performance has not been measured. Marker-based rules give
a biological reason to expect some transfer, but donor differences, sampling,
and the partly expression-guided single-annotator labels limit that expectation.
