The final model is `weights.py`, exposing `build(features, classes)`. It returns
float32 `W0`, `b`, `W1`, `b1`, and `W2` for the specified architecture, with 32
hidden units and 77 active genes. Every coefficient, bias, and threshold is a handwritten constant.
The function uses only NumPy and its arguments, performs no fitting or external
I/O, and is deterministic. Unused genes have zero weights.

The classifier combines 18 biological expression programs:

| Label | Main evidence |
| --- | --- |
| L1 | RELN/NDNF, AQP4/GFAP and other astrocytic genes, occasional pial extracellular matrix, relatively little excitatory-neuron expression |
| L2 | CUX2/CUX1/LINC00507 plus HPCA/HPCAL1/RASGRF2 and CALB2/LAMP5 |
| L3 | Shared upper-layer identity plus FREM3, weaker CBLN2/CARTPT evidence, and neurofilaments |
| L4 | RORB, supported by SCNN1A/KCNH8/KCNIP2 and a small PDGFD contribution |
| L5 | PCP4 plus FEZF2/BCL11B/ETV1 and other deep projection-neuron cues |
| L6 | THEMIS/SULF2, TLE4/FOXP2/SYT6/TBR1, weaker subplate-associated signals, and modest myelin expression |
| WM | Several myelin and mature oligodendrocyte genes, including MBP/PLP1/MOBP, relative to neuronal expression |

For a program sum `s`, the model uses `s - relu(s - cap)` to limit its influence.
Seven additional enrichment rules use pairs of ReLUs to give bounded bonuses
when a signature exceeds competing signatures. For example, myelin relative to
neuronal expression supports WM, while astrocytic expression relative to
neuronal and myelin expression supports L1. These rules operate directly on raw
program sums and fit exactly into the single hidden layer. The small class
offsets do not encode the supplied test-set frequencies; absent all evidence,
the model defaults to L3.

The rationale is that laminar excitatory-neuron identities and the transition
from superficial neuropil to myelinated tissue retain information about depth
even in mixed-cell Visium spots. Multiple markers provide alternative evidence
when individual transcripts are undetected. Shared markers contribute to
several nearby layers rather than being treated as exclusive. PCP4 and MBP also
have a direct connection to the annotation procedure described in TASK.md.

The weights and thresholds are biological heuristics, not calibrated estimates.
Human cortical markers overlap, inhibitory neurons and glia occur across layers,
and low-quality or boundary spots can lack decisive evidence. In particular,
L2 versus L3 and adjacent deep layers remain uncertain without spatial context.
No real expression data, labels, training, optimization, or scoring feedback were
used. Synthetic marker checks establish basic behavior only; they cannot
establish macro-F1, accuracy, or donor generalization.

Validation completed successfully:

- `python3 check.py`: CHECK OK; the arrays satisfy the required shapes and
  values and run on the checker's synthetic inputs.
- `python3 run.py verify_model.py`: all seven hand-constructed marker profiles
  produced their intended labels. Repeated construction was identical, all
  weights were finite, gene/class reordering preserved predictions and scores,
  and changing an unused gene had no effect.

These checks did not fit or change any model weights. `verify_model.py` is
included to make the synthetic checks reproducible.
