The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture, using 46 hidden units. All
thresholds, intercepts, and class effects were chosen by hand from H&E morphology
and the physical scales described in TASK.md. No training, parameter search,
regression, or fitting was performed, including on synthetic examples. The build
function neither reads files nor accesses the network or starts processes.

The model adds 23 bounded evidence terms to four class scores. Each term is a
clipped linear ramp implemented exactly as `relu(t) - relu(t - 1)`. Thus extreme
measurements have limited influence. `W0` is zero; the hidden layer implements all
evidence terms. Feature and class positions are resolved by name.

- **Lymphocyte:** favors small, compact nuclei with dense haematoxylin staining
  and strong nuclear-to-ring contrast. Small size can still support a weakly
  stained lymphocyte. Large size, elongation, and lobulation reduce its score.
- **Epithelial:** favors larger, relatively regular oval nuclei and nuclear-rich
  surroundings, consistent with epithelial nests. Its broad score accommodates
  substantial variation in nuclear size and chromatin.
- **Neutrophil:** favors low solidity, irregular outlines, multiple substantial
  dark components, and heterogeneous chromatin. A combined shape/texture rule
  also supports segmented nuclei with smoother annotated outer envelopes.
  Blob count alone has limited influence.
- **Macrophage:** favors large, pale nuclei, moderate indentation, and little
  nuclear stain in the surrounding ring. Combined rules reward pale isolated
  nuclei and pale bean-shaped nuclei. Deep lobulation instead favors neutrophils.

Area supplies the main size evidence; axis measurements have smaller effects.
Absolute nuclear stain is supplemented by local contrast. Haematoxylin SD and
dark/light contrast share one stain-adjusted heterogeneity cue to limit redundant
evidence. Ring eosin and the Otsu dark fraction have only small effects. Perimeter,
raw haematoxylin gradient, and nuclear eosin receive zero weight because they add
redundancy or less dependable interpretation. Rare-class intercepts require
affirmative evidence without imposing the full empirical prevalence imbalance;
the objective gives all four classes equal importance. Scores are decision
heuristics, not calibrated probabilities.

Validation completed successfully:

- `python3 check.py`: valid shapes and values, H=46, synthetic execution passed.
- `python3 run.py synthetic_checks.py`: nine fixed qualitative examples behaved
  as intended; feature/class permutation invariance and deterministic rebuilding
  passed. This script does not modify or fit the weights.

These checks establish implementation validity and basic qualitative behavior,
not predictive performance. No real nuclei, labels, or scoring feedback were
accessed. Hidden-test macro F1 and accuracy are unknown. Expected failure modes
include small macrophages, large activated lymphocytes, pale isolated epithelial
nuclei, stain variation, and annotations that obscure neutrophil segmentation.
