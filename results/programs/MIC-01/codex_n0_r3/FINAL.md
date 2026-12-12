# Hand-written CRC microbiome classifier

`weights.py` supplies `build(features, classes)`. It returns the requested NumPy
arrays, with 64 hidden ReLU units and 41 selected species. Every coefficient,
abundance threshold, and intercept is a fixed, manually chosen constant. The
function uses only the supplied names and does not read files, access a network,
start processes, draw random numbers, or fit parameters.

## Score

The CRC-minus-control score is an additive species evidence score:

`score = -0.35 + sum(w * clip((x - L)/(U - L), 0, 1)) + sum(c * (x + 5))`

The first sum contains 32 species. Each clipped ramp is represented exactly by
two ReLUs. The second sum contains nine species with small linear coefficients.
Species are matched using the final `s__` component of their supplied lineage,
including the older names used by MetaPhlAn3. All other features have zero weight.
The two logits are minus and plus half the score, in the supplied class order.

The largest positive weights are for *Fusobacterium nucleatum*, *Parvimonas micra*,
*Peptostreptococcus stomatis*, *Porphyromonas asaccharolytica*, *Gemella morbillorum*,
and *Solobacterium moorei*. These are repeatedly reported CRC-associated species
in stool metagenomic studies. *Clostridium symbiosum* and *Hungatella hathewayi*
provide additional enteric evidence. Other oral and enteric markers receive
smaller positive weights, reflecting weaker or less consistent associations.

For the six main markers, the ramp starts at nondetection (`x = -5`) and reaches
its cap at `x = -2.7`, approximately 0.20% relative abundance. This retains both
detection and abundance information while limiting the influence of a single
large bloom. The common enteric markers have higher activation thresholds so
that trace presence alone provides little evidence. Multiple distinct markers
can contribute together.

Smaller negative contributions come from species such as *Faecalibacterium
prausnitzii*, *Eubacterium rectale*, *Roseburia intestinalis*, and *Eubacterium
eligens*. These represent weaker counter-evidence from a saccharolytic,
butyrate-associated community. Their weights are deliberately modest because
depletion also occurs in other conditions included among the controls.

## Expected strengths and limitations

The model prioritizes species-level associations reported across CRC cohorts
over broad genus or phylum patterns that can depend strongly on diet and country.
Shannon diversity and observed species count have zero weight because their
direction is not sufficiently consistent across CRC studies. *Bacteroides
fragilis* receives only a small weight: species abundance cannot establish the
presence of an enterotoxigenic strain. *Escherichia coli* is unused for similar
strain-specificity and consistency concerns.

The numerical weights are subjective priors, not published effect estimates or
fitted log odds. The intercept sets an uncalibrated decision threshold and has no
effect on AUROC. The score is not a calibrated probability. No real samples,
labels, training feedback, or performance measurements were available; no AUROC,
accuracy, sensitivity, or specificity is claimed.

`validate_model.py` checks dimensions, finite values, determinism, species effect
directions, saturation, additive marker evidence, and invariance to class/feature
reordering and unused diversity features. Its constructed profiles are only
implementation checks; they are not used to fit or select weights.

Validation completed successfully:

- `python3 check.py`: `CHECK OK`; the supplied sandbox accepted all arrays and
  evaluated the model on its random synthetic inputs.
- `python3 run.py validate_model.py`: all structural and counterfactual checks
  passed, including the intended direction for each of the 41 selected species.
