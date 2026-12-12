# Hand-written muscle-wasting score

`weights.py` implements a deterministic, additive score using 20 of the 63
metabolites. Every coefficient is specified by hand; the other 43 inputs have
zero weight. Forty ReLU units cap each selected standardized input at -2.5 and
+2.5, limiting the influence of an isolated extreme concentration.

The wasting-minus-not-wasting score is

`log(31 / 16) + sum(coefficient[name] * clip(x[name], -2.5, 2.5))`.

The strongest positive evidence is higher tau-methylhistidine and creatine,
consistent with muscle protein turnover and disturbed muscle creatine handling.
Lower creatinine supplies evidence of reduced muscle mass. A small negative
pi-methylhistidine term partially offsets dietary influences on methylhistidines.
These are imperfect indicators: diet and renal function also affect them.

Lower histidine, glutamine, tryptophan, and branched-chain amino acids contribute
evidence of reduced intake and sustained metabolic demand. Related amino acids
receive restrained individual weights because their concentrations can move
together. Lactate and pyruvate provide weaker evidence of altered glycolysis;
ketones, carnitines, and quinolinate supply small supporting contributions.
Glucose and metabolites with especially ambiguous directions receive no weight.

The expectation is that concordant muscle-turnover and amino-acid-depletion
signals will rank wasting patients higher. Circulating amino acids can also rise
during proteolysis, and ketosis varies across cancer cachexia, so these directions
are hypotheses rather than study-specific findings. The supplied 31:16 class
ratio sets the intercept only and does not affect AUROC. The score has not been
calibrated as a probability, and no real-data performance is available.

Validation: `python3 check.py` passed the sandbox build, shape/value checks, and
synthetic-input execution. It confirmed `W0` has shape `(2, 63)` and the hidden
layer has 40 units. These checks do not measure predictive performance.
