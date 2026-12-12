The final model is in `weights.py`. It is a deterministic, hand-written
54-input model with 62 ReLU units. Every coefficient and threshold is fixed;
there is no training, fitting, external lookup, or data access in `build()`.
Feature and class positions are resolved by name.

The score combines three biological assumptions:

- Broad adult expression provides modest evidence of dosage sensitivity.
  Many haploinsufficient genes encode transcriptional regulators, chromatin
  machinery, or other proteins required in several tissues. The 54 tissues
  are assigned to 19 groups, with a fixed total weight divided among each
  group's samples. This limits the influence of repeated samples from an organ.
- Neural expression receives extra weight because neuronal function and
  neurodevelopment are common settings for haploinsufficient disease.
  A bounded bonus for brain expression above a balanced peripheral reference
  also supports genes with restricted neural expression. The reference gives
  equal weight to 11 peripheral tissue groups.
- Strong expression restricted to testis, immune samples, or secretory organs
  receives a small, bounded penalty. This is a weak prior about specialized
  expression and possible dosage tolerance, not a rule that such genes are
  dosage insensitive. These tissues also contribute positive expression evidence.

For each input, the positive expression contribution uses
`f(x) = x - 0.8 * max(x - 1, 0)`: expression above +1 standardized unit has
one fifth the incremental influence. This favors expression across tissues
over a single extreme peak while preserving distinctions at high expression.
The total positive expression weight is 2.15, including 0.80 for the brain
group and 0.12 for peripheral nerve. The brain enrichment bonus is capped at
0.675; testis, immune, and secretory penalties are capped at 0.70, 0.50, and
0.40, respectively. All contrasts use standardized expression, not TPM ratios.

The negative-class logit is zero. The positive-class logit includes an offset
of `log(278 / 21)`, using the class counts supplied in the task. This makes the
zero-input score reflect the stated prior odds and does not affect ranking or
AUROC. The remaining score coefficients are heuristic, so the logits are not
calibrated probabilities and the zero-score threshold is not validated.

Adult expression cannot identify embryonic expression, loss-of-function
constraint, compensation by paralogs, or the molecular disease mechanism.
Some haploinsufficient developmental genes may therefore rank poorly, and
some broadly expressed dosage-tolerant genes may rank highly. The small
negative class and unseen paralog families make performance uncertain.
Neither real examples nor hidden-test labels were accessed, and no AUROC or
other real-data performance is claimed.

Validation commands are `python3 check.py` and
`python3 run.py verify_model.py`; both passed. The supplied checker accepted
the array shapes and values, including the 62-unit hidden layer.
The latter command checks deterministic construction,
finite outputs, feature/class reordering, continuity at activation thresholds,
and qualitative behavior on explicitly constructed expression profiles. It
does not optimize or change weights.
