# Final model

`weights.py` implements a deterministic linear score using 12 of the 63
standardized metabolite inputs. It returns NumPy arrays `W0` of shape (2, 63)
and `b` of shape (2,). There is no hidden layer, training, file access, network
access, or process creation in `build()`.

For the supplied class order, the score is

```
logits[1] - logits[0] = log(31/16) + sum(coefficient[name] * x[name])
```

| Metabolite | Coefficient |
|---|---:|
| Glutamine | +0.55 |
| Histidine | +0.50 |
| Tryptophan | +0.45 |
| Valine | +0.40 |
| Leucine | +0.28 |
| Isoleucine | +0.28 |
| Alanine | +0.20 |
| Asparagine | +0.12 |
| Lysine | +0.12 |
| Threonine | +0.12 |
| Glycine | +0.10 |
| Serine | +0.10 |

All other coefficients are zero. The class rows are opposite halves of the
score weights and intercept. Features and classes are located by name.
The intercept uses the stated training class counts and does not affect AUROC.
The score is a ranking function, not a calibrated probability.

## Rationale

Muscle proteolysis releases amino acids into circulation. Glutamine and alanine
are important exported substrates, while essential amino acids can reflect
protein breakdown and reduced anabolic uptake. A joint elevation can therefore
indicate catabolism when release exceeds utilization. The competing possibility
is lower circulating concentrations through poor intake and increased tumor,
immune, or hepatic uptake. Serum concentrations measure the balance of these
processes rather than muscle breakdown directly.

All coefficient magnitudes were assigned by hand. Larger weights emphasize
glutamine, histidine, tryptophan, and valine; leucine and isoleucine share smaller
weights to moderate the combined contribution of the related branched-chain
amino acids. Other amino acids provide modest supporting contributions. These
are heuristic weights, not measured effect sizes or established causal signs.

Development comparisons strongly favored the release interpretation over the
initial depletion interpretation. Adding creatinine, creatine, methylhistidine,
ketone, and other metabolic terms did not improve the reported performance.
The final model retains the simpler amino-acid score. Equal weighting performed
slightly worse, and clipping inputs added complexity without improving results.

## Development results

Five of the ten permitted development evaluations were used. Each evaluated
15 patients: 9 wasting and 6 not wasting. The table reports every result seen.

| Call | Manually specified candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Amino-acid depletion plus muscle-turnover and energy-metabolism terms | 0.0370 | 0.4667 | 0.778 | 0.000 | 86.7% |
| 2 | Reverse the 12 amino-acid coefficients to positive; retain other terms | 0.9630 | 0.8667 | 0.778 | 1.000 | 46.7% |
| 3 | Positive 12-amino-acid linear score alone; **final model** | **0.9630** | **0.8667** | **0.778** | **1.000** | **46.7%** |
| 4 | Equal +0.25 weights for 13 proteinogenic amino acids, adding tyrosine | 0.9444 | 0.8667 | 0.778 | 1.000 | 46.7% |
| 5 | Call 3 weights with each selected input clipped to [-2, 2] by 24 fixed ReLU units | 0.9630 | 0.8667 | 0.778 | 1.000 | 46.7% |

Call 1 used the negatives of the final amino-acid coefficients. Calls 1 and 2
also used these manually chosen terms: creatinine -0.90, creatine +0.55,
tau-methylhistidine +0.35, 3-hydroxybutyrate +0.30, acetone +0.20, acetate +0.08,
lactate +0.35, pyruvate +0.10, glucose -0.10, carnitine -0.15,
O-acetylcarnitine +0.15, 3-aminoisobutyrate +0.08, hypoxanthine +0.18,
quinolinate +0.18, taurine +0.10, and betaine -0.10. Every candidate used
the same log(31/16) intercept. No automatic search or parameter fitting was used.

At score > 0, the final model has 7 true positives, 6 true negatives,
2 false negatives, and 0 false positives on development patients. The final
model restores call 3 exactly in its mathematical behavior.

`python3 check.py` validates the final model's shapes, values, sandboxed build,
and execution on synthetic inputs. No real patient inputs were inspected.
The hidden test set was not evaluated. Development results informed candidate
selection, so they are not an independent estimate of generalization; with
only 54 positive-negative pairs, one pair changes AUROC by about 0.0185.
