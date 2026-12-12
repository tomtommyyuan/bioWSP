# Final hand-written model

`weights.py` defines the required deterministic `build(features, classes)` using
NumPy. It uses 61 measured genes and 56 ReLU units with the supplied feature
list. All gene indices and class indices are resolved by name; missing genes
are omitted and each module's remaining weights are renormalized. A missing
module contributes zero. The builder performs no file access, process creation,
network access, random sampling, training, or fitting.

The viral-minus-bacterial score is

```
A = weighted mean of 26 antiviral genes, each clipped to [-2.5, 2.5]
B = clip(weighted mean of 27 bacterial-response genes, -2, 2)
L = clip(mean of 8 lymphocyte-associated genes, -2, 2)
score = A - B + 0.25 * L
```

These are averages of the supplied standardized expression values, not raw
expression comparisons across genes. The class logits are `-score/2` for
bacterial and `score/2` for viral, with zero bias. The linear layer and the
identity `clip(z, -t, t) = z - relu(z-t) + relu(-z-t)` implement the score
exactly. Its mathematical range is [-5, 5]. It is a ranking score, not a
calibrated probability.

The antiviral module emphasizes IFI27, IFI44L, RSAD2, MX1, IFI44, IFIT genes,
OAS genes, ISG15, and IFI6. These reflect the coordinated interferon response
commonly induced by respiratory viruses. Other interferon effectors provide
coverage across patients with differing response patterns.

The bacterial module includes HK3, IL1R2, S100A12, RETN, MMP8, CD177, OLFM4,
LCN2, and related inflammatory, metabolic, and granulocyte genes. It captures
neutrophil activation and emergency granulopoiesis, which often accompany
bacterial respiratory infection. The small lymphocyte component represents
relative preservation of T-cell-associated expression compared with the
lymphocyte depletion often accompanying systemic bacterial inflammation.
Its lower weight reflects its weaker etiologic specificity.

All weights and thresholds were manually specified. Broader coverage should
reduce dependence on any one probe or response pathway. Clipping limits
extreme contributions, while preserving ordinary expression differences;
the individual-gene threshold of 2.5 is just outside the typical training
tails described in TASK.md. Module thresholds of 2 are conservative limits
for averages of standardized values. These choices do not estimate or remove
batch effects.

# Dev evaluations

Nine of the ten permitted dev evaluations were used. The table records every
reported result, in evaluation order. No patient-level data or predictions
were available. The alternatives were hand-specified; aggregate dev results
informed model selection.

| Call | Hand-written variant | AUPRC | AUROC | Accuracy | Sensitivity | Specificity | Predicted viral |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Broad antiviral minus 0.4 times a 16-gene bacterial module | 0.9306 | 0.9250 | 0.8333 | 0.800 | 0.875 | 50.0% |
| 2 | Call 1, antiviral genes clipped at 3 and bacterial module at 2 | 0.9306 | 0.9250 | 0.8333 | 0.800 | 0.875 | 50.0% |
| 3 | Seven antiviral genes emphasizing IFI27/IFI44L, same bacterial component | 0.9297 | 0.9062 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 4 | Equal-weight IFI27/JUP/LAX1 versus HK3/TNIP1/GPAA1/CTSB modules | 0.8591 | 0.8375 | 0.7500 | 0.750 | 0.750 | 52.8% |
| 5 | Broad antiviral module alone | 0.8615 | 0.8781 | 0.8333 | 0.800 | 0.875 | 50.0% |
| 6 | Broad antiviral minus the 16-gene bacterial module, equal module weights | 0.9428 | 0.9281 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 7 | Call 6 plus 0.25 times the lymphocyte module | 0.9514 | 0.9281 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 8 | Call 7 with bacterial coverage expanded to 27 genes | 0.9547 | 0.9313 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 9 | Final bounded version of call 8 | **0.9547** | **0.9313** | **0.8611** | **0.850** | **0.875** | **52.8%** |

The dev set contains 36 patients, including 20 viral patients. At score > 0,
the final model correctly identifies 17/20 viral and 14/16 bacterial patients.
Bounding preserves the reported performance of the best linear candidate.

These are small, selection-influenced dev estimates, and disease class is
strongly confounded with laboratory project in dev. They do not establish
performance in the hidden second batch. Residual batch shifts, patient age
and severity, and nonexclusive immune responses remain limitations. Neither
training patients nor hidden test patients were inspected or scored here.

# Verification

- `python3 check.py`: passed on the final file, source SHA-256 prefix
  `a6d336cdb155`; W0 shape (2, 12651), 122 nonzero entries; H = 56.
- `python3 run.py verify_model.py`: passed deterministic construction,
  gene-order and class-order invariance, omitted/unknown gene handling,
  synthetic biological direction checks, and extreme-input score bounds.
- Removing experimental branches preserved every weight array byte-for-byte
  from dev call 9 (evaluated source prefix `8f0e1278becf`). The weight-array
  digest before and after cleanup was
  `be3ecb573ba6d8734afb913b00aaa8cd64549dbf3840f3a87c24f01d87102d78`.

`verify_model.py` remains as a reproducible synthetic check. It does not fit
parameters or use patient data.
