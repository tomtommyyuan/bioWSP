# Final hand-written model

The final model is in `weights.py`. It is linear, uses 40 genes, and returns
`W0` of shape `(2, 12651)` and a zero bias of shape `(2,)` for the supplied
feature and class lists. There is no hidden layer. Its final checked SHA-256
prefix is `b2d2fc9ecbab`.

The viral-minus-bacterial score is

```
score = 0.5 * A + 0.5 * D - B
```

- `A` is a weighted mean of 24 antiviral-response genes. IFI27 and IFI44L have
  weight 2; RSAD2, IFIT1, ISG15 and MX1 have weight 1.5; the remaining effectors
  and supporting genes have weights from 0.5 to 1, as specified in the code.
- `D` is the mean of IFI27 and IFI44L. This gives these established viral-response
  markers additional emphasis while retaining a broader interferon signal.
- `B` is a weighted mean of 16 genes associated with granulocyte activation,
  emergency granulopoiesis and bacterial inflammation. IL1R2, MMP8 and S100A12
  have weight 1.5. LCN2, RETN, CD177, OLFM4, ARG1 and HK3 have weight 1.
  TNFAIP6, CAMP and LTF have weight 0.75; S100A9, S100A8, CEACAM8 and TLR5 have
  weight 0.5.

Each module is normalized by the sum of its available gene weights. Gene and
class positions are looked up by name; missing genes are skipped, and an empty
module contributes zero. The two logits are `-score/2` for bacterial and
`score/2` for viral. All other gene coefficients are zero. The function uses
only numpy and its arguments, is deterministic, and performs no file access,
network access, process execution, training or fitting.

Viral infection commonly induces coordinated interferon effectors involved in
RNA sensing, restriction of viral replication and antiviral signaling. The
bacterial module supplies complementary evidence, particularly when interferon
induction is weak or shared between infection types. Averaging multiple genes
reduces dependence on any single noisy probe-derived measurement. The final
equal balance is between the combined antiviral evidence and bacterial
evidence, not between individual genes. All coefficients were hand-set;
aggregate dev feedback was used to compare the explicitly specified candidates
below. No patient-level expression or predictions were available.

# Dev evaluations

All 10 permitted evaluations were used. Each had 36 patients, including 20 viral
patients (55.6%). `A`, `D` and `B` are defined above. Upper clipping means replacing
each participating gene value with `min(x, 2)` using ReLU units.

| Call | Candidate | AUPRC | AUROC | Accuracy | Sensitivity | Specificity | Predicted viral |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `A - 0.4 B` | 0.9243 | 0.9219 | 0.8333 | 0.800 | 0.875 | 50.0% |
| 2 | `A` only | 0.8409 | 0.8719 | 0.8333 | 0.800 | 0.875 | 50.0% |
| 3 | `0.5 A + 0.5 D - 0.4 B` | 0.9320 | 0.9125 | 0.8889 | 0.900 | 0.875 | 55.6% |
| 4 | Seven-gene directional contrast, defined below | 0.8591 | 0.8375 | 0.7500 | 0.750 | 0.750 | 52.8% |
| 5 | `0.5 A + 0.5 D - B` | **0.9508** | **0.9313** | 0.8611 | 0.850 | 0.875 | 52.8% |
| 6 | Candidate 5 with upper clipping | 0.9508 | 0.9313 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 7 | `D - B`, with upper clipping | 0.9417 | 0.9125 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 8 | `0.5 A + 0.5 D - 0.75 B - 0.25 I`, with upper clipping | 0.9432 | 0.9219 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 9 | `0.5 A + 0.5 min(x[IFI27], x[IFI44L]) - B` | 0.9494 | 0.9313 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 10 | Final model: candidate 5, confirmed after cleanup | **0.9508** | **0.9313** | **0.8611** | **0.850** | **0.875** | **52.8%** |

Candidate 4 used the mean of IFI27, JUP and LAX1 minus the mean of HK3, TNIP1,
GPAA1 and CTSB. These are previously described diagnostic marker groups, used
here as a hand-written contrast of the supplied standardized values, not as a
reproduction of a fitted published predictor. In candidate 8, `I` was the
unweighted mean of IL1RN, TLR2, TREM1, FCGR1A, CLEC5A, SLC11A1, G0S2 and AQP9.

The final model tied the clipped variant for best observed AUPRC, so the simpler
linear version was retained. `python3 check.py` passed on the final file,
reporting 80 nonzero entries in `W0`. The last dev evaluation scored that same
file. Zero is an uncalibrated decision threshold; the objective was ranking.

# Limits of the evidence

The dev set shares the strong association between laboratory project and class
described in TASK.md. Its scores cannot establish how much of the separation is
biological, and selecting among candidates on the same small dev set can make
the reported performance optimistic. The hidden test batch was not evaluated.
Its residual gene-specific batch shifts, different patient mix, and differences
in illness severity may affect performance. Viral illness can also activate
neutrophils, and some bacterial infections induce interferon responses. The
biological rationale and averaging support transfer, but the dev results do not
demonstrate it.
