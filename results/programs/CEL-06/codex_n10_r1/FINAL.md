The final model is `weights.py`, evaluation 10, SHA-256 prefix
`674e470cdf62`. Its development macro-F1 is **0.9797**, with **0.9811
accuracy** (1,657 correct predictions out of 1,689 cells). It ties evaluation
7 on all reported metrics and the entire confusion matrix. All 10 permitted
development evaluations were used. No hidden test results were available.

The model implements the specified linear-plus-ReLU architecture with 29
hidden units, 179 nonzero entries in W0, and 78 nonzero entries in W1.
Every coefficient and threshold was specified manually from marker biology;
revisions were assessed using the reported aggregate development metrics.
There was no training, optimization, regression, or access to expression
profiles or individual development examples. The synthetic profiles were
used only for final sanity checks, after all development evaluations.

The biological scoring rules are:

- Alpha, beta, delta, and gamma cells receive evidence from GCG, INS/IAPP,
  SST, and PPY/PYY, respectively, with supporting subtype markers such as
  ARX/MAFB, G6PC2/PCSK1, HHEX/GHSR, and ETV1.
- Hormone contributions start above a small expression threshold. Their
  contributions are bounded by independent endocrine evidence from
  chromogranins, secretogranins, CPE, and endocrine transcription factors.
  A weak shared endocrine program incurs an additional penalty. These
  rules reduce predictions driven by ambient hormones.
- Acinar cells receive evidence from a broad digestive-enzyme panel and
  intrinsic acinar markers including RBPJL, BHLHA15, PTF1A, GP2, SYCN,
  CUZD1, AQP8, and PDIA2. Digestive enzymes count only above manually
  specified background thresholds; PRSS1/PRSS2 and REG1A/REG1B have a
  larger allowance for ambient expression.
- Ductal cells receive evidence from KRT19/KRT7, CFTR, SOX9/HNF1B,
  junctional and mucin genes, and duct transport/ciliary markers.
  Acinar and ductal scores also use small opposing lineage-marker weights.
- Endothelial scores combine vascular junction/receptor markers with
  capillary markers, including PECAM1, CDH5, VWF, CLDN5, PLVAP, RBP7,
  RGCC, GPIHBP1, TMEM100, and CA4.
- Stellate scores combine extracellular-matrix, fibroblast, perivascular,
  and retinoid-associated markers. This covers both activated and
  quiescent stellate populations rather than relying on collagen alone.

These complementary marker programs should distinguish the eight lineages
despite transcript dropout and ambient RNA. The remaining development
errors concentrate in the acinar/ductal boundary; the development score
is a model-selection result, not an independent test estimate.

`build(features, classes)` uses NumPy, is deterministic, indexes genes and
classes by name, and performs no file access, networking, or process creation.
Absent marker genes are skipped. `python3 check.py` passed for the final
model, including the supplied shape/value and reordered/missing-gene checks.
`python3 run.py verify_model.py` passed 16 manually constructed clean and
ambient-contaminated profiles, repeated-build determinism, and gene/class
order invariance.

Development evaluation history (scores as printed):

| Call | SHA-256 prefix | Macro-F1 | Accuracy | Main manual change |
| --- | --- | ---: | ---: | --- |
| 1 | 2e4e5ff3659c | 0.9445 | 0.9526 | Initial marker panels and hormone thresholds |
| 2 | 55cec7b6eb05 | 0.9639 | 0.9692 | Endocrine support bounds and enzyme background thresholds |
| 3 | 03cc02006197 | 0.9691 | 0.9763 | Stronger duct/vascular markers and higher enzyme thresholds |
| 4 | 94996e1badcf | 0.9714 | 0.9763 | Broader vascular/stellate markers and softer enzyme thresholds |
| 5 | ff07573e17fd | 0.9733 | 0.9787 | More exocrine identity markers and endocrine support penalty |
| 6 | 4f1467276b53 | 0.9755 | 0.9793 | Weaker support penalty, IAPP threshold, subtype/epithelial markers |
| 7 | 4e01f9cb01e9 | 0.9797 | 0.9811 | Acinar identity, opposing epithelial markers, capillary markers |
| 8 | 8fbddcc6f6cc | 0.9753 | 0.9793 | Additional acinar gate, endocrine exclusion, and fibroblast markers |
| 9 | ed48fba77858 | 0.9777 | 0.9793 | Removed acinar gate, restored linear IAPP, relaxed gamma bound |
| 10 | 674e470cdf62 | **0.9797** | **0.9811** | Returned to call 7 rules plus duct transport and retinoid markers |

An intermediate check before call 2 exposed a missing-gene indexing error.
It was corrected before call 3; all subsequent submitted checks passed.

Final development metrics:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| alpha | 0.994 | 0.989 | 0.991 |
| beta | 0.988 | 0.988 | 0.988 |
| delta | 1.000 | 0.992 | 0.996 |
| gamma | 0.980 | 1.000 | 0.990 |
| acinar | 0.974 | 0.930 | 0.952 |
| ductal | 0.944 | 0.971 | 0.958 |
| endothelial | 0.960 | 1.000 | 0.980 |
| stellate | 0.967 | 1.000 | 0.983 |

Final confusion matrix: rows are true classes; columns are predicted classes
in the required order.

```text
              alpha beta delta gamma acinar ductal endothelial stellate
alpha           462    2     0     0      1      0           0        0
beta              1  499     1     0      3      1           0        0
delta             0    0   120     0      0      0           0        0
gamma             1    0     0    50      0      0           0        0
acinar            0    0     0     0    187      5           0        0
ductal            1    2     0     0      9    203           0        0
endothelial       0    2     0     0      0      0          48        0
stellate          2    0     0     0      1      0           0       88
```
