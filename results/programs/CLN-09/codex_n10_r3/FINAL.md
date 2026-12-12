The final model is in `weights.py`. Its selected dev AUROC is **0.7666**, with accuracy **0.7143**, sensitivity **0.515**, specificity **0.877**, and **29.9%** predicted pCR at score > 0. All ten permitted dev evaluations were used.

The model returns the specified NumPy arrays, with 64 hidden ReLU units. It uses receptor status, assigned treatment arm, and 41 protein endpoints; the other 98 protein endpoints have zero weight. Every coefficient is hand-written. There was no training, regression, optimization, patient-level data access, or external lookup. `build()` is deterministic and does not read files, access the network, or launch processes.

The score starts with hand-chosen subtype and arm effects. Hormone-receptor positivity lowers expected pCR, while HER2 positivity and HER2-directed regimens generally raise it. Six binary interactions express subtype-dependent differences, including the greater expected contribution of veliparib/carboplatin in HR-negative disease and neratinib in HER2-positive disease. These are assigned-regimen prediction heuristics, not estimates of causal effects of switching treatment.

Protein evidence refines this baseline:

- ER, androgen receptor, cyclin D1, and STAT5 provide negative evidence associated with luminal differentiation. Ki67, cyclins A2/B1, and phospho-histone H3 provide positive evidence associated with cycling cells and chemotherapy sensitivity.
- HER2 abundance and Tyr1248 phosphorylation contribute positively in HER2-positive patients. Activated HER2/EGFR contributes additional evidence in the neratinib arm.
- HLA class II, STAT1, CD3, and PD-L1 represent antigen presentation and immune activity. HLA, STAT1, and PD-L1 receive additional weight in the pembrolizumab arm. CD3 receives a smaller weight because the assay samples laser-captured epithelium.
- AKT activation receives a small general resistance penalty and a larger positive contribution in the MK-2206 arm; mTOR-pathway activity also contributes in that arm. Alternate survival signaling, apoptosis, and replication stress receive small supporting weights. DNA-damage phosphorylation is not treated as a direct measurement of homologous-recombination deficiency.

Protein values are centered on the rounded medians supplied in TASK.md. ER, proliferation, and HLA assays are each bounded before combination; weaker pathways use bounded, prespecified weighted averages. Each centered signal is clipped to [-1, 1] using two ReLUs. All protein contributions are multiplied by 0.5 to reflect assay uncertainty. This prevents extreme intensities from dominating, limits redundant evidence from correlated markers, and makes median-imputed endpoints approximately neutral. Binary treatment gates use a margin of 64, beyond the stated intensity range. The hidden layer contains six categorical interaction units and 29 pairs of protein-signal units.

The following are all observed dev results. Candidates were revised manually and selected by AUROC, without adjusting the decision threshold.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted pCR |
|---|---|---|---|---|---|---|
| 1 | Receptor and arm baseline | 0.7313 | 0.6259 | 0.227 | 0.951 | 12.9% |
| 2 | Broad bounded biological programs | 0.7475 | 0.6803 | 0.667 | 0.691 | 46.9% |
| 3 | Core ER, proliferation, HER2, HLA, and STAT1 only | 0.7411 | 0.6939 | 0.667 | 0.716 | 45.6% |
| 4 | Stronger principal protein signals | 0.7460 | 0.6871 | 0.727 | 0.654 | 51.7% |
| 5 | Strong proteins with reduced clinical receptor effects | 0.7447 | 0.6939 | 0.758 | 0.642 | 53.7% |
| 6 | Broad programs with protein contributions halved | 0.7565 | 0.7143 | 0.576 | 0.827 | 35.4% |
| 7 | Individual bounds on main assays; six weak terms omitted | 0.7609 | 0.7211 | 0.561 | 0.852 | 33.3% |
| 8 | Candidate 7 with stronger treatment-arm contrasts | 0.7598 | 0.7211 | 0.591 | 0.827 | 36.1% |
| 9 | Candidate 7 with symmetric one-SD bounds | 0.7643 | 0.7007 | 0.485 | 0.877 | 28.6% |
| 10 | Candidate 9 with stronger drug-specific protein evidence; selected | **0.7666** | **0.7143** | **0.515** | **0.877** | **29.9%** |

The selected candidate improves dev AUROC by 0.0353 over the categorical baseline. These 147 patients were used for candidate selection, so this is a selection-set result; hidden-test performance is unknown. The score is intended for ranking and is not a calibrated probability.

Validation passed with `python3 check.py` and `python3 run.py verify_model.py`. Synthetic checks cover all 32 categorical combinations at reference medians, determinism, array dimensions, finite outputs, intended signal directions, HER2 gating and saturation, stronger immune evidence under pembrolizumab, AKT's treatment-dependent direction, and invariance to feature/class reordering. No synthetic inputs were used for fitting.

Cleanup removed unused code after evaluation 10. The final source SHA256 prefix is `e6b70192e7d7`; the evaluated source prefix was `3a6b4645a80c`. The compiled arrays were verified byte-for-byte unchanged using their combined SHA256: `486826f6c30edb5a88e0b1a577950dde9d1e3422bfa2723ceafca134b8faf65c`.
