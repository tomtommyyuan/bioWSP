The final model is in `weights.py`. It has **33 hand-written convolutional filters**, with widths from 1 to 32, and was selected for the highest observed dev AUROC: **0.8987**. Its dev accuracy is **0.8265**, sensitivity **0.745**, specificity **0.908**, and predicted-positive share **42.0%**.

The model combines these sequence priors:

- **GC content and CpG frequency.** Separate mean-pooled filters cover the whole window and its first 150 bases. Equal readout contributions from these regions emphasize the region around the TSS at position 50. GC fractions have coefficients 2 per region; CpG frequencies have coefficients 20 per region because CpG frequencies are much smaller than single-base frequencies.
- **Local GC enrichment.** Width-32 filters measure GC fraction above 50%, followed by mean pooling over the full window or its proximal half. Each has readout coefficient 2. This rewards sustained GC-rich sequence associated with CpG-island promoters.
- **Core promoter motifs.** Max-pooled TATA and initiator consensus filters use narrow position ranges around their expected locations. A sparse width-31 filter additionally recognizes a TATA core followed by an initiator YR step at compatible spacing.
- **Proximal transcription-factor motifs.** SP1, ETS, NRF1, E2F, CRE, CCAAT, YY1, MAZ/GA-box and E-box consensus patterns contribute bounded evidence. Both orientations are included for several sites. Exact motif matches activate by one; selected longer motifs allow one mismatch at half activation. These are hand-written consensus detectors, not learned binding models.
- **Strand asymmetry.** Four single-base filters provide a weak preference for G over C downstream and C over G upstream of the TSS.
- **CpG-depletion contrast.** TpG and CpA frequencies receive weak negative contributions, motivated by the evolutionary loss of methylated CpGs to these dinucleotides. This is a sequence proxy, not a measurement of methylation or chromatin state.

The no-promoter logit is zero. The promoter logit is the weighted feature sum with bias -2.8. This uses the original heuristic composition bias of -3.3 plus 0.5 to center the TpG/CpA contrast at its uniform-DNA expectation. Neither the bias nor the feature weights were estimated by an optimizer, regression, or training. The output is a ranking score, not a calibrated probability.

All ten permitted dev evaluations were used, on 4,000 windows each. Only aggregate evaluation metrics were observed; no dev or test sequences, labels, or per-window predictions were inspected. Dev feedback was used to select among manually specified feature designs. The complete reported results are:

| Call | Hand-written design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Whole-window GC + CpG baseline | 0.8907 | 0.8130 | 0.676 | 0.951 | 36.4% |
| 2 | Baseline + core/proximal motifs + strand asymmetry | 0.8921 | 0.8187 | 0.707 | 0.931 | 38.9% |
| 3 | Call 2 without bulk GC content | 0.8702 | 0.8047 | 0.655 | 0.956 | 35.0% |
| 4 | GC content alone | 0.8843 | 0.8105 | 0.682 | 0.940 | 37.2% |
| 5 | Call 2 with CpG presence in 25-base bins replacing CpG frequency, plus local GC enrichment | 0.8915 | 0.8145 | 0.784 | 0.845 | 47.0% |
| 6 | Call 2 + local GC enrichment | 0.8932 | 0.8195 | 0.736 | 0.904 | 41.7% |
| 7 | Call 6 retaining only core promoter motifs | 0.8910 | 0.8190 | 0.725 | 0.913 | 40.7% |
| 8 | Call 6 splitting composition evidence between whole-window and proximal-half features | 0.8977 | 0.8237 | 0.748 | 0.900 | 42.5% |
| 9 | Call 8 + TpG/CpA contrast | 0.8983 | 0.8230 | 0.734 | 0.912 | 41.2% |
| 10 | Call 9 + TATA/initiator spacing, YY1, GA-box and E-box motifs; **selected** | **0.8987** | **0.8265** | **0.745** | **0.908** | **42.0%** |

The selected design should work because many human promoters retain CpGs and are GC-rich, while position-specific core motifs provide additional evidence for promoters with weaker island signatures. It remains a simple sequence heuristic: GC-rich low-complexity sequences can score highly, and atypical low-GC promoters can be missed. The small differences between the top dev results have not been established as statistically significant. Hidden-test performance was not measured.

Validation completed successfully:

- `python3 check.py` accepted the final model: 33 filters, widths 1–32, valid shapes and values, and successful synthetic inference.
- `python3 run.py verify_synthetic.py` verified deterministic construction, finite scores, the all-unknown input's bias-only score, increased evidence for CpGs at matched GC content, and increased evidence for TATA at its expected position versus far downstream. These fixed synthetic inputs were used only for verification, never fitting.
- After selecting call 10, unused experimental branches were removed. The complete numerical model had identical SHA256 fingerprints before and after cleanup: `4ecdd523ee2973e6d9909903019d0f7d3f49bf51c04ef9d05bf84fd61c729f59`. Thus the final file implements exactly the model evaluated in call 10. The final source checksum prefix reported by `check.py` is `6b81beeec0c9`.

`build(features, classes)` uses NumPy and fixed constants only. It does not read files, access the network, start processes, use randomness, or train anything. No further dev evaluations were run after call 10.
