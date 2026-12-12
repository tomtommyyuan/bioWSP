The final model is in `weights.py`. It restores the numerical model from dev
evaluation 7, which had the highest reported AUROC: **0.9952** on 4,000 dev
windows. Its accuracy was **96.27%**, sensitivity **93.8%**, specificity **98.7%**,
and predicted-positive share **47.8%**. The hidden test set was not evaluated.

The model has six filters: three hand-specified donor motif families, each in
both strand orientations. The major-spliceosome GT donor uses a nine-base PWM
covering the last three exonic and first six intronic bases, approximating
`CAG|GTAAGT`. GC donors have a separate nine-base PWM with stronger flanking
preferences. Minor-spliceosome donors use the eight-base intronic consensus
`(G/A)TATCCTT`. All frequency tables are biological approximations written by
hand, not estimates from the benchmark.

Weights are natural-log odds against a uniform A/C/G/T background. GT and GC
branches require their respective dinucleotides: a -20 weight for a core
mismatch exceeds the maximum possible support from the other positions.
The activation bias is 2; rare-family biases additionally include log(0.007)
for GC donors and log(0.003) for minor-spliceosome donors. These fixed, approximate
rarity priors limit evidence from accidental matches. Each activation is
rectified, and the donor score is the sum of all six activations minus 5.
Output rows are selected by class name.

Each filter pools a single start position. The coordinate comparisons support
placing the last exonic base at zero-based position 300: the major donor motif
starts at 298 on the forward strand and at 294 in its reverse-complement
orientation. The minor motif starts at 301 or 292, respectively. This focuses
the detector on the annotated center and avoids incidental nearby motifs.
Reverse-strand tests preserve this anchor, accounting for the one-base
recentering required when reverse-complementing an even-length window.

The rationale is that human donors usually combine a conserved intronic core
with recognizable U1 or U12 recognition sequences. Modeling both orientations
handles the reference-strand input convention, while separate rare-family
filters recover sites poorly described by the common GT motif. The model does
not represent distant regulatory context or establish biological functionality.

All ten permitted dev evaluations were used. Only aggregate metrics were
observed; no benchmark sequences or labels were read. There was no optimization,
regression, gradient computation, or fitting on synthetic or real sequences.
Dev metrics guided selection among the manually specified models below.
Sensitivity and specificity are recorded at the precision printed by the
evaluator; the last four metric columns are percentages.

| Call | Model change | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Common donor PWM; five nearby starts per strand | 0.9800 | 93.57 | 93.7 | 93.4 | 50.4 |
| 2 | Single starts: forward 297, reverse 294 | 0.7253 | 72.75 | 46.8 | 98.9 | 24.1 |
| 3 | Single starts: forward 297, reverse 295 | 0.4474 | 49.18 | 0.0 | 98.9 | 0.5 |
| 4 | Single starts: forward 296, reverse 294 | 0.7255 | 72.58 | 46.8 | 98.6 | 24.2 |
| 5 | Single starts: forward 298, reverse 294 | 0.9946 | 95.93 | 93.1 | 98.7 | 47.4 |
| 6 | Call 5 plus minor-spliceosome motifs | 0.9951 | 96.15 | 93.6 | 98.7 | 47.7 |
| **7** | **Call 6 with separate GC motifs and exact GT/GC cores; selected final model** | **0.9952** | **96.27** | **93.8** | **98.7** | **47.8** |
| 8 | Call 7 with activation offset 6, threshold 9, and missing-core guards | 0.9930 | 96.40 | 94.5 | 98.3 | 48.4 |
| 9 | Call 7 with missing-core guards and weak flanking preferences | 0.9948 | 95.67 | 92.9 | 98.4 | 47.5 |
| 10 | Call 7 with missing-core guards and a penalty for losing both -1 G and +5 G | 0.9948 | 95.73 | 92.6 | 98.8 | 47.1 |

Final verification passed with both `python3 check.py` and
`python3 run.py verify_model.py`. The checker confirmed six filters of widths
8–9 and reported final file hash prefix `f6ba499c1a37`. The synthetic checks cover strong and weak
motifs, rare donors, broken cores, distant motifs, unknown bases, deterministic
construction, strand symmetry about the selected anchor, and class ordering.
These checks use constructed sequences only and do not adjust any weights.
