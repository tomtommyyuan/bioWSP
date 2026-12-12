The final model is in `weights.py`. Its best observed dev AUPRC is **0.4458**,
with AUROC **0.7020**, sensitivity **0.4641**, and specificity **0.8178**.
These are the results of evaluation 10 on 3,965 windows. All 10 permitted
dev evaluations were used. The final weights file is unchanged from that
evaluation; its reported SHA-256 prefix is `0912ded13e8a`.

The deterministic `build(features, classes)` function returns 49 convolutional
filters, with widths from 1 to 24, a `(2, 49)` output matrix, and a two-element
bias. It uses only NumPy and hand-written constants. It does not read files,
start processes, access the network, train, or load any fitted parameters.
All scans follow the supplied transcript orientation and cover every valid
start for their filter width.

The model uses these sequence signals:

| Signal | Filters | Construction and purpose |
| --- | ---: | --- |
| Exact GCAUG and UGCAUG | 4 | Presence and occurrence counts capture the established RBFOX recognition core and its preferred upstream U. Presence coefficients are 1.6 and 1.4; each occurrence additionally contributes 0.35 and 0.25, respectively. |
| Near-canonical UGCAUG | 2 | Max and count-like mean pooling give weaker credit to imperfect sites. Matching bases contribute zero; substitution penalties are 0.5, 1.25, 1.25, 1.25, 1.0, and 1.25, with activation bias 1.5. Max and per-activation count coefficients are 0.6 and 0.04. The upstream U is less constrained than the core. |
| GUGUG and GGG | 4 | Weak presence/count signals represent possible recruitment through G/U-rich and G-rich sites recognized by RBFOX-associated proteins such as hnRNP M and H/F. Max coefficients are 0.35 and 0.20; occurrence coefficients are 0.08 and 0.025. |
| G/U-rich tract | 2 | A twelve-base filter assigns A/C −0.5, G 1, and U 0.5 per position, with bias −8. Max and mean coefficients of 0.15 and 0.30 recognize sufficiently G-rich tracts without requiring an exact repeat. All-U sequence alone gives no activation. |
| G versus C background | 1 | A weak mean feature contributes half the difference between whole-window G and C fractions after its constant offset is removed. This is a heuristic for G-rich context, not a measurement of RNA structure. |
| A/U-rich motif flanks | 2 | Exact GCAUG or UGCAUG gates a reward for A/U-rich sequence in six bases on either side. Each flanking A contributes 0.05 and U 0.10; coefficients are 0.6 and 0.4. A core mismatch incurs −2, exceeding the maximum possible flank reward of 1.2. This is a local accessibility proxy. |
| Nearby GCAUG and GGG | 34 | Exact motif pairs in either order, separated by 0–16 bases, each receive a small 0.1 bonus. Both anchors must match. These encode a hypothesis of cooperative recruitment near direct binding sites. |

Exact-match filters activate at one for a complete match and zero otherwise.
For exact occurrence counts and near-canonical count-like features, the mean
pool's output coefficient includes the number of valid starts. The tract
and composition mean features retain their averaging interpretation.

The `not_enriched` score is zero. The `bound` score sums the filter evidence
and adds `-log(4) - 0.5`: the first term expresses the supplied 20% class prior,
and the second centres the composition feature. This fixed offset does not
affect ranking. Scores are heuristic and are not calibrated probabilities;
the reported sensitivity and specificity use the evaluator's score threshold.

The strongest biological basis is direct recognition of (U)GCAUG. Multiple
sites, relaxed recognition, and nearby cofactor motifs extend that signal.
The context and cooperation terms are hypotheses with manually chosen scales,
not measured binding energies. They improved this dev set, but their transfer
to HepG2 and unseen genes has not been measured. The model cannot infer actual
RNA folding or protein abundance from these filters.

Dev feedback was used to select among manually specified biological designs.
There was no optimization, regression, fitting on synthetic inputs, or access
to real sequences or labels. The complete observed results follow; the
highest reported AUPRC determined the final selection.

| Call | Design | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Exact core/canonical presence and counts | 0.3610 | 0.6429 | 0.4224 | 0.8408 |
| 2 | Call 1 plus broad symmetric central-position bonuses | 0.3605 | 0.6417 | 0.4224 | 0.8408 |
| 3 | Call 1 plus weak near-canonical recognition | 0.3942 | 0.6490 | 0.4224 | 0.8408 |
| 4 | Call 3 plus broad A/U-rich context | 0.4031 | 0.6311 | 0.4224 | 0.8408 |
| 5 | Call 4 plus GUGUG/GGG presence and counts | 0.4314 | 0.6755 | 0.4313 | 0.8351 |
| 6 | Call 5 with A/U context restricted to exact-motif flanks | 0.4355 | 0.6928 | 0.4338 | 0.8345 |
| 7 | Call 6 plus degenerate G/U-rich tracts | 0.4395 | 0.6986 | 0.4527 | 0.8253 |
| 8 | Call 7 plus weak G-over-C background | 0.4423 | 0.7014 | 0.4641 | 0.8178 |
| 9 | Call 8 plus weak core variants without the upstream U requirement | 0.4421 | 0.7012 | 0.4943 | 0.8026 |
| 10 | Call 8 plus nearby GCAUG/GGG pairs; final model | **0.4458** | **0.7020** | **0.4641** | **0.8178** |

The central-position bonus did not improve AUPRC and was removed. Restricting
A/U context to motif flanks improved both AUPRC and AUROC over broad context.
The additional relaxed pentamer in call 9 did not improve AUPRC and was also
removed. These adaptive comparisons make dev performance a selection result,
not an independent estimate of hidden-test performance.

Validation passed with `python3 check.py`, including sandbox construction,
shape/value checks, and scoring random synthetic inputs. The additional
`python3 run.py verify_model.py` checks use only invented RNA. They passed
for deterministic builds, stronger canonical than core/one-mismatch/reverse-
complement signals, increased evidence from a second canonical site, a nearby
cofactor bonus, and detection of UGCAUG at all 96 valid positions, including
both window edges. `DEV_NOTES.md` records each evaluated file's hash prefix.
