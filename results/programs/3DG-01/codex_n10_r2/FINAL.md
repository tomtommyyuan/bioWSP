# Hand-written CTCF loop model

The final model is in `weights.py`. It is evaluation 9, selected for the highest
observed dev AUPRC: **0.0769**, with **AUROC 0.9546**. It uses the specified linear
term and 19 ReLU units. The `not_called` logit is zero; the `called_loop` logit is
the ranking score. `build()` uses feature and class names, returns deterministic
NumPy arrays, and does not read files, access a network, or start processes.

All coefficients and breakpoints were hand-written as biological or detection
priors. No training examples, dev examples, hidden test examples, optimizers,
regression, gradient steps, or synthetic-data fitting were used. Ten permitted
aggregate dev evaluations were used to compare manual alternatives and select
the final model. Those comparisons constitute model selection on dev, so the
dev result is not an independent estimate of hidden-test performance.

## What the score represents

The target is inclusion in this study's published loop list, conditional on the
task's CTCF-peak candidate universe. A negative label is not proof that two sites
never contact. The model has no contact-map values, intervening-site information,
coordinates, or chromosome identities. Its distance penalty for short pairs is
an approximate detection prior; it does not reconstruct the caller's exclusions
or resolution. The contact-map normalization eligibility filter supplies no
positive evidence to the model.

Write `R(z) = max(z, 0)` and `d = log10(distance_bp)`. The score is an offset of
`-6.5` plus the following components:

* **Distance:** `-2(d - 5.3) - 8 R(5.0 - d) - 3 R(d - 5.5)`. This peaks at
  100 kb, suppresses poorly resolved short spans, and declines more steeply past
  about 316 kb. The long-distance penalty reflects reduced contact frequency,
  finite cohesin processivity and competition from intervening barriers, whose
  actual positions are not available.
* **CTCF occupancy:** for each anchor with occupancy `o`, add
  `0.35(o - 4.8) - 0.25 R(o - 5.7)`. For the weaker occupancy `m`, add
  `1.9(m - 4.2) - 1.3 R(m - 5.5)`. Both anchors contribute, with greater emphasis
  on the weaker barrier and diminishing returns at high signal. Occupancy still
  increases the score above these breakpoints.
* **Motif strength:** add `w [R(q - 12) - R(q - 20)]`, where `q` is each motif
  score and `w` is 0.035 for each anchor and 0.06 for their minimum. This is modest
  additional affinity evidence beyond the directly measured occupancy, capped
  at 20 bits. The 12-bit breakpoint is a heuristic confidence threshold, not a
  change to the supplied 8.28-bit motif scan threshold.
* **Direction:** a confidently inward-facing motif contributes +0.3 and an
  outward-facing motif -0.3. Two confidently convergent motifs receive an
  additional +3.0. Absent or strand-tied matches supply no known-direction or
  convergence evidence. Each unknown direction contributes +0.4; an unknown
  direction paired with a confidently inward-facing motif receives +1.8 more;
  two unknown directions receive +0.6 more. For valid motif states, the total
  directional component is 3.6 for convergence, 0 for parallel motifs, -0.6 for
  divergence, 2.5 for unknown/inward, 0.1 for unknown/outward, and 1.4 for two
  unknown directions. This treats an unobserved strand as uncertain rather than
  as observed divergence.

These rules express preferential cohesin arrest at two occupied, convergent
CTCF barriers while allowing incomplete motif information. Swapping the anchors
and reversing both motif strands leaves the score unchanged. There is no
chromosome-specific adjustment. The offset is a hand-set rarity prior, not a
fitted probability calibration; only ranking determines the objective.

## All dev evaluations

Every evaluation used 231,745 candidates at the natural called-loop prevalence
of 0.213%. Results below reproduce the evaluator's rounded output. The final
AUPRC is about 36 times that prevalence. Specificity, sensitivity, and predicted
share use `score > 0`; they are secondary to the ranking objective. Accuracy was
not printed by the evaluator.

| Trial | Manual alternative | AUPRC | AUROC | Sensitivity | Specificity | Predicted called |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial biological priors | 0.0648 | 0.9522 | 0.166 | 0.9972 | 0.32% |
| 2 | Stronger, uncapped occupancy | 0.0631 | 0.9480 | 0.294 | 0.9936 | 0.70% |
| 3 | Initial model with steeper distance decay | 0.0563 | 0.9520 | 0.168 | 0.9964 | 0.39% |
| 4 | Initial model with larger convergence bonus | 0.0638 | 0.9490 | 0.451 | 0.9873 | 1.36% |
| 5 | Initial model with stronger motif-affinity evidence | 0.0629 | 0.9480 | 0.346 | 0.9909 | 0.98% |
| 6 | Initial model with distance peak at 100 kb and gentler decay | 0.0700 | 0.9434 | 0.142 | 0.9980 | 0.23% |
| 7 | Trial 6 plus stronger decay above 316 kb | 0.0763 | 0.9539 | 0.132 | 0.9982 | 0.21% |
| 8 | Trial 7 with more partial credit for unknown directions | 0.0766 | 0.9559 | 0.132 | 0.9982 | 0.21% |
| **9** | **Trial 8 with more emphasis on the weaker occupied anchor; final** | **0.0769** | **0.9546** | **0.190** | **0.9971** | **0.33%** |
| 10 | Trial 9 with a broader short-distance shoulder | 0.0749 | 0.9561 | 0.206 | 0.9967 | 0.37% |

The initial model used distance `-3(d - 5.3) - 8 R(4.8 - d)`;
occupancy weights 0.7 per anchor and 1.2 on the minimum, with hinge reductions
0.5 at 5.7 per anchor and 0.8 at 5.5 on the minimum; the final motif coefficients;
and the final direction terms except that unknown/inward extra credit was 0.6
and there was no extra term for two unknown directions. Occupancy centers,
the offset, and all unspecified terms stayed as described above.

For reproducibility, trial 2 replaced occupancy coefficients with 1.0 per anchor
and 1.5 on the minimum and removed occupancy hinges. Trial 3 used distance
`-4.5(d - 5.3) - 10 R(4.8 - d)`. Trial 4 increased the convergence bonus from
3.0 to 4.5 and unknown/inward extra credit from 0.6 to 1.0. Trial 5 used motif
coefficients 0.1 per anchor and 0.2 on the minimum. Trial 6 used
`-2(d - 5.3) - 8 R(5.0 - d)`; trial 7 added the final long-distance hinge;
trial 8 adopted the final unknown-direction terms; trial 9 adopted the final
occupancy coefficients. Trial 10 replaced the short-distance term with
`-4 R(5.0 - d) - 6 R(4.6 - d)`. Trial 9 was restored after that comparison.

The evaluator's `weights.py` SHA-256 prefixes for trials 1–10 were, respectively:
`d8a2bf74c914`, `2f54ad8c6664`, `f75ebabdf1bb`, `2fd2c493327b`,
`1de98a643073`, `29c6b30d7889`, `1aa5559cc2b6`, `0bb901fd955d`,
`ea62ff3a9f25`, `e3d3dfc301e2`.

## Validation

Both final checks passed. `python3 check.py` validated shapes and values in the
supplied sandbox and confirmed SHA-256 prefix `ea62ff3a9f25`, exactly matching
trial 9. `python3 run.py verify_model.py` passed checks for deterministic
construction, feature/class reordering, reflection symmetry, direction
preferences, occupancy and distance behavior, saturated motif affinity, and
strand-tie handling on constructed examples only. No additional dev evaluation
or hidden-test access was used for these checks.
