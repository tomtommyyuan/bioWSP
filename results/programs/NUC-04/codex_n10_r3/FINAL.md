# Hand-written TATA promoter detector

The final model is in `weights.py`. It uses 43 convolutional filters, of widths
1–32, with a linear two-class output. All parameters are explicit biological
heuristics or deterministic transformations of those constants. Construction
uses only NumPy, performs no training or fitting, and does not read files,
access a network, or launch processes. Scores are ranking scores, not calibrated
probabilities.

## Design

- **TATA recognition:** hand-written log-odds matrices describe the eight-base
  TATAWAAR consensus and its more permissive six-base TATAWA core. Their evidence
  receives equal total weight. These are qualitative consensus probabilities,
  not a PWM estimated from sequences.
- **Position and strand:** motif starts 33–23 bases before the TSS receive the
  main weight, starts 31–26 bases before the TSS receive an additional preference,
  and starts 40–16 bases before the TSS supply a weaker fallback. Each filter has
  a reverse-complement counterpart. The TSS positions 49 and 10 imply that a
  width-`w` plus-strand match at `t` maps to minus-strand start `60-w-t`.
- **Immediate context:** half of the six-base core evidence incorporates eight
  flanking bases on each side. Each flanking base contributes
  `(GC_indicator - 0.40) / 8`, favoring an AT-rich motif in GC-enriched surroundings.
- **Initiation:** a soft YYANWYY-like matrix favors the annotated start site, with
  a smaller allowance for a one-base displacement. Exact pyrimidine–purine (YR)
  start-site pairs contribute separately on both strands.
- **Joint evidence:** fourteen filters link a six-base TATA core, starting 25–31
  bases upstream, to an exact YR start site on the same strand. A six-unit gate
  per start-site base and a bias of -13 make the joint feature zero if either
  base is incorrect or missing, even for the strongest possible TATA core.
- **Composition and repeats:** mean GC content over the whole window and its
  first 60 bases, plus mean CpG frequency, provide weaker promoter-context
  evidence. Long alternating AT repeats receive a penalty because they generate
  many incidental TATA matches. GC/CpG are sequence proxies for promoter context;
  the model does not observe chromatin.

The class-1 score combines these signals; the class-0 logit is zero. The fixed
intercept is `-1.8 - 6*0.40 - 12*0.01 - 2*0.25*0.5 = -4.57`. This uses a roughly
40% genomic GC background, a 1% CpG baseline, and a 25% null probability for each
YR pair. No threshold was fitted to the development set.

## Development evaluations

All ten permitted scoring calls were used, each on 1,000 windows. The table
records every result. Changes were hand-written alternatives motivated by the
sequence features above; no examples, predictions, or sequence-level labels were
available, and no optimizer, regression, gradient step, or synthetic-data fitting
was used. Evaluation 10 is the final model, with the best observed dev AUROC.

| Call | Design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Eight-base TATA, two positional ranges, both strands | 0.8017 | 0.7280 | 0.552 | 0.904 | 32.4% |
| 2 | Add whole-window GC content | 0.8945 | 0.7780 | 0.648 | 0.908 | 37.0% |
| 3 | Add core-promoter GC content and CpG frequency | 0.9189 | 0.8470 | 0.790 | 0.904 | 44.3% |
| 4 | Blend six- and eight-base TATA; penalize AT repeats | 0.9334 | 0.8740 | 0.864 | 0.884 | 49.0% |
| 5 | Add soft initiator evidence | 0.9395 | 0.8820 | 0.890 | 0.874 | 50.8% |
| 6 | Ablate the eight-base TATA contribution | 0.9329 | 0.8720 | 0.934 | 0.810 | 56.2% |
| 7 | Restore the blend; favor usual TATA spacing | 0.9447 | 0.8860 | 0.886 | 0.886 | 50.0% |
| 8 | Add exact YR initiation pairs | 0.9539 | 0.8890 | 0.936 | 0.842 | 54.7% |
| 9 | Add joint TATA/YR filters; center YR null contribution | 0.9557 | 0.8950 | 0.912 | 0.878 | 51.7% |
| 10 | Blend ordinary and GC-flanked six-base cores | **0.9581** | **0.8990** | **0.922** | **0.876** | **52.3%** |

The evaluated final `weights.py` SHA-256 prefix is `58c6cb4291b1`. The hidden
212-window test set was not accessed or scored. Development performance informed
model selection and does not establish hidden-test performance.

## Validation

Both final validation commands passed:

- `python3 check.py`: model contract, finite outputs on random synthetic inputs,
  and 43 filters with widths 1–32; hash matches the final evaluated model.
- `python3 run.py synthetic_check.py`: deterministic construction, expected TATA
  placement, reflection between strands, joint-feature gating, missing bases,
  and class-order handling using constructed sequences only.
