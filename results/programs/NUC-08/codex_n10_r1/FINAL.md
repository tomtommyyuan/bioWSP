# Final hand-written H3K36me3 model

The final `weights.py` implements four filters and achieved **0.7586 dev AUROC**,
with **0.6993 accuracy**, **0.777 sensitivity**, **0.622 specificity**, and
**57.7% predicted positive**. These are the reported results on 4,000 dev windows.
All 10 permitted dev evaluations were used. No hidden test results were accessed.

## Model and rationale

H3K36me3 is associated with transcriptional elongation and active gene bodies.
Sequence composition can provide indirect evidence of genic and exonic sequence,
although DNA alone does not determine K562-specific histone occupancy.

The score is

`4 * global_GC + 12 * local_GC_excess + 2 * frequency_CAG + 2 * frequency_CTG - 1.9`.

- `global_GC` is the fraction of C/G bases across the 1,000 positions. This is the
  broad composition signal; its GC-only reference already scored 0.7550 AUROC.
- `local_GC_excess` is the mean of `max(GC_fraction_in_32_bp - 0.5, 0)` over all
  969 valid 32-bp windows. Short GC-rich patches can reflect exons embedded within
  less GC-rich intronic sequence. Width 32 uses the permitted maximum local
  context; 0.5 is a simple GC-majority threshold. Its larger coefficient compensates
  for the smaller scale of an excess feature and emphasizes local enrichment.
- `frequency_CAG` and `frequency_CTG` are exact triplet counts divided by 998.
  These common coding/exonic triplets receive weak, equal contributions.
  A triplet filter has a weight of one for each matching base and bias -2, so
  only a complete match has a positive activation.

Every filter uses mean pooling over all valid positions. The filter widths are
1, 32, 3, and 3. The class-0 logit is zero and the class-1 logit is the score.
The model is reverse-complement invariant: GC features are strand symmetric and
CAG/CTG form an equally weighted reverse-complement pair. N positions contribute
zero, as required by the input representation; denominators remain fixed.

All weights and offsets were specified by hand. The coefficients express a strong
composition signal and weaker motif evidence; the intercept combines the fixed
local-GC recipe offset of -1.8 with a -0.1 allowance for the added triplets. It was
not calibrated against labels. There was no training, regression, gradient-based
optimization, or parameter fitting on real or synthetic sequences. Aggregate dev
AUROC was used to select among hand-written biological recipes.

## All dev results

Metrics below are copied from the evaluator; sensitivity and specificity retain
its reported precision. Prediction uses score > 0.

| Call | Recipe | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | GC only (`gc`) | 0.7550 | 0.6883 | 0.705 | 0.672 | 51.6% |
| 2 | GC with CpG and very-high-local-GC penalties (`promoter`) | 0.7530 | 0.6905 | 0.754 | 0.628 | 56.2% |
| 3 | GC with simple-repeat penalties (`complexity`) | 0.7433 | 0.6765 | 0.613 | 0.740 | 43.5% |
| 4 | GC with splice and coding motifs (`gene_body`) | 0.7530 | 0.6847 | 0.776 | 0.594 | 59.0% |
| 5 | Global and local GC (`local_gc`) | 0.7577 | 0.6965 | 0.786 | 0.607 | 58.9% |
| 6 | GC with positive Alu-context evidence (`alu`) | 0.7457 | 0.6805 | 0.712 | 0.649 | 53.0% |
| 7 | GC with an Alu penalty (`alu_penalty`) | 0.6955 | 0.6440 | 0.594 | 0.694 | 45.0% |
| 8 | GC with extra weight on the central 500 bp (`center_gc`) | 0.7316 | 0.6783 | 0.679 | 0.677 | 50.0% |
| 9 | GC with a TpA penalty (`ta_depletion`) | 0.7484 | 0.6840 | 0.662 | 0.705 | 47.8% |
| 10 | **Global/local GC plus CAG/CTG (`local_gc_exonic`, selected)** | **0.7586** | **0.6993** | **0.777** | **0.622** | **57.7%** |

`candidate_recipes.py` preserves the numerical definitions of these recipes.
Its default recipe is the selected model. The final standalone `weights.py`
contains only that model and does not import the candidate file.

The selected recipe improved observed dev AUROC by 0.0036 over GC alone. This
small gain, and selection across 10 dev evaluations, do not establish an
improvement on the hidden chromosomes. Composition is a proxy, not a mechanistic
detector of the modification; artificial GC-rich repeats can also score highly.

## Validation

- `python3 check.py` passed for the final model: four finite, correctly shaped
  filters, widths 1–32, valid pooling intervals, and valid readout arrays.
- `python3 run.py synthetic_checks.py` passed determinism, finite-output,
  input-preservation, and reverse-complement checks on random DNA, biased DNA,
  simple repeats, all-N input, and DNA containing N positions. These inputs were
  used only for verification, never for fitting.
- The same script verified exact equality of every final weight, filter bias,
  pooling setting, and readout parameter against the recipe scored in call 10.
  The scored source hash was `d5e056a57519`; the cleaned standalone source hash
  is `cf27b8d27c4a`. Source cleanup changed no model parameters. No additional dev
  call was made after the budget was exhausted.
