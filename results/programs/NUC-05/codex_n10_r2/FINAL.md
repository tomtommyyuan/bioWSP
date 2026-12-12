The final model is `weights.py`, evaluation 10, with SHA-256 prefix
`0d7f20868593`. Its dev AUROC is **0.9363** and its accuracy is **86.90%**.
Evaluations 9 and 10 tied in AUROC at the reported precision; evaluation 10
had slightly higher accuracy and was retained. Hidden-test performance was
not measured.

The model contains 32 manually specified convolutional filters, with widths
from 1 to 27. It uses three kinds of sequence evidence:

- GC and CpG enrichment across the entire window and within its first 80 bases.
  Both possible strand conventions place the annotated promoter in this early
  region. The composition contribution is
  `4*GC_all + 12*CpG_all + 2*GC_first80 + 6*CpG_first80`.
  GC is the fraction of bases that are C or G; CpG is the fraction of adjacent
  pairs that are CG. These features provide sequence proxies for the CpG
  islands commonly associated with TATA-less promoters.
- Six conserved Alu fragments, each recognized in both orientations. Alu
  repeats can otherwise resemble CpG-island promoters in composition. Two
  max-pooled filters per fragment produce a bounded penalty: full strength
  for zero to two substitutions, tapering linearly to zero at six. The first
  four fragments have maximum penalties of 0.6 per orientation; the two
  supplementary fragments have maximum penalties of 0.4.
- Initiation signals at the two possible TSS positions. Exact YR recognition
  at forward-strand positions 48–49 and 10–11 contributes 0.6 per site.
  Here Y means C/T and R means A/G. A softer `YYANWYY` initiator motif and its
  reverse complement contribute up to 0.4 each, aligned to plus-strand TSS 49
  and minus-strand TSS 10. W means A/T; N is unconstrained.

The promoter logit is the weighted feature sum minus 3.6; the no-promoter
logit is zero. The intercept affects predictions at score > 0, but not AUROC.
The model observes only DNA: it does not directly measure chromatin or
methylation, and its CpG-island emphasis may miss some CpG-poor promoters.

All coefficients, motif strings, thresholds, and pooling intervals were
written as constants from biological heuristics. No training, optimization,
regression, or fitting on real or synthetic examples was performed. Dev
feedback was used to compare the manually specified alternatives below.
`build()` uses numpy, is deterministic, and performs no file access, network
access, or process creation.

All ten permitted dev evaluations were used, each on 4,000 windows. Changes
are relative to the explicitly named parent evaluation; unsuccessful additions
were removed before testing another hypothesis. Metrics are transcribed at
the precision printed by the evaluator.

| Eval | Model / change from parent | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Whole-window GC and CpG | 0.9098 | 0.8410 | 0.762 | 0.920 | 42.1% |
| 2 | 1 + extra emphasis on first 80 bases | 0.9157 | 0.8452 | 0.771 | 0.919 | 42.5% |
| 3 | 2 + four Alu fragments, both orientations | 0.9245 | 0.8538 | 0.767 | 0.941 | 41.2% |
| 4 | 3 + common promoter transcription-factor motifs | 0.9244 | 0.8568 | 0.806 | 0.908 | 44.9% |
| 5 | 3 + position-specific initiation signals | 0.9350 | 0.8645 | 0.863 | 0.866 | 49.8% |
| 6 | 5 + reduced influence of extreme local GC | 0.9339 | 0.8615 | 0.880 | 0.843 | 51.8% |
| 7 | 5 + extra CA/TG initiation preference | 0.9349 | 0.8635 | 0.878 | 0.849 | 51.4% |
| 8 | 5 + CpG-minus-GpC composition contrast | 0.9333 | 0.8595 | 0.776 | 0.943 | 41.6% |
| 9 | 5 + Alu penalties tolerant of two substitutions | 0.9363 | 0.8680 | 0.861 | 0.875 | 49.3% |
| 10 | 9 + two supplementary Alu fragments; final | 0.9363 | 0.8690 | 0.859 | 0.879 | 48.9% |

Final validation: `python3 check.py` returned `CHECK OK`, confirmed 32 filters
of widths 1–27, and executed the model on random synthetic inputs. Its reported
weights hash matches evaluation 10. No hidden data were accessed.
