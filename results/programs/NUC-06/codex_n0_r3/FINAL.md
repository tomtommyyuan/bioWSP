# Hand-written enhancer detector

`weights.py` supplies the requested deterministic NumPy `build(features,
classes)` function. Its 61 filters have widths from 1 to 15 bp. Every motif,
threshold, coefficient, and intercept is specified by hand; there is no
training, parameter fitting, external database, or access to real sequences.

Four filters measure whole-window and central GC content and CpG abundance.
Accessible human regulatory regions are often enriched in these features,
although neither feature is specific to enhancers. Central GC receives more
weight, with a modest central CpG bonus.

Another 51 filters recognize transcription-factor consensus sites, including
AP-1, ETS, GATA, RUNX, TEAD, bHLH, FOX, SOX, POU, nuclear receptors, and
signal-responsive factors. AT-rich motifs provide evidence for enhancer
classes that GC content alone would miss. Both orientations are included,
and palindromic filters are included only once. Motif pooling spans the
central 320 bp. Short sites generally contribute soft counts; many longer or
low-complexity-prone sites use maximum pooling. Degenerate consensus positions
carry less weight, and small mismatch budgets allow partial matches without
letting unspecified spacer positions create evidence.

Six filters apply modest penalties for a conserved Alu segment and long
A/T or C/G homopolymers. These help limit incidental motif evidence in repeats;
they do not exclude repeat-derived enhancers. The final score is a fixed linear
combination of all features. The intercept is an uncalibrated prior and does
not affect AUROC. Class order is respected, and the enhancer score is invariant
to reverse complementation.

The expected benefit comes from combining broad sequence composition with
binding-site evidence across multiple tissue types. Important limitations are
the lack of cell-type context, chromatin measurements, learned motif affinities,
and nonlinear interactions between sites. Center weighting assumes that the
annotated element tends to occupy the central portion of its window. Consensus
motifs also occur outside enhancers, and repeats can have regulatory functions.
No real-data AUROC, accuracy, or calibration estimate is available.

Validation uses only the permitted checker and synthetic correctness tests:

```
python3 check.py
python3 run.py verify.py
```

`verify.py` checks deterministic construction, reverse-complement symmetry,
class-order handling, finite outputs, unknown bases, GC/CpG counting, and an
exact AP-1 match. Synthetic outputs are not used to fit or select weights.
Both commands passed. The independent correctness checks covered 24 synthetic
inputs. The supplied checker's uniformly random inputs were all classified as
enhancers; those inputs do not reproduce human genomic composition or CpG
depletion, and this result is not an estimate of real-data performance.
