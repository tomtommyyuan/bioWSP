# Hand-written enhancer detector

`weights.py` supplies `build(features, classes)` using only NumPy and fixed,
hand-selected constants. It performs no file access, network access, process
creation, training, or fitting.

The model uses all 64 available filters:

- **5 composition filters:** global and central GC content, local GC enrichment
  over 32 bases, and global and central CpG frequencies.
- **8 repeat filters:** bounded penalties for long homopolymers and simple
  dinucleotide repeats that can produce misleading composition or motif signals.
- **45 motif-presence filters:** approximate consensuses for 28 transcription
  factor families, including AP1, ETS, GATA, RUNX, CEBP, TEAD, FOX, SOX, POU,
  nuclear receptors, and several signal-responsive families.
- **6 motif-density filters:** small additional contributions from central AP1,
  ETS, GATA, and E-box sites.

Every nonpalindromic motif has an equally weighted reverse-complement partner.
Pooling regions are symmetric, making the total score invariant to reversing
and complementing the input. Central features cover bases 64 through 335;
motif-presence filters scan the full window.

Consensus positions receive information-based match weights: a specified base
has weight 1, a two-base ambiguity has weight 0.5, and an unconstrained position
has weight 0. A threshold and normalization give an exact site activation of 1.
Short motifs require close matches; longer motifs can contribute weakly with
one mismatch. Max pooling limits contributions from repeated occurrences of
most motifs. Mean-pooled density channels count soft matches. Unknown input
bases supply no match credit.

The rationale is that accessible human regulatory regions often combine GC/CpG
enrichment with binding sites for multiple transcription-factor families. The
family diversity also supplies signals for AT-rich enhancers. These are broad
biological priors, not evidence of measured performance on this benchmark.

The score intercept is -4, chosen by hand. It affects the zero-threshold
classification metrics but not AUROC, and is not calibrated. The model cannot
represent chromatin state, tissue context, or explicit interactions between
sites. Consensus approximations and composition biases may cause errors.

Both `python3 check.py` and `python3 run.py validate_model.py` passed. The
official checker accepted 64 filters with widths from 1 to 32. The additional
checks cover deterministic construction, legal shapes and
pooling ranges, finite outputs, reverse-complement invariance, class ordering,
and all-unknown inputs. Synthetic inputs are used only to check these
invariants; no parameters are estimated from them. No real-data performance
estimate is available.
