# Handwritten TATA promoter detector

`weights.py` provides `build(features, classes)` and returns a deterministic
NumPy convolutional model with 22 filters, widths 1–32, and two class logits.
Every parameter is a fixed constant or an arithmetic transformation of fixed
constants. The function does not read files, access a network, start processes,
or train anything.

## What the model does

The main feature is an eight-base log-odds matrix expressing the approximate
TATAWAWR consensus. Its background probabilities are A/T = 0.30 each and
C/G = 0.20 each, so AT richness by itself provides less evidence than a
position-specific match. These probabilities are handwritten biological
preferences, not estimates from data or a downloaded motif matrix.

Three nested pooling regions give the strongest support to a box starting
16–25 bases into the window, with progressively stricter thresholds for wider
searches. Each promoter feature has a reverse-complement counterpart reflected
about the first 60 bases. This maps the plus-strand TSS at 49 to the minus-strand
TSS at 10. For example, an eight-base plus-strand box starting at 18 maps to a
minus-strand box starting at 34. Reversing the entire 300-base window would not
preserve these benchmark coordinates.

Smaller contributions come from GC preferences beside the box, initiator
preferences near the expected TSS, and proximal GC/CpG content. Joint filters
couple a TATA match to an initiator at a separation of 29, 30, or 31 bases.
Composition has little weight because TATA promoters need not have CpG islands.
Weak penalties account for distal TATA matches, long alternating AT repeats,
and nearly all-AT stretches. These are sequence features; the model has no
chromatin measurements.

The promoter logit is the weighted sum of pooled activations minus 2.8; the
non-promoter logit is zero. The intercept is a fixed, uncalibrated prediction
threshold and does not affect AUROC.

## Why it should help

The positive class is explicitly selected for a TATA annotation, and its
construction places the promoter in a known part of the window. Combining
motif quality, strand-aware coordinates, and modest initiation-site evidence
should therefore distinguish many positives from incidental genomic matches.
Wider searches and nonzero probabilities for every base allow some variation
in spacing and sequence.

## Verification and limitations

- `python3 check.py` passed: 22 filters, widths 1–32, valid model outputs.
- `python3 run.py synthetic_checks.py` passed deterministic-build and qualitative
  checks for motif insertion, core disruption, downstream displacement, and
  reflection of the promoter region between strands. All tested scores were
  finite, including all-N input.
- Synthetic examples were used only to check behavior. No weights were fitted
  or revised in response to their scores.

No benchmark examples or labels were accessed, and benchmark AUROC and accuracy
are unknown. Motif frequencies, positional preferences, and the classification
threshold are approximate priors. Strong alternating AT repeats can still
produce positive scores despite the penalties, and unusual TATA annotations
or promoter architectures may receive low scores.
