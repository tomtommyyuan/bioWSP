# Hand-written TATA promoter detector

`weights.py` implements `build(features, classes)` using NumPy and 36 fixed
convolutional filters. It does not read files, access the network, launch
processes, train, or fit parameters.

The main evidence is a hand-specified log-odds motif approximating TBP's
TATAWAWR preference. Nested pooling windows favor TATA starts near positions
18–20 on the plus strand, while retaining weaker evidence at nearby positions.
Every promoter motif has a reverse-complement counterpart positioned by
reflecting the annotated 60-base promoter region. Thus the minus-strand model
uses the TSS at position 10, with the corresponding eight-base TATA motif
starting near positions 32–34. It does not reverse the entire 300-base window.

A shorter TATA core tolerates variation at the motif's final bases. Sparse
32-base filters add a small bonus when a TATA box has a compatible initiation
sequence at an appropriate distance. Weak initiator, GC-fraction, and CpG
features supply supporting evidence. Small penalties reduce evidence from
long A/T repeats and a high density of TATA-like words outside the expected
promoter region. Sequence composition is only a proxy for promoter context;
the model has no chromatin measurements.

All motif probabilities, thresholds, positional intervals, coefficients, and
the decision intercept were chosen by hand, before validation. The score is
the promoter logit minus the no-promoter logit. Its intercept is heuristic and
does not affect AUROC.

The expected advantage is the conjunction of a recognizable TATA sequence
and the benchmark's unusually informative promoter coordinates. Generic
genomic AT-rich words should receive less evidence when misplaced. Real
promoters with unusual motifs or spacing can still be missed, and a suitable
chance motif can still produce a false positive. No real benchmark examples
or scoring feedback were used; hidden-test performance is unknown.

Validation commands:

- `python3 check.py`
- `python3 run.py verify_model.py`

Both commands passed. The provided checker accepted all 36 filters, with
widths from 1 to 32. No weights were changed after validation.

The custom checks cover dimensions and pooling bounds, deterministic output,
reflection of the promoter region, the expected positional response, finite
outputs on edge cases, and class ordering. They do not optimize weights or
estimate predictive performance.
