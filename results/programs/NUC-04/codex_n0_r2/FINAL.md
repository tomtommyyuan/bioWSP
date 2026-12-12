The model in `weights.py` uses 28 hand-written convolutional filters. It is
deterministic and uses only NumPy and fixed constants; `build()` does not read
files, access the network, start processes, train, or fit any parameters.

The main signal is a soft, eight-base TATA-box motif. Its weights are log ratios
of coarse, manually assigned TBP base preferences to an approximate human
genomic background. Nested max-pooling intervals prefer the expected upstream
location while allowing some spacing variation. Reverse-complemented filters
have reflected pooling intervals within the first 60 bases, accounting for
the stated plus-strand TSS at 49 and minus-strand TSS at 10. A second activation
threshold adds weight to especially convincing motif matches.

Weaker filters recognize GC-enriched TATA flanks and jointly recognize a TATA
site with a pyrimidine/A initiator near the corresponding TSS. Mean-pooled
TATA evidence in the promoter region and the complete window discounts
repetitive matches. Small GC-content and CpG-frequency terms supply additional
sequence-based promoter evidence; they do not require a CpG island. No
chromatin measurements are available or assumed.

This should distinguish isolated, correctly positioned TATA sites from
incidental motif matches in genomic background. Every probability, interval,
coefficient, and decision threshold was chosen a priori from the stated
geometry and biological expectations. The zero-score threshold is heuristic.
Actual AUROC, accuracy, sensitivity, and specificity cannot be established
without the hidden data; synthetic examples do not estimate those metrics.

Validation passed:

- `python3 check.py`: the supplied checker accepted all 28 filters, with widths
  from 1 to 32, and successfully evaluated synthetic inputs.
- `python3 run.py verify_model.py`: structural, determinism, class-order, and
  synthetic checks passed. These check motif disruption, position dependence,
  strand reflection, initiator support, and repetitive/unknown inputs without
  fitting weights or searching parameter settings.

For illustration only, the constructed plus/minus promoter pair both scored
6.1733, a disrupted version scored -0.2324, a displaced motif scored -2.1413,
and a window-wide TATA repeat scored -17.7018. Model parameters were not
changed in response to these examples.
