The model uses 62 hand-written convolutional filters. Every parameter is a
fixed constant or a deterministic expansion of a sequence motif; no weights
were trained or fitted. `build()` uses only NumPy and does not read files,
access the network, or start processes.

Its main signal is CpG enrichment together with GC content. Mean-pooled exact
CpG matches measure dinucleotide density across the whole window and within
the first 96 bases. GpC density acts as a composition-matched counterweight,
and 32-base filters add soft measures of local GC enrichment and depletion.
These features favor the extended, relatively CpG-rich sequence characteristic
of many human TATA-less promoters.

Smaller contributions come from SP1, KLF, ETS, NRF1, E2F, NF-Y, YY1, CREB,
and USF motif matches in the first 144 bases. Binding motifs are searched in
both orientations. Initiator features separately use the specified plus-strand
TSS at position 49 and minus-strand TSS at position 10; their coordinates are
mapped to the forward-strand input. TATA-like motifs at the corresponding
upstream positions receive a small penalty.

Long matches to conserved Alu fragments receive modest penalties. Additional
mean-pooled filters penalize long homopolymers and simple tandem repeats,
especially CpG-rich repeats that could otherwise dominate the CpG score.

The promoter logit is the weighted sum of these features minus 4.6; the
non-promoter logit is zero. The intercept is a hand-chosen decision threshold,
not a calibrated probability estimate, and does not affect AUROC. The main
limitations are CpG-poor promoters and non-promoter CpG islands. No hidden-set
performance is known, and sequence features cannot directly observe chromatin.

Validation passed: `python3 check.py` confirmed 62 filters with widths 1–32
and valid model outputs. `python3 run.py validate_model.py` checked deterministic
construction, initiator coordinates for both strands, reverse-complement
symmetry of whole-window features and repeat penalties, and finite outputs on
constructed sequences. These checks were not used to fit or tune parameters.
