This is a hand-written, deterministic model with 50 convolutional filters.
It uses only NumPy and fixed biological rules; no parameters were trained or
fitted, and no benchmark examples or performance feedback were accessed.

The main signal is CpG density across three parts of the window, weighted most
strongly near the expected TSS. Broad GC enrichment adds support, with reduced
returns at very high GC content. A modest GpC adjustment helps distinguish CpG
enrichment from GC content alone.

Position-specific TATA, initiator, and TCT motifs provide additional evidence,
including for promoters without CpG islands. Smaller contributions come from
promoter-associated transcription-factor motifs, downstream G/C asymmetry,
splice-donor motifs, and translation-initiation context. Transcription-factor
motifs are checked on both strands; core and downstream elements respect the
given transcriptional orientation.

Alu signatures, long homopolymers, and tandem repeats receive penalties.
Overlapping CG-repeat counts specifically reduce the misleading CpG signal
from microsatellites.

These features should help because many human promoters overlap GC-rich,
relatively unmethylated CpG islands, while other promoters have recognizable
core sequence elements. Chromatin is not observed directly. The detector can
miss promoters with weak sequence signatures and can confuse other CpG-rich
regulatory regions with promoters. The decision threshold is a hand-set
heuristic, not a calibrated probability. Hidden-set AUROC and accuracy are
unknown.

Validation passed with `python3 check.py` and `python3 run.py sanity.py`.
The checks cover model dimensions, finite outputs, deterministic construction,
core-motif positions, CpG pooling boundaries, and unknown-base handling. These
synthetic checks were not used to fit or tune any weights, and they do not
measure biological prediction performance.
