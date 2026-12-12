# Hand-set TATA-less promoter detector

The weights are in `weights.py`: 26 filters, nothing trained. `score = logit[promoter] - logit[no_promoter]`. Each filter's
contribution is written in "CpG-count equivalents" and is split ±½ between the two logits.

## Features
1. **CpG density (main signal).** A width-2 filter with weights C→G and bias −1 fires only on a CpG. It is mean-pooled
   over the whole window, adding +1 per CpG. A second copy covers positions 0–149 and adds +0.5 per CpG there. That
   region holds the TSS in both orientations (position 49 for plus-strand promoters, position 10 for minus-strand).
   Most TATA-less human promoters are CpG-island promoters, with about 15–30 CpGs per 300 bp. Ordinary genomic DNA is
   CpG-depleted, with about 2–4.
2. **G+C content:** +0.08 per G/C base, so non-CpG-island promoters still get some credit for being GC-rich.
3. **GpC count:** −0.15 per GpC. GpC is the control for CpG. Subtracting it moves the linear score towards the CpG
   observed/expected ratio, which separates true CpG islands from GC-rich isochores.
4. **Promoter motifs**, max-pooled over the window on both strands, with ≤1 mismatch: SP1/KLF GC box (+1.5),
   NRF1 (+2), ETS/GABPA (+1.5), NF-Y CCAAT box (+1), CREB/ATF CRE (+1.5) and YY1 (+1). An initiator (YYANWYY) adds
   +0.7 when it sits at the expected TSS position: start ~47 on the forward strand, or reverse-complemented near
   position 6.
5. **Negative evidence.**
   - **Alu repeats** (−3 each): four 31-bp Alu consensus segments from both monomers, on both strands. Their CpG sites
     are written as YR so that CpG→TpG/CpA decay doesn't hide them. Up to 8 mismatches are allowed, and the output is
     1 at about 4 mismatches. Alus are the most common GC- and CpG-rich non-promoter sequence.
   - **Poly-A/T runs** (−1).

The offset is −17. With it, score 0 falls between background or GC-rich isochore windows and non-CpG-island promoters.

## Sanity checks (synthetic inputs only, via `run.py mytest.py`)
Average scores by kind of input:

| Synthetic input | Mean score |
|---|---|
| Background at 40% GC with depleted CpG | ≈ −5 |
| GC-rich isochore | ≈ 0 |
| Weakly GC-rich, partly CpG-depleted "non-CGI promoter" | ≈ +2 |
| Partial CpG island | ≈ +19 |
| CpG island | ≈ +33 |
| Diverged, CpG-decayed Alu windows | about −10 to −13 |

`check.py` passes. Uniform random input (50% GC, no CpG depletion) looks like a CpG island, so it is scored as a promoter.

## Why I expect it to work, and its limits
CpG-island status alone is known to separate most TATA-less promoters from random genomic windows. The motifs, the TSS
positions and the Alu penalty should each add a little. I expect a high AUROC, roughly 0.85–0.9. I have no real data, so
I can't measure it.

Errors will come mostly from:
- **Missed positives:** non-CpG-island promoters, which are AT-rich and tissue-specific (roughly a quarter to a third of
  the positives).
- **False positives:** non-promoter CpG islands such as intragenic or orphan islands and young Alus.

Accuracy also depends on the offset, which I set by hand.
