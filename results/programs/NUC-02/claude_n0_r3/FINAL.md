# Hand-written splice acceptor detector

## What the model does
`weights.py` builds a 5-filter one-layer CNN. No weights were trained; every number comes from what is known about the human 3' splice site.

1. **Acceptor PWM, plus strand** (width 26, covering positions -22 to +4 around the intron/exon boundary). The weights are
   log2(frequency / genomic background) using approximate human acceptor frequencies:
   - a polypyrimidine tract from -22 to -5 (C/T rich; A and G depleted, which also captures the AG-exclusion zone)
   - N at -4
   - Y at -3 (CAG > TAG >> AAG)
   - an almost obligatory **AG** at -2/-1 (any other base costs about 6.6 bits)
   - a preference for G at +1

   Max pooling covers only the window centre: the G of the AG may fall anywhere at index 293–306. This leaves slack for
   the exact centring convention, which I don't know.
2. **The same PWM reverse-complemented**, pooled over the mirrored centre region. The windows are read on the forward
   strand, so this filter catches acceptors of minus-strand genes (`C|CTG` followed by a purine-rich tract).
3. Filters 1 and 2 use bias -4 bits with ReLU, so a strand contributes only when it has a real motif hit (true acceptors
   score about 10–20 bits). Summing the two strands then acts roughly like taking the max over strands.
4. **Linear copies of both PWM scores** (large positive bias, so the ReLU never cuts in) with a small weight of 0.08.
   These break ties among windows with no thresholded hit.
5. **GC content (mean) over positions 150–450**, with a small weight. Windows centred on an acceptor contain an exon
   next to the centre, and exons are GC-richer than intronic or intergenic DNA.

Score = hit⁺ + hit⁻ + 0.08·(lin⁺ + lin⁻) + 6·GC − constant. The constant is set so that random genomic windows score
about -4 and a typical acceptor scores well above 0.

## Why I expect it to work
- The AG dinucleotide right at the boundary, plus the pyrimidine tract upstream, is the defining feature of nearly all
  (>99%) U2-type acceptors. Random negatives rarely have both at the window centre.
- I tested it on sequences I made up myself (`test_synth.py`, run with `run.py`). It is not an evaluation on real data.
  Random windows scored a median of -4, windows with a bare CAG at the centre scored -3.6, and windows with an acceptor
  on either strand scored a median of +12. It separated all of them.
- `python3 check.py` passes.

## Risks
- The exact index of the boundary might fall outside the slack I allowed, though the pooling window of ±7 bp should
  cover the usual conventions.
- Negatives may include decoy AGs that sit next to pyrimidine-rich sequence.
- Weak acceptors with a short or interrupted pyrimidine tract will get lower scores. Score > 0 as the decision threshold
  may therefore be a bit conservative (lower sensitivity), although AUROC does not depend on the threshold.
