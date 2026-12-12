# CTCF occupancy in PC-3: hand-written model

`score = -1.5 + DNase terms + 0.2 * sum_h relu(PWM_h(x) - 5 bits)`

## Accessibility (linear part, W0)
All weights are on the `occupied` logit:
- `dnase_motif` +1.2 and `dnase_100bp` +0.8 per log2 unit. CTCF-bound sites sit in sharp DNase-hypersensitive
  sites, so local signal is the strongest single predictor.
- `dnase_1kb` +0.3. Broad accessibility, e.g. at a promoter, is less specific to CTCF than the local signal.
- `dnase_peak` +1.5, which rewards being called in a peak beyond what the raw signal says.
- `dnase_peak_distance` −0.45 per log10 bp. Sites near open chromatin are more often bound than sites deep in
  closed regions.

## Motif strength (hidden layer, H = 12)
- I wrote out a CTCF position frequency matrix from memory of JASPAR MA0139.1 (19 bp, consensus
  TGGCCACCAGGGGGCGCTA). I turned it into log2-odds against a uniform background, with a pseudocount of 0.8.
- I don't know for sure which orientation the HOCOMOCO 20-bp model uses, or how it lines up with JASPAR. So each
  hidden unit scores one placement: forward or reverse complement, shifted −2 to +3. Each unit is
  `relu(score − 5 bits)`.
- `run.py analyze.py` computed these numbers on made-up sequences, not real data:
  - Under the uniform background, the p < 1e-4 cutoff for my matrix is about 8.4 bits.
  - A consensus site placed in one alignment scores +21 (above the 5-bit threshold) in that alignment's unit and
    stays below zero in all the others.
  - In random sequence, only about 0.02% of units fire.
- So the sum works like taking the best-scoring placement. For real sites, only the matching placement should
  fire, and its output grows linearly with motif strength.
- The weight is 0.2 logit per bit, a spread of about 3 logits across the range of real sites. Stronger CTCF matches
  are bound much more often, but less decisively than accessibility predicts.

## Why I expect it to work
CTCF occupancy across cell types is driven mainly by two things: motif strength and local chromatin accessibility,
which falls off as DNA methylation rises. Both enter the model with the expected sign and plausible sizes. Nothing
is specific to any genomic region, so the model should carry over to unseen 5 Mb blocks. Only the ranking matters,
so the bias only affects the reported threshold metrics. I set it so that a typical site without accessibility
scores below 0.

## Caveats
- The matrix values are recalled, not looked up.
- The DNase weights are estimates, not fitted. I couldn't test the model on any real data before the hidden test.
