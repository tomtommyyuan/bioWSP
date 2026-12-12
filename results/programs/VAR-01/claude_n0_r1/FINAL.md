# Hand-written splice-strength model (MFASS strong-loss)

`weights.py` builds 22 filters. f(x) scores how well an exon is defined; the prediction is
f(natural) − f(variant). Nothing was fitted. Every weight is a log2-odds value from published
human splice-site frequencies or a hand-picked constant based on what is known about splicing
regulatory elements.

## Components
1. **3' splice site (acceptor)**. One width-32 position weight matrix (PWM) covering intron −25..−1 and exon +1..+7, read
   over the window where the acceptor `AG` can fall (t = 16..56). It scores the polypyrimidine tract at
   0.6× log-odds, since one pyrimidine change rarely matters much. −3 C/T and +1 G use full log-odds. `A` at −2 and `G` at −1
   are required: any other base costs −10. Exon +2..+7 get a weak purine-favouring composition term.
2. **5' splice site (donor)**. One width-32 PWM covering exon −20..−1 and intron +1..+12, read over t = 80..121. It uses the
   standard log-odds for −3..−1 (MAG) and +3..+6 (RAGT). `G` at +1 is required. `T` at +2 is required, with `C` allowed at a small
   cost so the minor GC donors still score. The exonic and intronic flanks get small composition terms
   (purine-rich exons help; G and U downstream of the donor help).
3. **Saturating response.** Each site PWM is used three times with max pooling and biases of 2, 7 and 10. The V
   weights are +1, −0.5 and −0.5. This gives g(s) = clip-like piecewise-linear: slope 1 from 2 to 7, slope 0.5 up to 10,
   and flat above that. A strong site therefore tolerates small hits, while a weak or medium site loses heavily. Breaking `GT`/`AG`
   costs the whole value of the site.
4. **Insensitivity to decoys.** Each PWM is also used as a capped, high-threshold (4..8) filter with mean pooling, which acts as a sum.
   Breaking the real site then costs its full value even if a decent cryptic site in the window keeps
   the max-pooled score up. Decoys rarely reach the threshold, so changes to decoys add little noise.
5. **Smaller terms:**
   - a yTnAy branch-point detector upstream of the acceptor;
   - penalties for newly created `AG` dinucleotides in the 3' splice-site region (the AG exclusion zone) and for new `GTRAG`
     cryptic donors;
   - k-mer counters in the exon core (positions 70..115): GAA-rich exonic enhancers (ESEs) count positive; `TAGG`/`TAGT` (hnRNP A1),
     G-runs (hnRNP H) and poly-U/poly-C silencers count negative;
   - a weak exonic base-composition term.

## Why I expect it to rank strong-loss variants well
Most strong losses of splicing come from changes to the core splice-site signals. The model puts these at the top:
canonical `GT`/`AG` changes first, then donor −1G, +3, +5 and acceptor −3. I checked this with in-silico
mutagenesis of two made-up exons (`probe.py`, run through `run.py`), one with strong sites and one with weak sites.

Because of the saturation, the same change scores higher in an exon with weak sites than in one with strong sites. That matches
the observation that marginal exons are the most fragile.

Exonic and deep-intronic variants get only small, motif-based scores. That puts them below the splice-site hits but still
orders them in a sensible way. This ordering is what AUPRC rewards, since only about 3.7% of variants are positive.

## Limitations
- There was no data, so none of this has been validated. The relative weights are judgement calls.
- Variants that create a strong cryptic site can raise f, so the model predicts a gain for them even though a real cryptic site
  often reduces inclusion. The `AG`/`GTRAG` creation penalties only partly cover this.
