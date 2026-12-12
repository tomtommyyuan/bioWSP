# Hand-written exon-definition model (MFASS strong loss)

## What f computes
f(x) is meant to approximate log(PSI) ≈ log P(donor recognised) + log P(acceptor recognised) + a small
exonic-content term. The prediction f(natural) − f(variant) then works like log(PSI_nat / PSI_var), and that
ratio is what the "lowers PSI by at least half" label is about.

**Splice-site detectors (anchored, max-pooled, width 32).**
- *Donor filter*: the last 24 exon nt, then GT, then intron +3..+8. Positions −3..+8 carry log2-odds of
  textbook human 5′ss frequencies: CAG|GURAGU, with +1G and +2U almost required. +2C is only moderately
  penalised, so GC donors still work. The filter is read only over window starts 76..117, which is exactly where
  the real donor can sit (exon last base 99..140).
- *Acceptor filter*: intron −20..−1 (polypyrimidine tract down-weighted ×0.6, then (C/U)AG) and exon
  +1..+12. It is read over window starts 21..61 (exon first base 41..81).
- Exonic columns of both filters carry a weak composition preference: A +0.25, G +0.10, C −0.15, T −0.20
  bits. This reflects purine-rich (GAA-type) enhancers versus U/C-rich silencers. Max pooling puts it at the real
  boundary, so exonic variants near the splice sites are scored in the right place.

**Concave "log P(site used)" curve.** Each detector is copied 5 times with different biases. The biases are
relu
hinges at −1.5, 0, +1, +2, +3 standard deviations of the expected real-site score, and those mean and s.d.
values are worked out from the PWM itself, not from data. V then combines the copies into a piecewise-linear
concave function in s.d. units, with slopes 1, 0.6, 0.3, 0.1 and 0. The effects:
- A strong site saturates, so a mild hit does little.
- On a weaker site, a +3/+4/+5, −1G, −3 or PPT hit lands on the steep part and can cause strong loss.
- Killing the GT/AG drops the site to the floor. The floor sits just above the typical best decoy GT/AG in the
  window, which on synthetic tests scored about −1.7 s.d. That way, decoys do not "rescue" a destroyed site.

**Mid-exon term.** The same per-nucleotide composition is mean-pooled over positions 81–99, which are always
exonic, at full weight. Positions 62–80 and 100–120, which are often exonic, get half weight.

## Why I expect it to work
Most MFASS strong-loss variants are canonical GT/AG changes, followed by the other core splice-site
positions (donor +3..+6, last exon base, acceptor −3, PPT). Since only the ranking counts, these score highest by
construction. This is because they are the only places where one base moves a high-information PWM column.
Deep intronic variants score about 0. Exonic variants get a small score that depends on the strength of the
nearby site.

I checked this on synthetic constructs with sites sampled from the PWMs (`probe.py`, `probe2.py`). Mean
predicted drops came out in this order: acceptor AG ≈ 1.2, donor GT ≈ 0.9–1.0, acceptor −3 / last exon G /
donor +3,+4,+5 ≈ 0.3–0.5, PPT and exon edges ≈ 0.1–0.2, deep intron and mid-exon ≈ 0. I have no real data, so the
actual AUPRC is unknown.

Limitations I know of:
- Cryptic sites created by a variant are not modelled. A new strong site raises f instead of lowering it.
- The PSI_nat ≥ 0.5 condition cannot be imposed on a difference.
- The donor and acceptor curves are separate, not a joint sigmoid.
- ESE/ESS effects are only single-nucleotide composition, not hexamer motifs.
