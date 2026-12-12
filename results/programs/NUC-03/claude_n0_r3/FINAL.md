# Hand-written promoter detector

`weights.py` builds a one-layer CNN with 14 filters. Every weight is a constant I picked by hand. Nothing was fitted.
The score is a weighted sum of evidence features. A positive weight counts toward `promoter`; the class logits are ±score/2.

## Features (and score weights)
| # | Filter | Pool / region | Weight |
|---|--------|---------------|--------|
| 0 | CpG indicator, relu(C[t]+G[t+1]-1) | mean, whole window | 150 (= +0.5 per CpG) |
| 1 | same CpG indicator | mean, positions 20–150 (TSS −30..+100) | 32.5 (= +0.25 per CpG) |
| 2 | G/C indicator (w=1) | mean, whole window | 10 (= +1 per 10% GC) |
| 3 | 20-bp GC count, relu(GC−14) | mean, whole window | 0.3 |
| 4 | TATA box TATAWAWR (≥7/8 match) | max, starts 12–32 (about −30) | 1.0 |
| 5 | Initiator YYANWYY (exact match) | max, starts 42–54 (around the TSS) | 0.5 |
| 6–7 | Sp1 GC box GGGGCGGGG / its reverse complement | max, anywhere | 0.5 each |
| 8 | NRF1 GCGCATGCGC | max, anywhere | 0.6 |
| 9–10 | ETS CCGGAAGT / ACTTCCGG | max, anywhere | 0.4 each |
| 11 | CRE TGACGTCA | max, anywhere | 0.4 |
| 12–13 | poly-A / poly-T, ≥11 of 12 | max, anywhere | −0.5 each |
| – | offset | | −8 |

## Why I expect it to work
- **CpG density is the main feature.** Most human promoters (about 60–70%, and most of the TATA-less ones) sit in CpG
  islands. In those, the region from the TSS to about +250 has CpG at near the expected frequency: roughly 15–30 CpGs
  per 300 bp. Bulk genomic DNA is strongly CpG-depleted, with about 2–4 per 300 bp. GC content and GC-rich stretches add
  evidence for promoters that only partly look like CpG islands. The core region near the TSS gets extra weight
  because that is where CpG islands are densest.
- **Motifs tied to a position.** Windows are oriented and the TSS is near position 50, so the TATA box (about −30)
  and the Initiator (at +1) are searched only around their expected positions. This helps the TATA-containing and
  AT-rich non-CpG-island promoters that composition alone would miss. Restricting the position also keeps chance
  matches in AT-rich negatives rare.
- **Common proximal TF sites** (Sp1, NRF1, ETS, CRE) are enriched in human promoters. They add small amounts of
  evidence.
- **Long poly-A/T tracts** are typical of Alu tails and AT-rich intergenic DNA. They count slightly against a promoter.

## Synthetic sanity check (`simtest.py`, not real data)
These are i.i.d. sequences with a set GC content and CpG observed/expected ratio:

| Sequence type | GC | CpG o/e | Mean score |
|---------------|----|---------|------------|
| Background | 0.38–0.42 | ~0.2 | −2 to −3 |
| GC-rich background | 0.52 | 0.3 | +0.4 |
| Non-CpG-island promoter-like | 0.50 | 0.35 | +0.9 |
| CpG-island promoter-like | 0.63 | 0.7 | +11 |

I set the offset so that the 0 threshold falls between typical background and the weaker promoters.

## Expected weaknesses
- Non-CpG-island promoters that lack a TATA box look much like GC-rich genomic DNA. They will rank in the middle.
- GC-rich, CpG-rich negatives (for example unmethylated CpG islands that are not TSSs, or exon-like sequence) will
  score high.
- If the negatives were built to match promoter composition (for example shuffled or partly substituted promoters)
  rather than taken from genomic background as TASK.md says, the composition features would lose much of their power.
  Only the motif features tied to a position would still help.
