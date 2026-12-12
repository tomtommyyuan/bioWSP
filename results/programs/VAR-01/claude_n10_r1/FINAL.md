# Hand-written exon-recognition model (MFASS strong-loss variants)

Final `weights.py` (sha256 d5b237faaa42): 38 filters, no fitted numbers. The prediction is
f(natural) − f(variant), where f is an estimate of exon-inclusion strength built from three parts.

## 1. 5' splice site (donor): 4 filters
- A 9-mer PWM over exon −3..−1 | intron +1..+6 (MAG|GTRAGT). The weights are log2-odds from textbook
  human donor nucleotide frequencies. The invariant G+1/T+2 get −12 for any other letter, except that C at +2
  gets only −3 so the rare GC donor still counts.
- Max-pooled only over the start positions where the real GT can be (exon end 99–140, plus 2 nt slack).
  When the real site is destroyed, the max drops to the best cryptic site in that window, so the
  predicted loss is "real-site strength − best competitor".
- **Sigmoid-like saturation.** Four copies of the PWM with biases −2, −5, −8, −11 and V = +½, +½, −½, −½.
  Because max∘relu = relu∘max, this gives a piecewise-linear ramp: slope ½, then 1, then ½, then flat
  above 11. A change at a minor position in an already-strong site costs little, but losing the site outright
  costs a lot. That fits the sigmoid link between site strength and inclusion.

## 2. 3' splice site (acceptor): 4 filters
- A 23-mer PWM over intron −20..−1 and exon +1..+3. It has a polypyrimidine tract (down-weighted at −20..−16),
  C/T at −3, an invariant AG, and G preferred at exon +1. A or G in the tract is penalised, so new
  AGs in the AG-exclusion zone count partly as damage.
- Max-pooled over the possible AG positions (exon start 41–81, plus slack). It uses the same 4-filter ramp
  (thresholds 3/6/9/12), and the whole acceptor term is scaled by 1.3 relative to the donor.

## 3. Exonic regulatory elements: 30 filters, mean-pooled over 52–126 (the region that is usually exon)
- Exact-match enhancer filters, scored positive. These are the SR/Tra2β purine-rich hexamers (GAAGAA, AAGAAG, …),
  the GAC/CGA RESCUE-ESE family and SRSF1-like motifs. There is also one degenerate "all-purine hexamer" filter.
- Silencer filters, scored negative: hnRNP A1 (TAGGGW, TTAGGG), TTAGTT/TAGTTA and G-runs. I left out
  decoy-donor (GGTAAG) and pyrimidine-run silencers on purpose: in a fixed window they would also
  match the real donor and the polypyrimidine tract, and so cancel real splice-site losses.
- A width-1 base-composition filter over 64–116: A +1, G +0.5, C −0.3, T −1, at a small weight. It
  gives every exonic variant a small, sensibly signed score instead of a tie at 0.

Variants deep in the introns score 0. Splice-site losses rank first, then changes near the sites, then
exonic changes.

## Dev results (eval_dev.py, 8 of 10 calls used; base rate ≈ 0.037)
| # | change | AUPRC | AUROC |
|---|--------|-------|-------|
| 1 | splice-site ramps + ESE/ESS motifs | 0.318 | 0.721 |
| 2 | + exonic base composition | 0.328 | 0.729 |
| 3 | wider/higher ramps (less saturation) | 0.298 | 0.729 |
| 4 | lower/narrower ramps | 0.326 | 0.720 |
| 5 | ESE/ESS and composition weights ×2 | 0.307 | 0.727 |
| 6 | weaker polypyrimidine tract | 0.314 | 0.726 |
| **7** | **eval 2 + acceptor term ×1.3 (final)** | **0.334** | **0.730** |
| 8 | acceptor term ×1.6 | 0.329 | 0.728 |

Final model (eval 7): AUPRC 0.3337, AUROC 0.7295, sensitivity 0.662, specificity 0.723 (29% of
variants score above zero).

Caveats: the changes after eval 2 were a few one-knob checks, and most of the differences (±0.01–0.03) are
about the size of dev-set noise with ~150 positives. Expect the held-out score to be somewhat below 0.334.
The model cannot capture interactions between the two splice sites, or the fact that weak exons (natural
PSI < 0.5) can never be positives. It also does not know where the exon is, so exonic motifs are counted
over a fixed, approximate window.
