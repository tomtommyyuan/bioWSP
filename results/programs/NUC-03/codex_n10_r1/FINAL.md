# Final promoter detector

The final model is in `weights.py`. It uses **57 hand-specified filters**,
with widths from 1 to 32, and achieved **0.8985 dev AUROC**. Its evaluated
SHA-256 prefix is `513f8b3139aa`. `weights_v6.py` preserves the same model.

## Model and rationale

The main score equally combines two fixed biological descriptions of a
human promoter:

- **Regional composition and CpG enrichment.** GC and exact CpG frequencies
  receive greater emphasis near the start of transcription than in the
  distal part of the window. CpG frequency receives the largest contribution
  in this component. GC dinucleotides provide a composition control, and TA
  dinucleotides provide weak negative evidence.
- **A dinucleotide likelihood ratio.** Fixed promoter and background
  prototypes assume 60% versus 40% GC, respectively, and CpG retention
  factors of 0.7 versus 0.2 in transitions after C. Every dinucleotide has a
  coefficient calculated from these assumptions. The mean log likelihood
  ratio is scaled as six effective blocks of evidence, then halved for the
  equal combination. These probabilities are biological assumptions, not
  estimates from the benchmark.

Shared supporting features measure GC enrichment in 32-base windows,
several spacings between paired CpGs, modest downstream G/C asymmetry,
and promoter-associated motifs. A second GC threshold reduces the marginal
reward for extremely GC-rich windows. Small homopolymer penalties provide
limited protection against simple repeats.

TATA motifs are restricted to the expected upstream neighborhood; initiator
motifs are searched near base 50. Proximal binding motifs include SP1/GC
boxes, ETS/GABP, NRF1, NF-Y, CREB, E-box, YY1, E2F, DREF, and an upstream
TFIIB recognition element. Binding motifs use both orientations where
appropriate. Motif contributions are mostly small; the additional TATA
variants allow sites with less conserved flanks to contribute.

CpG islands are often associated with unmethylated human promoters, so
CpG enrichment and GC composition should identify many TATA-less promoters.
The positioned core-promoter motifs provide complementary evidence for
some TATA-containing promoters. These are sequence proxies for promoter
biology; the model does not observe chromatin or methylation measurements.

Exact word detectors use a ReLU threshold that activates only for a complete
match. Mean pooling measures frequencies, while max pooling detects motif
presence. Some motif filters permit a reduced contribution for one mismatch.
The no-promoter logit is zero; the promoter logit is the weighted feature
sum with a fixed offset of -0.80. Thus their difference is the model score.

## All dev results

Six of the ten permitted scoring calls were used. Each call evaluated
4,000 windows. Source snapshots are retained as `weights_v1.py` through
`weights_v6.py` in evaluation order.

| Call | Design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Regional CpG counts and initial motifs | 0.8979 | 81.65% | 66.5% | 96.9% | 34.9% |
| 2 | CpG coverage in 20-base bins | 0.8920 | 82.05% | 73.3% | 90.8% | 41.4% |
| 3 | Fixed dinucleotide likelihood model | 0.8945 | 79.53% | 84.9% | 74.1% | 55.5% |
| 4 | Equal combination of designs 1 and 3 | 0.8983 | 82.87% | 76.6% | 89.2% | 43.9% |
| 5 | Design 4 with an exact-position initiator | 0.8736 | 80.50% | 75.2% | 85.8% | 44.8% |
| **6** | **Design 4 with additional promoter motifs; final** | **0.8985** | **82.85%** | **77.3%** | **88.4%** | **44.6%** |

The final design had the highest observed dev AUROC. Its advantage over
designs 1 and 4 is small and is not evidence of a statistically established
improvement. The hidden test set was not accessed or evaluated.

## Validation and constraints

`python3 check.py` passed for the final model: 57 filters, valid dimensions,
finite weights and outputs, widths 1–32, and valid pooling ranges.

`python3 run.py validate_synthetic.py` passed checks for deterministic
construction, dimensions, exact CpG counting at pooling boundaries, TATA
position recognition, and finite outputs on constructed sequences,
including all-unknown input. Synthetic inputs were used only for validation.

All parameters are hand-written constants or deterministic calculations from
fixed biological assumptions. No optimizer, regression, gradient steps, or
weight fitting was used. Aggregate dev results were used to compare the
manually specified designs. `build()` uses NumPy, reads no files, starts no
processes, makes no network calls, and uses no randomness.

The score threshold was not calibrated to the dev set. CpG-poor promoters
and GC-rich non-promoters remain plausible failure cases; the fixed motif
and repeat heuristics cannot resolve all such sequences.
