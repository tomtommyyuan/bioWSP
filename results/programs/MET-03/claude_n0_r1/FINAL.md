# Final model

A linear model with no hidden layer: `score = sum_j w_j * x_j`, with b = 0. The weights are split
symmetrically (`W0[after] = w/2`, `W0[before] = -w/2`). 35 of the 165 metabolites get a nonzero weight. Each
weight is my guess at how far that metabolite moves, in standardized units (log2 fold change / s_j), between
rest and one minute after exhaustion, scaled down when I'm less sure of it. No data was used.

## The signals
- **Anaerobic glycolysis and high NADH/NAD+**: lactate (largest weight, 1.2), pyruvate, alanine.
  It also includes the products that LDH makes under high NADH: 2-hydroxybutyrate, 2-hydroxyglutarate and
  indolelactate. Lac-Phe is included too, since it is made from lactate and rises after sprints. Glucose
  (catecholamine-driven release) and the 2-PG/3-PG/DHAP intermediates get small weights.
- **TCA intermediates leaking from working muscle**: succinate, malate and fumarate (strong), plus a-KG,
  citrate and cis-aconitate (weaker).
- **Carnitine buffering of surplus acetyl-CoA**: acetylcarnitine and propionylcarnitine go up, C4/C5
  slightly, and free carnitine goes down (negative weight).
- **Purine nucleotide breakdown**: hypoxanthine, inosine, xanthine and allantoin.
- **Smaller effects**: BCAA keto acids, glutamine up and glutamate down, and the stress hormones
  (noradrenaline, cortisol), which get small weights because their deposited values look physiologically odd.

## Why I expect it to work
At exhaustion in an incremental test, blood lactate rises several-fold in almost everyone. Lactate-linked
and TCA metabolites move with it. Each of these features shifts by roughly one training SD or more, and
they share a mechanism, so their sum should rank post-exercise samples above resting ones robustly. Using
many features also limits the damage when lactate is missing (13% of samples, which are imputed to the
median). Features are centered on the pooled mean of a balanced training set, so b = 0 should be close to
the middle cutoff for the accuracy metrics. AUROC does not depend on b.

## Caveats
- I couldn't validate anything (no data). `check.py` passes.
- Effects that only show up a few minutes after exercise, like hypoxanthine and Lac-Phe, may be smaller
  at one minute.
- Whole blood dilutes changes that happen only in plasma.
