# Hand-written CRC vs control classifier

## What the model does
It is a linear model (`W0`, `b`, no hidden layer). Only the `CRC` logit has nonzero weights, so
`score = sum_i w_i * (x_i - ref_i) - 1.5`, where `x_i` is a species' log10 relative abundance.

- **CRC-enriched species (positive weights, ref = -5, so a species that was not detected adds 0).** These are the
  oral-type anaerobes that show up in CRC in nearly every shotgun cohort, and they tend to occur together:
  *Parvimonas micra*, *Fusobacterium nucleatum* and *Peptostreptococcus stomatis* (weight 1.0 each), *Gemella
  morbillorum* and *Porphyromonas asaccharolytica* (0.8), *Dialister pneumosintes* and *Prevotella intermedia*
  (0.6), and *Solobacterium moorei*, *P. anaerobius*, *Porphyromonas somerae/uenonis* and *Clostridium symbiosum*
  (0.4–0.5). Weaker members get 0.1–0.3: *Hungatella hathewayi*, *Bacteroides fragilis*, other *Parvimonas*,
  *Porphyromonas* and *Fusobacterium* species, *Atopobium parvulum*, *Streptococcus anginosus* group, *Filifactor*,
  *Eikenella*, oral *Campylobacter*, *Peptoniphilus* and *Anaerococcus*. Small weights (≤0.08) go to *E. coli*,
  *Bilophila*, the *Clostridium bolteae/clostridioforme* group, *Alistipes finegoldii*, *M. smithii* and similar.
- **CRC-depleted species (small negative weights).** *Gordonibacter pamelaeae*, *Bifidobacterium catenulatum*,
  *Streptococcus thermophilus*, *Clostridium butyricum* and *Eubacterium ventriosum*, plus butyrate producers
  (*Lachnospira*, *Roseburia*, *E. eligens*, *F. prausnitzii*, *Coprococcus*, *Anaerostipes hadrus*). For the common
  species among these, the weight is centred on a typical healthy log-abundance so the bias stays interpretable.
- **Bias.** A sample with no markers scores -1.5. One core marker at 1e-4 brings it to -0.5. One core marker at
  about 3e-4 or more, or several markers together, makes the score positive (`CRC`).

## Why I expect it to work
- Across many countries, the most consistent stool signal of CRC is that oral pathobionts appear or rise
  (Zeller 2014, Feng 2015, Yu 2017, Wirbel 2019, Thomas 2019, Yachida 2019). In meta-analyses, models built
  mainly on these species reach AUROC of about 0.75–0.85 when tested on a held-out study.
- Log-abundance with -5 for "not detected" works as a combined presence-and-amount signal. This suits markers that
  are absent in most controls and present in a large share of cases.
- The weights are mostly positive, sparse and based on markers that held up across studies, so the score should
  not depend on any one cohort's quirks. That matters because the test set is a whole unseen study. Its size
  (258 CRC, 251 controls) matches the Japanese Yachida 2019 cohort, where *F. nucleatum*, *P. micra*, *P. stomatis*,
  *G. morbillorum*, *S. moorei* and *Porphyromonas* were also among the top CRC markers.
- Depletion signals are weaker and vary more between cohorts, so they get small weights.

## Limitations
- There was no feedback: no weight was checked against real data. The relative sizes of the weights and the
  threshold are my estimates.
- Accuracy, sensitivity and specificity depend on the bias. The bias is set so roughly 40–50% of samples are
  predicted positive, but it is not calibrated.
- *Anaerococcus obesiensis* is not in the feature list, so I removed it.
