# Final model: hand-weighted linear CRC microbiome signature

## What it does
A linear model (no hidden layer). The score is

    score = sum_i w_i * (x_i + 5) - 0.6

`x_i + 5` is a species' log10 relative abundance moved so that an undetected species is 0 and a detected one is
about 0.3 to 4. All weights were set by hand from the literature. Nothing was fitted. In `weights.py` they are
split evenly between the two logits (W0[CRC] = w/2, W0[control] = -w/2), so logits[1] - logits[0] = score.

**Pushes toward CRC (about 60 species):**
- **The oral-pathobiont signature.** This is the most consistent finding across cohorts and countries (Zeller 2014,
  Feng 2015, Yu 2017, Dai 2018, Wirbel 2019, Thomas 2019, Yachida 2019). Weights of 0.5 to 1.0 go to
  *Fusobacterium nucleatum*, *Parvimonas micra*, *Peptostreptococcus stomatis* and *P. anaerobius*, *Gemella
  morbillorum*, *Porphyromonas asaccharolytica*, *P. uenonis* and *P. somerae*, *Dialister pneumosintes*,
  *Prevotella intermedia* and *Solobacterium moorei*. Related oral taxa get smaller weights (0.1 to 0.4): other
  oral *Fusobacterium* and *Parvimonas*, *Filifactor*, *Peptoanaerobacter*, *Anaerococcus*, oral *Campylobacter*,
  *Alloprevotella tannerae*, *Eikenella*, *Selenomonas*, *Slackia exigua*, *Atopobium parvulum*, and so on.
- **Gut residents enriched in CRC.** *Clostridium symbiosum* 0.6, *Hungatella hathewayi* 0.4 and *Bacteroides
  fragilis* 0.3 (it carries the enterotoxin gene bft). Small weights go to *E. coli* (pks+ strains),
  *Bilophila wadsworthia*, *Ruminococcus torques*, *Akkermansia*, *Methanobrevibacter smithii* and a few others.

**Pushes toward control:** commensals that are usually depleted in CRC, all with small weights (0.05 to 0.3):
*Streptococcus thermophilus*, *Gordonibacter pamelaeae*, *Clostridium butyricum*, *Bifidobacterium catenulatum*,
and butyrate producers (*Roseburia*, *Faecalibacterium prausnitzii*, *Eubacterium rectale*, *E. eligens* and
*E. ventriosum*, *Lachnospira*, *Coprococcus*, *Butyrivibrio crossotus*, *Anaerostipes hadrus*).

Two names on my list are not in the MetaPhlAn3 feature list (*Anaerococcus obesiensis*, *Desulfovibrio
desulfuricans*). `build()` skips them.

## Why I expect it to work
- The test set is a whole study the model has never seen, so the model needs signals that hold across studies. In
  cross-study meta-analyses, the oral anaerobes (*F. nucleatum*, *P. micra*, *P. stomatis*, *G. morbillorum*,
  *P. asaccharolytica*) are the markers that carry over best. Each one alone reaches an AUROC of about 0.6 to 0.7,
  and they tend to occur together in tumour-associated biofilms. Summing their log-abundances therefore gives a
  strong, robust score. Published cross-cohort models built mainly on these taxa reach AUROCs of about 0.75 to 0.85.
- Butyrate producers are depleted less consistently, and the "healthy" taxa vary by cohort and country. That is
  why the negative weights are kept small: they add a little signal without letting cohort-specific shifts
  dominate.
- Using log abundance with a floor at the detection limit makes the score depend mostly on whether a marker is
  present and roughly how abundant it is. That holds up under differences in sequencing depth.

## Threshold
Only the ranking affects AUROC. The -0.6 offset is a rough estimate I made by hand. I added up typical prevalences
and abundances so that an average control scores below 0 and a sample carrying the oral signature scores above 0.
It was not tuned on any data, so the accuracy, sensitivity and specificity numbers depend on how good that guess
is.

## Checks
`python3 check.py` passes: W0 has shape (2, 2077) with 150 nonzero entries. `names_check.py` is a small helper I
used to find the two species names that are not in the feature list.
