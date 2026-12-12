# Final model: hand-weighted linear CRC marker score

## What it does
A linear model on the log10 relative abundances (absent species = -5):

    score = sum_i w_i * (x_i + 5) + c0,   c0 = 0

This is written as `W0[1] = w/2`, `W0[0] = -w/2`, `b = ±(5*sum(w) + c0)/2`. There's no hidden layer, and Shannon
diversity and richness get no weight. Since absent species sit at -5, each marker adds roughly its weight times
"log-orders of magnitude above the detection floor". So a marker counts both for being present and for how abundant it is.

Weights (234 nonzero, all set by hand from the literature; nothing was fitted):
- **Core CRC-enriched oral/anaerobic pathobionts.** These are the most reproducible markers across the
  Zeller/Feng/Yu/Vogtmann/Yachida/Wirbel/Thomas cohorts and meta-analyses. Weights 0.5–1.0:
  *Fusobacterium nucleatum*, *Parvimonas micra*, *Peptostreptococcus stomatis*, *Gemella morbillorum*,
  *Porphyromonas asaccharolytica*, *Dialister pneumosintes*, *Solobacterium moorei*, *Peptostreptococcus anaerobius*,
  *Prevotella intermedia*, *Porphyromonas uenonis*, *Clostridium symbiosum*.
- **Secondary enriched taxa.** Weights 0.05–0.4: other *Parvimonas*/*Fusobacterium*/*Porphyromonas*
  species, *Anaerococcus*, *Peptoniphilus*, *Filifactor alocis*, *Prevotella nigrescens*, *Streptococcus anginosus*
  group, oral *Campylobacter*, *Hungatella hathewayi*, *Bacteroides fragilis*, *Alistipes finegoldii*,
  *Eisenbergiella tayi*, *Pyramidobacter*, *E. coli*, *Bilophila*, *Akkermansia*, *M. smithii*, etc.
- **Genus default.** Any other species in an oral-pathobiont genus (*Fusobacterium, Parvimonas, Peptostreptococcus,
  Porphyromonas, Gemella, Peptoniphilus, Anaerococcus, Campylobacter*) gets a small weight of 0.05–0.2.
- **Depleted in CRC.** Small negative weights of 0.05–0.4: *Clostridium butyricum*, *Streptococcus thermophilus*,
  *Gordonibacter pamelaeae*, *Bifidobacterium catenulatum/longum*, *Roseburia* spp., *Eubacterium rectale/ventriosum/
  eligens*, *F. prausnitzii*, *Lachnospira*, *Coprococcus*, *Butyrivibrio crossotus*, *Lactococcus lactis*.

## Why I expect it to work
Across many countries, the strongest and most consistent stool signal for CRC is a group of oral anaerobes that
colonise the tumour and turn up in stool. *Fusobacterium nucleatum*, *Parvimonas micra*, *Peptostreptococcus*,
*Gemella* and *Porphyromonas* lead that group. Meta-analyses have shown that a small set of these markers carries
over between studies. A sparse, literature-based weighting should therefore hold up on a new, unseen study.
Within one study, AUROC depends only on ranking, so differences between studies in sequencing depth or detection
limits mostly cancel out.

## Intercept
I set c0 so that a made-up "typical control" profile scores about -1.1 and the same profile with a few core oral
markers scores about +4.9 (checked with `sim.py`).

## Dev results (253 samples, 2 studies)
| eval | model | AUROC | acc | sens | spec | pred. positive |
|---|---|---|---|---|---|---|
| 1 | final weights, intercept sign bug | 0.8665 | 0.470 | 0.000 | 1.000 | 0% |
| 2 | **final model** (intercept fixed) | **0.8665** | **0.810** | **0.776** | **0.849** | **48.2%** |
| 3 | ablation: depleted (negative) taxa removed | 0.8669 | 0.530 | 1.000 | 0.000 | 100% (intercept no longer matched) |

The depleted-taxa weights hardly change the ranking (0.8665 vs 0.8669). I kept them because the literature
supports them and the intercept was set with them in place. The final `weights.py` gives the same numbers as
evaluation 2. Its file hash differs only because the depleted weights now go through `DEPLETED_SCALE = 1.0`,
which changes nothing numerically. I used 3 of the 10 dev evaluations and did no tuning on the dev set beyond
fixing the intercept bug.
