# Hand-written CRC vs control classifier (stool shotgun metagenomics, MetaPhlAn3)

## What the model does
- **Linear part (W0)**: about 65 species get a hand-set weight on their log10 relative abundance.
  The other species get a weight of 0.
  - **Pointing to CRC** (positive weights). The strongest are the oral-pathobiont cluster found again and again
    in CRC metagenome studies across countries (Zeller 2014, Yu 2017, Wirbel 2019, Thomas 2019):
    *Fusobacterium nucleatum*, *Parvimonas micra* (weight 1.0 each), *Peptostreptococcus stomatis*,
    *Porphyromonas asaccharolytica* (0.8), *Gemella morbillorum* (0.7), *Peptostreptococcus anaerobius*,
    *Prevotella intermedia*, *Dialister pneumosintes* (0.6) and *Solobacterium moorei* (0.5). Other oral
    *Fusobacterium*, *Porphyromonas*, *Parvimonas*, *Anaerococcus* and *Peptoniphilus* species and
    *Filifactor alocis* get 0.1 to 0.5.
  - Gut residents tied to CRC get smaller positive weights (0.6 down to 0.08): *Clostridium symbiosum*,
    *Hungatella hathewayi*, *Bacteroides fragilis*, *Alistipes finegoldii*, *E. coli*, *Bilophila*,
    *Clostridium bolteae* and *C. clostridioforme*, *R. torques*, *Akkermansia*, *Eisenbergiella* and
    *M. smithii*.
  - **Pointing to control** (negative weights, 0.05 to 0.4): *Streptococcus thermophilus*,
    *Gordonibacter pamelaeae*, three bifidobacteria (*B. catenulatum*, *B. longum*, *B. adolescentis*) and
    fibre-fermenting butyrate producers. These include *F. prausnitzii*, *E. rectale*, *Roseburia* spp.,
    *E. eligens*, *E. ventriosum*, *Lachnospira*, *Coprococcus*, *Butyrivibrio*, *A. hadrus*, *R. lactaris*,
    *Fusicatenibacter* and *Dorea*.
- **Hidden layer (H=16)**: each pair of ReLUs computes `clip(x+5, 0, 1)`, which works as a detected/not-detected
  flag. There is one flag for each of the 8 core oral CRC species, weighted 0.3 to 0.5. Finding these species at
  all, even at low abundance, is a strong CRC signal, and the flag rewards that more than log-abundance alone does.
- **Bias**: I built a "typical control" profile by hand: usual commensal abundances and no oral pathobionts.
  The bias makes that profile score -1, so score > 0 needs extra evidence of CRC. This only affects accuracy,
  not AUROC.

## Why I expect it to work
The signal comes mostly from oral anaerobes that are enriched in CRC stool. The meta-analyses cited above found
these consistently in cohorts from many countries, so the signal should hold up on an unseen study. Every weight
comes from the literature, and none were fitted.

## Dev results (253 samples, 2 studies)
| version | AUROC | acc | sens | spec | pred. pos. |
|---|---|---|---|---|---|
| linear, first bias guess | 0.857 | 0.530 | 1.000 | 0.000 | 100% |
| linear, typical-control bias | 0.857 | 0.771 | 0.821 | 0.714 | 56.9% |
| + presence flags (final) | **0.867** | 0.771 | 0.828 | 0.706 | 57.7% |

I used 3 of the 10 dev evaluations. After the bias fix and one presence-flag change that I had planned before
seeing results, I stopped. Further changes would have meant tuning to the dev set.
