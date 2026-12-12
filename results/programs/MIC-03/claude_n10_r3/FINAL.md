# Hand-written body-site classifier: final model

## What the model does
`weights.py` builds a model with one small hidden layer (H = 46). Every weight comes from prior knowledge of
where human-associated microbes live. Nothing was trained or fitted.

**Linear part: site-affinity scores.** Each of the 2,075 species gets a hand-set affinity vector over
[stool, oral, skin, vagina, nasal]. It is looked up by species name first, then genus, then family; taxa not
on any list get 0. Examples:
- **Gut:** Bacteroidaceae, Rikenellaceae, Lachnospiraceae, Ruminococcaceae, Erysipelotrichaceae,
  Enterobacteriaceae, Enterococcus, Bifidobacterium, Akkermansia, Methanobrevibacter and gut "CAG" Prevotella.
- **Oral:** Neisseria, Haemophilus, Actinomyces, Rothia, oral Prevotella and Porphyromonas, Fusobacterium,
  Leptotrichia, Treponema, Selenomonas, Capnocytophaga and oral streptococci.
- **Skin:** Cutibacterium, Malassezia, Micrococcus, Kocuria, skin Corynebacterium (C. kroppenstedtii,
  C. tuberculostearicum), coagulase-negative staphylococci, Enhydrobacter, Moraxella osloensis and
  environmental Proteobacteria and Actinobacteria.
- **Vagina:** L. crispatus, L. iners, L. jensenii and L. gasseri, Gardnerella, Atopobium vaginae, Sneathia,
  the BV Megasphaera, P. bivia, P. amnii and P. timonensis, Mobiluncus, Mageeibacillus, Ureaplasma and
  M. hominis.
- **Nasal:** C. accolens and C. pseudodiphtheriticum, Dolosigranulum, Moraxella catarrhalis and
  M. nonliquefaciens, S. aureus and Lawsonella.

Oral taxa that also live in infant or dysbiotic guts get reduced oral weight: S. salivarius, S. parasanguinis,
S. mitis, Veillonella, R. mucilaginosa and H. parainfluenzae. Strictly oral taxa also count slightly against
vagina.

A class's linear logit is the affinity-weighted sum of `x + 5` (log10 abundance shifted to be ≥ 0). In effect
it counts how many site-typical species are present and how abundant they are. The stool class gets a +12
bias to reflect its 92% prior.

**Hidden units:**
- **Dominance units (41):** `relu(x - log10(1%))` for hallmark species. These add evidence when one species
  dominates. Examples are L. crispatus, L. iners, L. jensenii and Gardnerella (vagina), C. acnes, Malassezia
  and M. luteus (skin), C. accolens, Dolosigranulum, Moraxella and S. aureus (nasal), S. mitis, H.
  parainfluenzae and P. melaninogenica (oral), and E. coli, Klebsiella, E. faecalis, B. longum, B. breve and
  Bacteroides (infant or dysbiotic stool).
- **"Core flora absent" units:** `relu(T - Σ(x+5))` over a site's core taxa. Each one penalizes its site when
  that core flora is almost missing:
  - stool, over the 566 gut-specific taxa (T = 12);
  - skin, over C. acnes, Malassezia, Micrococcus and skin Corynebacterium (T = 8);
  - nasal, over C. acnes, nasal Corynebacterium, Dolosigranulum and Moraxella (T = 8);
  - oral, over strictly oral taxa (T = 8, weight 0.8).
- **"Gut presence" unit:** `relu(Σ_gut(x+5) - 15)`. It adds stool evidence once gut flora is clearly present,
  which protects stool samples that also carry many oral taxa.

## Why I expect it to work
Body sites have very different, well-documented communities:
- Adult stool has dozens of strictly anaerobic gut Bacteroidetes and Clostridia that are essentially absent
  elsewhere.
- Oral samples have many Neisseria, Haemophilus, Prevotella, Fusobacterium and Streptococcus species.
- Vaginal samples have few species and are dominated by Lactobacillus or BV anaerobes.
- Skin is Cutibacterium, Staphylococcus and Malassezia, and anterior nares look similar but with more
  C. accolens, Dolosigranulum, Moraxella and S. aureus.

Summing log-abundances of site-typical species is robust because it uses many species at once. The nonlinear
units handle the main hard cases: infant and preterm stool (few gut taxa, Staphylococcus or Streptococcus
dominated) and stool with many oral taxa.

## Dev results (10 evaluations used)
| eval | change | macro-F1 | accuracy |
|---|---|---|---|
| 1 | linear affinities + dominance units, stool bias 6 | 0.829 | 0.982 |
| 2 | down-weight gut-tolerant oral taxa, boost infant gut markers, bias 8 | 0.860 | 0.989 |
| 3 | gut dominance units, bias 7 | 0.856 | 0.989 |
| 4 | stool bias 3 (test) | 0.835 | 0.986 |
| 5 | gut-absence and skin-absence units, bias 12 | 0.843 | 0.988 |
| 6 | + nasal-absence unit | 0.861 | 0.988 |
| 7 | + gut-presence unit | 0.868 | 0.989 |
| 8 | + oral-absence unit | 0.864 | 0.989 |
| 9 | skin/nasal absence threshold 6 → 8 | 0.862 | 0.990 |
| 10 | strictly oral taxa count against vagina (**final**) | **0.868** | **0.990** |

Final dev scores, on the same `weights.py` that is in the folder (sha256 c7ae822073a1):

| class | recall | precision | F1 |
|---|---|---|---|
| stool | 0.994 | 0.997 | 0.996 |
| oralcavity | 0.949 | 0.851 | 0.897 |
| skin | 0.811 | 0.843 | 0.827 |
| vagina | 1.000 | 0.769 | 0.870 |
| nasalcavity | 0.667 | 0.857 | 0.750 |

Confusion matrix (rows are the true class, columns the predicted class):
```
              stool oral skin vag nasal
stool          4414   16    4   3     2
oralcavity        4  131    3   0     0
skin              6    4   43   0     0
vagina            0    0    0  10     0
nasalcavity       2    3    1   0    12
```

## Caveats
- **Remaining errors:** most come from about 16 stool samples that look oral (probably neonatal stool or stool
  dominated by oral taxa) and from skin and nasal samples that look like stool or oral flora.
- **Tuning on dev:** the dev set has only 10 vaginal and 18 nasal samples, so differences between configs
  (often 1 to 3 samples) are close to noise. The weights were set from prior knowledge, but the design choices
  in evals 2 to 10 were steered by these dev confusion matrices, so the dev score is optimistically biased.
  Expect the test macro-F1 to be roughly similar to dev but possibly lower.
- **Helper files:** `summ.py`, `summ2.py`, `names.py` and `synth.py` only inspect the feature names and test
  hand-made profiles. They play no part in the model.
