# Body-site classifier: hand-set marker-species model

## What the model does
`weights.py` builds a small model (linear part plus a hidden layer with H = 57) with no training. Every weight comes
from known body-site ecology, written as constants keyed by MetaPhlAn3 species name and looked up in `features`.

**Linear part (W0, b): marker scores.** Each class logit is a weighted sum of `z = x + 5`. A species that was not
detected gives 0, and one that makes up the whole sample gives 5, so both "present" and "how abundant (log)" count.
The +5 shift is folded into `b`.
- **stool**: about 175 gut species. These are adult gut anaerobes (Bacteroides, Faecalibacterium, *E. rectale*,
  Roseburia, Alistipes, Ruminococcus, Blautia, Akkermansia, *M. smithii*, …) and infant gut taxa (Bifidobacterium,
  *E. coli*, Klebsiella, Enterococcus, *C. perfringens*, …). Perianal anaerobes, which help with rectal swabs,
  have small weights.
- **oralcavity**: strictly oral genera have full weight (Neisseria, Leptotrichia, Capnocytophaga, Aggregatibacter,
  Actinomyces, Porphyromonas, oral Prevotella, *F. periodonticum*, *C. matruchotii*, Lautropia, Treponema,
  Tannerella, …). Oral taxa that also live in infant or dysbiotic guts (Veillonella, *S. salivarius*/mitis,
  *R. mucilaginosa*, *H. parainfluenzae*) and oral pathobionts enriched in colorectal-cancer stool (Parvimonas,
  *F. nucleatum*, …) have small weights.
- **skin**: Cutibacterium, Malassezia, Micrococcus, Kocuria, skin corynebacteria, Lawsonella, Dermacoccus,
  Enhydrobacter, *Moraxella osloensis*, …, plus weak weights for many environmental and skin-surface genera.
  Staphylococci have deliberately weak weights because they also colonise neonatal guts.
- **nasalcavity**: *Dolosigranulum pigrum*, *C. accolens* / *C. pseudodiphtheriticum*, *Moraxella catarrhalis* /
  *nonliquefaciens*, *S. aureus*, *Anaerococcus octavius*, and shared Cutibacterium / *C. tuberculostearicum*.
- **vagina**: *L. crispatus* / *iners* / *jensenii* (and weakly *gasseri*), Gardnerella, *Atopobium vaginae*,
  Sneathia, BV Prevotella, Mobiluncus, *Mageeibacillus*, *Aerococcus christensenii*, Mycoplasma / Ureaplasma.
- **Cross-penalties**: gut species lower the vagina logit (×0.6). Adult gut anaerobes lower the skin and nasal
  logits (×0.15). Species shared with BV, infant guts or probiotics are left out of these penalties.
- **Richness prior**: the skin (−0.03), nasal (−0.03) and vagina (−0.05) logits are lowered per detected species,
  because these sites hold far fewer species than stool.
- **Class biases**: stool +4, oral −10, skin 0, vagina −2, nasal −1. Stool is 92% of samples, so a minority class
  must show clear evidence before it is predicted.

**Hidden layer (W1, b1, W2): 57 "dominance" units.** Each unit is `relu(x_s + 2)` for one key species, so it is
positive only when that species makes up more than about 1% of the sample. It adds a vote for the site where that
species dominates. Examples: *C. acnes*, Malassezia and *M. luteus* vote skin; *D. pigrum* and *C. accolens* vote
nasal; *P. melaninogenica*, Neisseria and oral streptococci vote oral; the lactobacilli and Gardnerella vote vagina;
Bacteroides, *F. prausnitzii*, Bifidobacterium and *E. coli* vote stool. This makes the dominant taxa count for more
than a long tail of trace contaminants.

## Why I expect it to work
Body sites in the human microbiome differ sharply in community make-up. Each site has signature taxa that are
seldom found elsewhere, so a sum of marker evidence separates them well. The main known confusions:
- Infant or antibiotic-disrupted stool, which can be dominated by streptococci, Veillonella or staphylococci, against
  oral and skin samples.
- Rectal swabs and low-biomass samples.
- Skin against anterior nares, which share Cutibacterium, staphylococci and corynebacteria.

I handled these by weighting shared taxa weakly and site-exclusive taxa strongly.

## Dev results (eval_dev.py, 9 of 10 runs used)
| run | change | macro-F1 |
|---|---|---|
| 1 | first marker model | 0.790 |
| 2 | stronger stool, weak shared taxa, class biases | 0.870 |
| 3 | weaker CRC-oral taxa, environmental skin genera | 0.869 |
| 4 | + dominance hidden units | 0.870 |
| 5 | gut penalty on vagina, richness prior | 0.880 |
| 6 | stronger skin dominance, weaker *S. epidermidis* | 0.884 |
| 7 | gut penalty on oral (no gain, removed again) | 0.883 |
| 8 | oral bias −3 → −6 | 0.897 |
| 9 (**final**) | oral bias −10 | **0.9045** |

Final dev result: macro-F1 **0.9045**, accuracy 0.9921.

| class | recall | precision | F1 |
|---|---|---|---|
| stool | 0.997 | 0.997 | 0.997 |
| oralcavity | 0.920 | 0.941 | 0.930 |
| skin | 0.811 | 0.796 | 0.804 |
| vagina | 1.000 | 0.833 | 0.909 |
| nasalcavity | 0.833 | 0.938 | 0.882 |

Confusion matrix (rows are the true class, columns the predicted class):
```
stool        4426  4  6  2  1
oralcavity      7 127 4  0  0
skin            6  4 43  0  0
vagina          0  0  0 10  0
nasalcavity     2  0  1  0 15
```

Caveat: the later bias and weight changes were chosen while watching dev scores. The dev set has few minority
samples (10 vaginal, 18 nasal), so expect the test macro-F1 to be somewhat lower and noisier than the dev number.
