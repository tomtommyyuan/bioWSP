# Hand-written body-site classifier: final model

Final `weights.py` sha256 `4e130e35b935` (the same file as dev evaluation 8).

## What the model does
Every weight is a hand-set constant attached to a species name. Nothing was fitted.

**Linear part (W0, b).** For each class the logit is `bias + sum_s w_s * (x_s + 5)`. `x_s + 5` is 0 when a species is
missing and up to 5 when it makes up the whole sample, so each detected marker species adds evidence that grows with
its log abundance. The `+5` is folded into `b`.
- **stool**: about 90 adult gut anaerobes, each with weight 0.3: Bacteroides, Alistipes, Parabacteroides,
  Faecalibacterium, *E. rectale*, Roseburia, Ruminococcus, Blautia, Dorea, Coprococcus, Akkermansia, *M. smithii*,
  *P. copri*, and others. Infant and hospital gut taxa have weight 0.3–1.0: *B. longum/breve/bifidum*, *E. coli*,
  Klebsiella, Enterobacter, Enterococcus, *C. perfringens/neonatale*, *C. difficile*, gut lactobacilli. Bias 6.
- **oralcavity**: about 200 oral species, mostly weight 0.4: oral streptococci, Neisseria, Haemophilus, Rothia, oral
  Prevotella, Porphyromonas, Fusobacterium, Leptotrichia, Capnocytophaga, Actinomyces, Gemella, Granulicatella,
  Treponema, Selenomonas, the `oral_taxon` species, and others. Oral species that are also common in stool get only a
  small weight (*S. salivarius*, *V. parvula/atypica/dispar*). Infant gut facultatives and Bacteroides get small
  negative weights, because infant stool shares the oral streptococci, Veillonella and Rothia but the mouth rarely
  carries those gut taxa.
- **skin**: *Cutibacterium acnes/granulosum*, Malassezia, coagulase-negative staphylococci (*S. capitis*,
  *S. hominis*, and others; *S. epidermidis* only 0.5 because preterm infant stool can be dominated by it),
  Micrococcus, Kocuria, skin Corynebacterium species, Lawsonella, *Moraxella osloensis*, Acinetobacter, Dermacoccus,
  Brevibacterium. Bias 1.
- **nasalcavity**: *S. aureus*, *Corynebacterium accolens/pseudodiphtheriticum/tuberculostearicum*, *Dolosigranulum
  pigrum*, *Moraxella catarrhalis/nonliquefaciens*, *H. influenzae*, *S. pneumoniae*, plus the Cutibacterium and
  staphylococci it shares with skin. Bias -1.5 (skin is about 6 times more common).
- **vagina**: *L. crispatus/iners/jensenii/gasseri*, *Gardnerella vaginalis*, *Atopobium vaginae*, Sneathia,
  Megasphaera BV3C16, Mobiluncus, *Prevotella bivia/amnii/timonensis*, *Aerococcus christensenii*,
  Mycoplasma/Ureaplasma. Generic anaerobes that also show up in rectal swabs (Peptoniphilus, Anaerococcus,
  Finegoldia) get small weights. Bias -1.5.

**Hidden layer (H = 22): dominance units.** Each unit is `relu(x_s + 1)`, which is above 0 only when species `s` makes
up more than 10% of the sample. The units cover:
- vaginal lactobacilli, Gardnerella and *A. vaginae* (to vagina);
- *C. acnes* (to skin and nasal) and Malassezia (to skin);
- *C. accolens*, *C. pseudodiphtheriticum*, Dolosigranulum and Moraxella (to nasal);
- *S. mitis/oralis/sanguinis/infantis*, *H. parainfluenzae*, *N. flavescens/subflava* and *P. melaninogenica* (to oral).

These sites are usually dominated by one or a few such species, which reach high abundance in stool only rarely.

## Why I expect it to work
Stool is 92% of the samples. Almost any stool sample contains many gut anaerobes, or infant gut facultatives, that
are absent from the other four sites, so it gets a large stool logit. The other sites have their own taxa, and these
rarely appear in stool at high abundance. The stool bias works as a confidence threshold so that low-level oral or
skin taxa in stool don't flip the call. Most remaining errors are borderline samples: probably rectal swabs, preterm
infant stool, or low-biomass oral and skin swabs with contamination.

## Dev results (9 of 10 evaluations used)
| run | change | macro-F1 |
|---|---|---|
| 1 | first linear model, stool bias 3 | 0.775 |
| 2 | stool bias 6, more infant gut markers, lower Staphylococcus weights | 0.872 |
| 3 | dominance units (vagina, skin, nasal), lower weights for generic vaginal anaerobes | 0.900 |
| 4 | stool bias 5, more oral and skin markers, *S. aureus* 0.7 for skin | 0.881 |
| 5 | stool bias 6, skin bias 1, *S. aureus* 0.3 for skin | 0.900 |
| 6 | oral dominance units, lower Enterobacteriaceae and Enterococcus weights | 0.890 |
| 7 | negative weights for infant gut taxa in the oral logit | 0.891 |
| 8 | vagina and nasal biases -1.5 (**final**) | 0.899 |
| 9 | skin bias 2 (reverted) | 0.891 |

Final model on dev (run 8): macro-F1 **0.8986**, accuracy 0.9923.

| class | recall | precision | F1 |
|---|---|---|---|
| stool | 0.995 | 0.998 | 0.997 |
| oralcavity | 0.942 | 0.935 | 0.939 |
| skin | 0.906 | 0.787 | 0.842 |
| vagina | 1.000 | 0.714 | 0.833 |
| nasalcavity | 0.833 | 0.938 | 0.882 |

Confusion matrix (rows: true class, columns: predicted class, in the order stool, oral, skin, vagina, nasal):
```
stool   4419   8   7   4   1
oral       4 130   4   0   0
skin       4   1  48   0   0
vagina     0   0   0  10   0
nasal      1   0   2   0  15
```

**Why run 8 and not run 5.** Run 5 scored very slightly higher on dev (0.9000). I kept run 8 because the test set has
relatively far more non-stool samples than dev: about 34 stool per skin sample instead of 84, and 150 stool per vagina
sample instead of 444. That makes recall on the small classes worth more and stool false positives cost less. I
rescaled each row of the dev confusion matrix to the test class counts. On that rough estimate runs 5 and 8 both come
to a macro-F1 of about 0.93 and run 7 to about 0.92, so runs 5 and 8 are effectively tied. Run 8 has better oral and
skin recall and run 5 better nasal recall. I chose run 8 because it has the more principled additions: negative
weights for infant gut taxa in the oral logit, and dominance units for oral species. The dev set has only 10 vagina and 18 nasal samples, so one or two samples can move these
per-class numbers a lot.
