# Final model: a hand-written linear "habitat affinity" classifier

`weights.py` builds a linear model (`W0`, `b`; no hidden layer). No weight was fitted. Every weight is a
constant I set from what is known about where each microbe lives in the human body.

## How it works
- **Input.** Each species enters as `x + 5`: 0 if the species was not detected, about 1 at 0.01 %, about 3 at 1 %
  and 5 at 100 %. So both presence and abundance count. This shift is folded into the bias:
  `b = bias + 5 * rowsum(W0)`. Shannon diversity and the species count are not used.
- **Affinities.** Each species has a hand-set affinity for each site. Rules apply from broad to narrow:
  1. Phylum or class sets a weak default. Environmental and skin-surface groups, such as Actinobacteria outside
     the gut orders and Alpha/Betaproteobacteria, get a little weight for skin.
  2. About 150 gut genera (Bacteroides, Faecalibacterium, Roseburia, Alistipes, the Enterobacteriaceae, Enterococcus,
     Clostridium and others) get +1 for stool.
  3. About 120 genera get site weights. Oral examples: Neisseria, Rothia, Gemella, Granulicatella, Leptotrichia,
     Capnocytophaga, Porphyromonas, oral Streptococcus. Vaginal: Gardnerella, Sneathia, Mobiluncus, Mageeibacillus,
     Ureaplasma. Skin and nose: Cutibacterium, Malassezia, Staphylococcus, Corynebacterium, Micrococcus,
     Dolosigranulum and others.
  4. About 330 species overrides cover cases where species in one genus live in different places:
     - Prevotella: oral (*P. melaninogenica*, *P. histicola*), vaginal (*P. bivia*, *P. amnii*, *P. timonensis*)
       and gut (*P. copri*).
     - Lactobacillus: vaginal (*L. crispatus*, *L. iners*, *L. jensenii*, *L. gasseri*) and gut or dairy
       (*L. rhamnosus*, *L. ruminis*).
     - Corynebacterium: nasal (*C. accolens*, *C. pseudodiphtheriticum*), oral (*C. matruchotii*, *C. durum*) and skin.
     - Staphylococcus: skin (*S. capitis*, *S. hominis*) and nasal (*S. aureus*).
     - Moraxella: nasal (*M. catarrhalis*, *M. nonliquefaciens*) and skin (*M. osloensis*).
     - Other gut-versus-mouth splits: Fusobacterium, Campylobacter, Treponema, Streptococcus, Veillonella.
  5. Hallmark taxa of infant, preterm and antibiotic-treated stool get extra stool weight (+1.5 to +2):
     *E. coli*, Klebsiella, *Enterobacter cloacae*, *Enterococcus faecalis* and *E. faecium*,
     *Clostridium perfringens* and *C. neonatale*, and *Bifidobacterium longum*, *B. breve* and *B. bifidum*.
     Without this, low-diversity infant stool full of Staphylococcus or Streptococcus could look like skin or mouth.
- **Penalties.** Pure gut taxa count against the other sites: −0.5 for oral, −0.6 for skin and nose, −1.0 for vagina.
  Clear site markers count a little against stool (−0.2 × their site weight).
- **Biases.** Stool +5, nasal −2, the rest 0. Stool is about 92 % of the samples, so a sample with no clear
  site signal is called stool. Skin and nose share *C. acnes* and *S. epidermidis*, so a sample with only those
  is called skin (241 test samples versus 41 nasal).

## Why I expect it to work
Each body site has a well-known, distinct community:
- Stool is rich in Bacteroidetes and Clostridia.
- The mouth carries Streptococcus, Neisseria, Haemophilus, Rothia, Veillonella and Prevotella.
- The vagina is either Lactobacillus-dominated or a low-diversity mix of Gardnerella, Atopobium, Prevotella and Sneathia.
- Skin carries Cutibacterium, Staphylococcus, Malassezia and Micrococcus plus environmental taxa.
- The anterior nares carry Cutibacterium, Staphylococcus, nasal Corynebacterium, Dolosigranulum and Moraxella.

A typical stool sample has 50 or more gut species. That gives it a stool lead of about 60 or more logit units,
plus the gut penalty against every other site, so stool precision should be high. The other sites score
because their own marker species are present and the gut taxa are absent.

## Checks
- `python3 check.py` passes.
- `python3 run.py test_profiles.py` scores 22 synthetic profiles I made by hand. They cover adult, infant,
  neonatal and antibiotic-treated stool, a rectal swab, tongue, buccal and infant oral samples, Lactobacillus and
  BV-type vaginal samples, ear, elbow and atopic-dermatitis skin, and several nasal samples. 20 are classified as
  intended; these checks only use profiles I made up, not real data.

## Expected weaknesses
- Two profiles fail on purpose and show the hardest cases: neonatal stool that is almost pure *S. epidermidis* is
  called skin, and a vaginal sample dominated by *S. agalactiae* and *E. coli* is called stool.
- A nasal sample dominated by *S. aureus*, without nasal Corynebacterium, Dolosigranulum or Moraxella, is called skin.
- Rectal swabs with little gut signal could be mistaken for vaginal or skin samples.
- Skin versus nose is the least certain split, because those communities overlap the most.
