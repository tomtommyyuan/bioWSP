# Final model: hand-set "site evidence" linear classifier

`weights.py` builds a **linear** model (no hidden layer). Every weight was set by hand from knowledge of the
human microbiome. Nothing was fit to any data.

## How it works
1. **A site profile for each species.** Each of the 2,075 species gets a 5-number profile: how strongly finding
   it points to stool, oral cavity, skin, vagina or nasal cavity. Profiles are looked up from most to least
   specific:
   - **Species overrides.** For example: *L. crispatus / iners / jensenii*, *Gardnerella*, *Atopobium vaginae*,
     *Sneathia*, BV-associated *Megasphaera*, *Mageeibacillus*, *Prevotella bivia / amnii / timonensis* point to
     vagina. *Cutibacterium acnes*, *Malassezia restricta / globosa*, *Micrococcus*, *Staphylococcus capitis /
     hominis* point to skin. *Corynebacterium accolens / pseudodiphtheriticum*, *Dolosigranulum*, *Moraxella
     catarrhalis / nonliquefaciens* and *S. aureus* point to the nose. Oral streptococci, *Rothia*, *Neisseria*,
     *Haemophilus*, oral *Prevotella / Porphyromonas / Fusobacterium*, *C. matruchotii* and similar point to the
     mouth. Infant-gut taxa (*E. coli*, *Klebsiella*, *Enterococcus*, infant bifidobacteria, *C. perfringens* and
     others) and adult-gut keystone species point to stool.
   - **Genus rules.** These include species filed under a placeholder genus, and any name containing
     `oral_taxon` counts as oral.
   - **Family defaults.** The many gut anaerobes (Lachnospiraceae, Ruminococcaceae, Bacteroidaceae and so on)
     default to stool. Environmental and reagent-contaminant families get weak skin evidence. Animal-only and
     marine taxa get no evidence.
2. **Evidence per site.** With `p = x + 5`, a species scores 0 when absent, about 1 at 0.01% abundance and 5 at
   100%. For each site, `E_site = Σ profile_i[site] · p_i`.
3. **Mixing the evidence into logits.**
   - stool = E_stool − 0.2·E_oral + 0.03·observed_species + 3
   - oral = E_oral − 0.6·E_stool
   - skin / vagina / nasal = own evidence − 0.6·E_stool − 0.3·E_oral (nasal bias −1.5)

   The `+5·ΣW` from the change of variable is folded into `b`.

## Why I expect it to work
- **Stool is 92% of the test set**, so a non-stool call must not come from a few minority-site species found
  inside a gut sample. Each minority logit therefore loses 0.6 × the gut evidence. A normal stool sample has
  dozens of gut species, so its gut evidence is about 50–200 and no minority logit can win. Infant and NICU stool
  has few species, but it still carries *E. coli / Klebsiella / Enterococcus / Bifidobacterium*, which have high
  stool weights.
- **The sites have well-known signatures:**
  - vagina: one dominant *Lactobacillus* (crispatus / iners / jensenii / gasseri) or the BV group
  - skin: *C. acnes* dominance plus *Malassezia*, *Micrococcus* and coagulase-negative staphylococci
  - nose: *C. acnes* and *S. epidermidis* plus the nasal markers *C. accolens*, *Dolosigranulum*, *Moraxella* and
    *S. aureus*
  - mouth: a large, very specific community of streptococci, *Rothia*, *Neisseria*, *Haemophilus*, *Gemella* and
    oral anaerobes

  Species shared by skin and nose (*C. acnes*, *S. epidermidis*, *C. tuberculostearicum*) get similar weights for
  both. The skin/nose call therefore depends on site-specific markers, and when there are none the skin prior
  (more skin samples) wins.
- **Hand-made test cases.** I checked 25 example profiles I built by hand (`test_profiles.py`, run with
  `python3 run.py test_profiles.py`), and all are classified correctly. They cover adult, CRC, infant, NICU and
  rectal-swab stool; tongue, plaque and infant oral samples; skin samples dominated by *C. acnes*, from
  environmental sites, or from atopic dermatitis with *S. aureus*; *Lactobacillus*-dominated and BV vaginal
  samples; and nares samples. `python3 check.py` passes.

## Known weak spots
- Infant oral samples that contain gut bacteria sit close to the stool/oral boundary.
- A nasal sample without nasal-specific markers will be called skin, and an atopic-dermatitis skin sample
  dominated by *S. aureus* is close to the nose boundary.
- A vaginal sample dominated by *E. coli* or *Bifidobacterium* would be called stool.
