# Final model: hand-set site-affinity scores plus vaginal "dominance" units

## What the model does
`weights.py` gives every one of the 2,075 MetaPhlAn3 species a hand-written affinity vector over the five sites
(stool, oralcavity, skin, vagina, nasalcavity). These come from published knowledge of where each taxon lives.
Nothing was fitted.

- **Linear part (W0, b).** The logit of a site is `sum_i affinity[site, i] * (x_i + 5) + prior[site]`.
  - `x_i + 5` is 0 for an absent species, about 1 at 0.01 %, about 3 at 1 % and about 5 when the species dominates. So each detected species adds evidence in proportion to its log-abundance. The constant `5 * sum(affinity)` is folded into `b`.
  - Affinities are set by genus defaults (about 550 genera sorted into gut, oral, skin/nasal, environmental/contaminant, food and vaginal/urogenital groups). Several hundred species overrides follow, for example:
    - Gut: *Bacteroides*, *Faecalibacterium*, Lachnospiraceae, Ruminococcaceae, *Alistipes*, *Akkermansia*, *M. smithii*, gut Bifidobacteria, all `_CAG_` metagenomic species.
    - Oral: *Neisseria*, *Rothia*, *Actinomyces*, oral *Prevotella*, *Porphyromonas*, *Fusobacterium*, *Leptotrichia*, *Capnocytophaga*, *Haemophilus*, oral streptococci, *C. matruchotii*, oral *Treponema*/*Campylobacter*/*Eubacterium*, every `oral_taxon`.
    - Skin: *C. acnes*, *Malassezia*, *Micrococcus*, *Kocuria*, *Dermacoccus*, *Lawsonella*, *M. osloensis*, skin staphylococci and corynebacteria, ear taxa (*Alloiococcus*, *C. otitidis*, *S. auricularis*). Environmental/kit-contaminant genera get a small skin weight.
    - Nasal: *C. accolens*, *C. pseudodiphtheriticum*, *Dolosigranulum pigrum*, *M. catarrhalis*/*nonliquefaciens*, and *S. aureus* (counted for both skin and nose).
    - Vagina: *L. crispatus*/*iners*/*jensenii*/*gasseri*, *Gardnerella*, *A. vaginae*, BV anaerobes, *Mycoplasma hominis*, *Ureaplasma*.
- **Hidden layer (H = 13).** Each unit is `relu(x_i + 1.3)` for one vaginal taxon. It switches on only when that taxon is above about 5 % of the profile, and it adds a large vaginal logit. Vaginal communities are dominated by one *Lactobacillus* or by *Gardnerella* or a BV anaerobe. Stool, especially the 923 rectal swabs, carries these taxa only at trace levels, so the large vaginal evidence needs dominance, not mere presence.
- **Priors.** stool +4, skin +0.5, oral 0, vagina 0, nasal −0.5.
  - Stool is 92 % of the test set, and every false positive in a small class hurts that class's F1 a lot. So stool is the default when evidence is weak.
  - Skin is favoured over nasal when only *C. acnes*/*S. epidermidis* are present, because skin has six times more samples.

## Why I expect it to work
- **The sites barely overlap.** At species level the five sites have largely disjoint core communities. A real stool sample has dozens of detected gut anaerobes, so its stool logit (about 100+) dwarfs everything else. Oral samples likewise carry dozens of strictly oral taxa.
- **Known traps get explicit handling:**
  - Infant and preterm stool (E. coli, *Klebsiella*, *Enterococcus*, Bifidobacteria, staphylococci, oral streptococci): the gut "anchor" species get high stool weights. Oral species that also colonise the neonatal gut get reduced oral weights.
  - Rectal swabs with perineal or vaginal anaerobes (*Finegoldia*, *Anaerococcus*, *Peptoniphilus*, *P. bivia*): these get only small weights, and the dominance units stop trace lactobacilli from causing a vaginal call.
  - Skin vs. nose: the call rests on the few taxa that really separate them (nasal *Corynebacterium* species, *Dolosigranulum*, *Moraxella* vs. *Malassezia*, *Micrococcus* and environmental taxa).

## How it was checked
- **`check.py`:** passes; the shapes and values are valid.
- **`test_synth.py`:** I scored 24 synthetic profiles that I wrote by hand, covering typical and hard cases for every site. All 24 come out as the intended site.
  - Adult, infant, preterm and C-section neonatal stool, plus rectal swabs with vaginal contamination.
  - Tongue, plaque, saliva and infant oral samples.
  - Retroauricular, atopic-dermatitis and elbow skin.
  - Nares with and without *C. accolens*.
  - *crispatus*, *iners* and *gasseri* vaginal communities, plus BV and *Bifidobacterium*-dominated vaginal samples.
- **Tight margins:** some cases pass only narrowly, notably neonatal stool rich in oral streptococci, *gasseri*- and *Bifidobacterium*-dominated vaginal samples, and nares with only *C. acnes*. Those are where I expect most of the real errors.
- **No real data:** none was available, so the hidden-test performance is unknown.
