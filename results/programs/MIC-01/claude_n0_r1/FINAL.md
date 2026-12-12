# Hand-written CRC vs control classifier (stool shotgun metagenomics, MetaPhlAn3)

## What the model does
A linear model with no hidden layer. Every weight was set by hand; nothing was trained.

    score = sum_i w_i * (x_i + 5) + OFFSET      (OFFSET = -1)

Here `x_i = log10(abundance + 1e-5)`. A species that was not detected therefore adds 0. A detected species adds
`w_i` times how far its log10 abundance sits above the detection floor. This is put into `W0`/`b` as
`logits = ±score/2`, so `logits[1] - logits[0] = score`. Species are looked up by their `s__` name in
`features.txt`. A test script confirmed that all 80 listed species are present in the feature list.

- **Positive weights (about 60 species): the oral and anaerobic "CRC consortium".** Shotgun meta-analyses report
  these as enriched in CRC across many countries (Zeller 2014, Feng 2015, Yu 2017, Wirbel 2019, Thomas 2019,
  Yachida 2019). The largest weights (0.6–1.0 per log10 unit) go to *Fusobacterium nucleatum*, *Parvimonas micra*,
  *Peptostreptococcus stomatis*/*anaerobius*, *Gemella morbillorum*, *Porphyromonas asaccharolytica*,
  *Dialister pneumosintes*, *Solobacterium moorei*, *Prevotella intermedia* and *Clostridium symbiosum*.
  Medium weights go to *Hungatella hathewayi*, *Porphyromonas uenonis*/*somerae*/*endodontalis*, related
  *Fusobacterium* and *Parvimonas* taxa, *Anaerococcus*, *Peptoniphilus*, *Eikenella*, oral *Campylobacter*,
  *Filifactor*, *Treponema denticola*, *Streptococcus anginosus* group and *Bacteroides fragilis*. Small weights go
  to gut residents linked to sulfide, bile acids or mucin: *Bilophila*, *C. clostridioforme*, *E. coli*,
  *Akkermansia* and *M. smithii*.
- **Negative weights (19 species): taxa depleted in CRC.** These are *Streptococcus thermophilus*,
  *Gordonibacter pamelaeae*, *Bifidobacterium catenulatum*, *Clostridium butyricum* and other dairy or lactic
  bacteria. They also include fibre-fermenting butyrate producers (*E. rectale*, *E. eligens*, *E. ventriosum*,
  *Roseburia*, *Faecalibacterium*, *Coprococcus*, …). These get small weights because their abundance varies a lot
  with country and diet.
- Shannon diversity and observed species count are not used (weight 0). Their link to CRC is weak and changes
  from study to study.

## Why I expect it to work
The most reproducible signal across CRC cohorts is oral-type anaerobic pathobionts appearing in stool. They are
rare in controls and present in a large share of cancers. When these species are detected, the score rises with
both how many there are and how abundant they are. Most of the weight sits on that cross-study core, and the
diet-dependent commensals get little weight. So the ranking should carry over to a study it has never seen.
Published leave-one-study-out models built on these markers reach an AUROC of about 0.75–0.85. I would expect a
hand-weighted version to land somewhat below that, perhaps around 0.7–0.8.

The offset was chosen by rough reasoning about a typical control profile, not tuned on data. So the accuracy,
sensitivity and specificity at the threshold of 0 are less certain than the AUROC, which ignores the threshold.
