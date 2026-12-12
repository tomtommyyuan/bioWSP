# Final model

**What it is:** a linear model. The score is a weighted sum of the 27 standardized metabolite values plus a small
negative bias. Each weight is a hand-set log-odds prior: positive means the metabolite points to stage I
adenocarcinoma, negative means it points to a benign nodule. There is no hidden layer. No data were seen and nothing
was fitted. `python3 check.py` passes.

**The weights and why:**
- **Glycolysis spill-over (Warburg effect), up in cancer:** pyruvate +0.35, lactate +0.35, 2-ketobutyrate +0.25,
  alanine +0.10.
- **Purine and pyrimidine turnover, up in cancer:** hypoxanthine +0.25, xanthine +0.20, arabinosylhypoxanthine +0.10,
  dihydrothymine +0.15.
- **Tryptophan pathway:** kynurenine +0.40. Lung tumours activate the IDO/TDO enzymes, which raises kynurenine.
  Serotonin −0.20, because tryptophan is drawn away from it.
- **1-Methylnicotinamide +0.30:** the enzyme that makes it (NNMT) is over-expressed in many carcinomas.
- **3-Chlorotyrosine +0.15:** a marker of inflammation and oxidative stress.
- **Lower in cancer:** homoarginine −0.25, and the sulfated adrenal steroids pregnenolone sulfate and
  17-hydroxypregnenolone sulfate −0.25 each.
- **Weak priors:** the medium-chain acylcarnitines get small positive weights of 0.05 to 0.08, spread over the five
  correlated features. C10 gets the smallest because its distribution has a heavy lower tail. TMAO gets +0.08 and DHA
  −0.10.
- **Weight 0:** choline sulfate, cyclohexaneacetic acid, ecgonine, ethyl 3-oxohexanoate and eleostearic acid. Their
  identities are only putative or likely come from diet, so I had no reliable prior for their direction.

**Why I expect it to work:** the 27 metabolites were chosen because they differ between the two classes. The main
risk is that I get a direction wrong. To limit that, the model leans on pathways with well-documented changes in early
lung cancer: glycolysis, purine turnover, kynurenine and NNMT. Keeping the weights small and spread out means no
single feature, a misannotated one or one shifted by the later analytical batch, decides the ranking. Only the ranking
matters for AUROC, so the overall size of the weights does not matter.

**Limits:**
- I am not sure of the direction of the acylcarnitines, the steroid sulfates or DHA in this cohort. Those weights could
  be wrong.
- The study chose the 27 features by penalised regression. In a joint model like that, a feature's sign can differ
  from its effect on its own, and I could not take that into account.
- The bias (−0.12 on each logit, so −0.24 on the score) only moves the score > 0 cut-off toward benign, to reflect the
  44% share of cancers in training. It does not affect the AUROC.
