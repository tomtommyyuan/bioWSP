# Final model

**What it is:** a hand-set linear score with no hidden layer:
`score = sum_j w_j * x_j - 0.2`. I split `w` evenly across the two logits, so the cancer logit gets +w/2 and the benign logit gets −w/2. No weight comes from data. Each one is a prior from the biology of early lung cancer, and its size shows how confident I am in it.

**Direction of each signal (positive means it points to adenocarcinoma):**
- **Glycolysis and hypoxia (Warburg effect):** lactate +0.50, pyruvate +0.40, 2-ketobutyrate +0.30, alanine +0.25.
- **Purine and pyrimidine turnover:** hypoxanthine +0.30, xanthine +0.25, arabinosylhypoxanthine (an inosine-like compound) +0.15, dihydrothymine +0.15.
- **Tryptophan pathway:** the tumour enzyme IDO1 raises kynurenine, so kynurenine gets +0.45. Serotonin gets −0.20.
- **Tumour enzyme NNMT and choline/amine metabolites:** 1-methylnicotinamide +0.30, TMAO +0.10, choline sulfate +0.05.
- **Inflammation:** 3-chlorotyrosine, a marker of myeloperoxidase activity, +0.25.
- **Signals pointing to a benign nodule:**
  - The sulfated pregnane steroids, which fall with illness and stress: pregnenolone sulfate −0.40, 17-OH-pregnenolone sulfate −0.35.
  - Homoarginine −0.30.
  - The omega-3 and polyunsaturated fatty acids DHA −0.30 and C18:3 −0.15.
- **Weak, uncertain priors:** the five medium-chain acylcarnitines get small negative weights (−0.08 to −0.10).
- **Set to zero:** cyclohexaneacetic acid, ecgonine and ethyl 3-oxohexanoate. These have only putative identities and I have no clear prior for them.

**Why I expect it to work:**
- The 27 metabolites were chosen because their levels differed between the two classes, so most carry real signal.
- I spread modest weights over many signals that point the same way biologically. That should rank patients better than chance even where my guess for a single metabolite's direction is wrong.
- A sparse, small-weighted linear model is robust to the shift to a new hospital and batch. The measurements are already normalised to a pooled reference serum in each batch, which reduces batch effects.
- I kept the model linear because I had no basis for picking interactions. A hidden layer would only add weights I couldn't justify.

**Limits:**
- Nothing has been scored against real data; `python3 check.py` only confirmed the shapes and that the model runs on synthetic inputs.
- I could not check any direction against the study's results, and some of the weights may have the wrong sign.
- Stage I tumours are small, so I expect the metabolic signals to be weak.
- The 0.44 prevalence only sets the −0.2 offset. That changes the accuracy, sensitivity and specificity at score > 0, but not the AUROC.
