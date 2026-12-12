# Hand-written lineage classifier from promoter methylation

## What the model does
- It uses a hidden layer with 31 ReLU units. Each unit detects one sorted cell type: lung alveolar, airway ciliated,
  hepatocyte, acinar, colon, small intestine, stomach, kidney, urothelium, prostate, squamous, salivary, breast and
  female-tract epithelium; endothelium; B, T and NK cells; granulocytes, monocytes/macrophages and erythroid
  progenitors; fibroblasts, smooth muscle, adipocytes and osteoblasts; oligodendrocytes and neurons; islet and
  enteroendocrine cells; cardiomyocytes and skeletal muscle.
- Each unit looks at 2–6 marker genes (from the panel) that are specifically expressed in that cell type. For each
  marker it computes a normalised hypomethylation score `d = (median − x) / max(median − p1, 0.2)`, using the
  label-free training median and 1st percentile given in TASK.md. So `d ≈ 0` means the promoter sits at its usual
  (methylated) level, and `d ≈ 1` means it is as unmethylated as the lowest training samples. The unit takes the
  mean `d` over its markers, subtracts a threshold (0.3, or 0.25–0.4 for a few units) and applies ReLU.
- Each lineage's logit is the sum of its units, times an output weight (1.0 for epithelium, 1.2–1.3 for the other
  lineages, which have fewer units). The linear term `W0` is zero. Epithelium gets a +0.02 bias, so a sample where
  no unit fires goes to epithelium. That is the class with the most cell types the panel does not cover (thyroid,
  pancreatic duct, basal breast, podocytes).
- Some markers are shared between lineages, so a few units also have negative inputs:
  - The adipocyte unit (FABP4) is penalised by the endothelial markers CD300LG, MMRN1 and SELE. FABP4 is
    hypomethylated in both cell types.
  - The T-cell unit is penalised by the myeloid markers CD177, FPR2 and TREM2.

## Why I expect it to work
- Active promoters of cell-type-specific genes are unmethylated in the cells that express them and methylated
  elsewhere. Most markers I chose show a wide training range: a high median with a low 1st percentile. That fits a
  promoter that is methylated in most samples and unmethylated in a minority cell type.
- Each detector averages several markers and then applies a threshold, so noise in a single promoter, or values
  filled in with the training mean, rarely makes a unit fire.
- Each lineage is a union of cell types, which the ReLU-then-sum structure represents naturally.

## Testing done
- `python3 check.py` passes.
- `test_sim.py` builds artificial profiles: every feature at its training median plus noise, with one detector's
  markers set near their 1st percentile. All 31 profiles were classified into the intended lineage. This only checks
  that the wiring is right. It says nothing about accuracy on real data.

## Known weaknesses
- The panel has no good pan-T-cell promoter. The T-cell unit relies on TRAF1, PTCRA and TCR V-gene promoters, and I
  am unsure how these behave in mature T cells.
- The neuron unit (GRIP1, PCDH15) and the smooth-muscle unit (KCNMB1) rest on few, weak markers.
- Any cell type whose markers fail would fall back to epithelium.
- No real data was seen, so the thresholds are guesses.
