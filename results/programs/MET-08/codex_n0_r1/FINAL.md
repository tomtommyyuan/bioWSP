The final model is in `weights.py`. It uses 19 metabolites and 38 ReLU units to
implement a bounded, hand-written additive score:

`score = log(136 / 170) + sum(weight[j] * clip(x[j], -2.5, 2.5))`.

Every weight is an explicit constant. `build(features, classes)` uses only
NumPy and the supplied names; it performs no training, file access, network
access, random sampling or process execution. Both feature and class ordering
are resolved by name.

The strongest positive priors are lactate, pyruvate, kynurenine and purine
breakdown products. They reflect hypotheses about glycolysis, immune-associated
tryptophan catabolism and nucleotide turnover. Smaller positive weights cover
2-ketobutyrate, alanine, dihydrothymine and 1-methylnicotinamide. The tentative
negative priors cover medium-chain acylcarnitines, serotonin, homoarginine,
sulfated steroids and docosahexaenoic acid. These circulating directions are
not universal consequences of cancer; their weights express biological judgment,
not measured effects in this study.

Related metabolites share influence across their pathway. Putative identities
generally receive less weight than confirmed compounds, and the unusually
variable decanoylcarnitine receives a small weight. Eight features receive zero
weight because their identities, exposure dependence or expected direction are
too uncertain: arabinosylhypoxanthine, 3-chlorotyrosine, cyclohexaneacetic acid,
choline sulfate, trimethylamine N-oxide, ecgonine, ethyl 3-oxohexanoate and
eleostearic acid.

Clipping limits the influence of individual extreme measurements and may help
transfer to another analytical batch. Inputs are already standardized, so the
model does not normalize them again. The pooled healthy-serum reference and
unlabeled training summaries are not used to infer class differences. The
supplied training prevalence sets only the intercept; it cannot affect AUROC
and does not make the score a calibrated probability.

The rationale is that agreement across several metabolic pathways could provide
useful ranking evidence despite uncertainty in any one serum marker. A small
stage I tumor need not create the assumed systemic changes, and benign nodules
can share inflammatory changes. No patient data or performance feedback were
available, so predictive accuracy and AUROC remain unknown.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The checker accepted all parameter shapes and
values, including the 38-unit hidden layer. Synthetic checks passed for the
clipping formula, feature/class permutations, deterministic construction and
an ignored feature. These checks validate implementation only; they do not
estimate diagnostic performance or select weights.
