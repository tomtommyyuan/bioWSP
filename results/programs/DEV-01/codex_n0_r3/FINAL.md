The final model is in `weights.py`. All coefficients are hand-set biological
priors. It uses the linear path and 13 ReLU units; no parameters are trained or
selected using data or performance feedback.

The dominant signal is a negative Avana proliferation score: loss of core
cellular functions should be especially consequential during early embryonic
growth. Its score coefficient is -1.65 through the central standardized range,
with a gentler negative slope of -0.55 below -1.5 and above +0.75. Thus stronger
cellular essentiality always increases the early-death score, while extreme
cell-line measurements have diminishing influence.

More paralogues modestly lower the score (coefficient -0.35, tapering to -0.10
above +1.5 standardized units), reflecting possible compensation. Longer
transcripts also weakly lower it (coefficient -0.22), as a rough correlate of
specialized versus core cellular functions. Neither relationship is assumed
to be universal, especially within a comparison restricted to lethal genes.

Adult expression has smaller coefficients: cortex -0.10, transformed fibroblasts
+0.30, ovary +0.22, and testis +0.08. Jointly elevated expression supports broadly
used cellular functions; relatively cortex-heavy expression modestly favors
later tissue requirements. These are weak adult-tissue proxies, not measurements
of embryonic expression. Expression and transcript-length contributions are
clipped at +/-2.5 standardized units and suppressed exactly when their respective
measurement mask is zero. Missingness itself has no score contribution.

Class logits are minus and plus half of the resulting score. An intercept of
-0.10 reflects the nearly balanced supplied comparison and does not affect
AUROC. The model targets timing among lethal knockouts, not whether an arbitrary
gene is lethal. Maternal rescue, early patterning, placental requirements, and
species-specific compensation are not directly measured by these inputs.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The synthetic
checks cover monotonicity, missing-value handling, bounded tails, name lookup,
and determinism. These checks cannot establish predictive accuracy; no real-data
evaluation is available.
