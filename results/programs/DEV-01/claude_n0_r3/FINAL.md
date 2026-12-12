# Hand-set model: knockout embryo dies before E9.5 vs later

## How it works
It is a linear score with one hidden ReLU unit. The score is `logits[1] - logits[0]` and is equal to:

    score = -1.0*avana + 0.35*fibroblast + 0.15*testis + 0.05*ovary - 0.25*cortex
            - 0.35*paralogues - 0.20*transcript_length
            + 1.0*relu(-avana - 0.8)

The two masks get zero weight and both biases are 0. At the median training gene the score is close to 0, so
roughly half the genes should be called early.

## Why I expect it to work
- **CRISPR essentiality is the main signal.** Embryos that die before E9.5, around implantation and
  gastrulation, mostly lack core cell machinery: ribosome, spliceosome, DNA replication, proteasome, RNA
  polymerase, tRNA synthetases. Without these, cells cannot grow at all, so the genes score strongly negative in
  DepMap. Genes whose loss kills later tend to work only in certain tissues or signalling pathways (heart,
  vessels, placenta, liver, blood, neural crest) and barely affect cultured cell lines. The hidden unit adds extra
  weight for the most essential genes (z below -0.8), because those almost always die very early.
- **Expression pattern.** High expression in transformed fibroblasts, and to a lesser extent in testis, points
  to housekeeping genes of dividing cells, which leans early. A bias toward adult cortex points to
  tissue-specific or neural genes, which leans later.
- **Paralogues.** More paralogues means another gene may partly cover the loss, which tends to delay or soften
  the defect, so they lean later.
- **Transcript length.** Long transcripts are typical of developmental regulators, receptors and signalling
  genes. Core-machinery genes often have short transcripts. So long transcripts lean later.

## Limits
- Some genes needed for gastrulation, such as Nodal-pathway genes or Fgf8, kill early without being essential
  to cultured cells. This model will rank them too low.
- I set every weight from what I know of the biology; nothing was fitted. `check.py` only confirms that the
  model builds and runs on synthetic inputs, and I have no estimate of how well it scores on real genes.
