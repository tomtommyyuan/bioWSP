# Hand-set serum N-glycome model: HCC vs cirrhosis

## What the model does
It is a linear model with no hidden layer. Each glycan composition name is parsed into its Hex, HexNAc, dHex and NeuAc
counts. A rule in `weights.py` (`_weight`) then gives the composition a prior weight based on its structural class:

| Structural class | Prior weight | Rationale |
|---|---|---|
| Tri-/tetra-antennary, fully galactosylated (Hex6HexNAc5, Hex7HexNAc6), fucosylated | strongest + (+1.0, +1.2 for dHex2) | GnT-V branching and sialyl-Lewis-x / core fucosylation of liver-derived acute-phase proteins (haptoglobin, α1-antitrypsin, AGP) rise in HCC; the GlycoHCCTest marker NA3Fb is higher in HCC than in cirrhosis |
| Biantennary with two fucoses (Hex5HexNAc4dHex2±NeuAc) | +1.0 | antennary (Lewis-type) plus core fucose: tumour-associated |
| Non-fucosylated tri-/tetra-antennary | +0.6 (+0.3 if asialo) | branching |
| Oligomannose Man5/Man6 (others +0.15) | +0.3 | high-mannose glycans reported raised in HCC serum |
| Fucosylated sialylated hybrid glycans | small + | |
| Core-fucosylated sialylated biantennary | ≈0 | mixed sources: haptoglobin (up in HCC) and IgG |
| Main A2G2S2 and asialo G2F | −0.3 | displaced in relative terms by branching; G2F is mostly IgG |
| Agalactosylated or monogalactosylated, and bisected (IgG-type: G0F, G1F, G0FB, Hex5HexNAc5dHex1, …) | − (−0.8 if core-fucosylated and asialo) | hypergammaglobulinaemia and GnT-III bisection are typical of cirrhosis (GlycoCirrhoTest marker NGA2FB); the GlycoHCCTest ratio is NA3Fb/NGA2FB |

I then centred the weights to sum to zero. The inputs are normalized within each patient, so they are compositional,
and centring makes the score a contrast between glycan classes. I scaled the weights to a moderate size and split
them antisymmetrically between the two logits. The score is in effect a broad, multi-glycan version of the published
log(NA3Fb / NGA2FB) idea: branched and fucosylated liver-type glycans against IgG-type agalactosylated and bisected
glycans. A small positive bias (+0.5 on the score) moves the threshold toward HCC, since about 73% of the training
patients have HCC. The bias only affects accuracy, sensitivity and specificity; it does not change the AUROC.

## Why I expect it to work
- The two biological signals behind it, more branching and fucosylation in HCC and the IgG-glycan shift in cirrhosis,
  have been replicated in several MALDI and DSA-FACE serum N-glycome studies.
- Many correlated glycans share each weight, so no single noisy peak drives the score. Centre-specific scaling also
  matters less because only the ranking across patients counts, which should help it hold up on the external cohort.

## Limitations
- None of the weights was checked against data; the only checks were `check.py` and printing the weights.
- The separation between HCC and cirrhosis from glycans alone is modest in the literature, because most HCC
  patients also have cirrhosis. The test AUROC will probably be well above 0.5 but far from perfect.
- The bias was set by judgement, so the accuracy and sensitivity/specificity split at score > 0 are less certain than
  the ranking.
