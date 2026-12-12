# Final model: hand-set linear glycan score for HCC vs cirrhosis

## What it does
`weights.py` builds a linear model (no hidden layer). Each of the 62 glycan compositions is parsed into its
counts of Hex, HexNAc, dHex and NeuAc. A fixed rule turns those counts into a structural class and a weight `w`
(HCC positive). The model then sets `W0[hcc] = w/2` and `W0[lc] = -w/2`, so `score = w · x + shift`. No number
was fitted to data.

| structural class (from composition) | weight | reasoning |
|---|---|---|
| Triantennary sialylated (HexNAc5, Hex≥6), extra weight when fucosylated, most when difucosylated (`Hex6HexNAc5dHex2NeuAc3`) | +0.45 to +1.6 | More branching and antennary fucose (sialyl-Lewis x) on liver acute-phase proteins in HCC. This is the GlycoHCCTest "NA3Fb" signal. |
| Tetraantennary sialylated (HexNAc6, Hex7), extra weight when fucosylated | +0.4 to +1.05 | Same branching / fucosylation signal |
| Difucosylated biantennary (`Hex5HexNAc4dHex2…`) | +1.0 | Antennary fucosylation |
| Core-fucosylated sialylated biantennary | +0.45 | Fucosylated haptoglobin / AFP-L3-type core fucosylation in HCC |
| High-mannose Man5–Man9, fucosylated sialylated hybrids | +0.15 to +0.3 | Weakly reported increase in HCC |
| Agalactosylated (Hex3HexNAc≥4), most when core-fucosylated and bisected (NGA2F, NGA2FB) | −0.5 to −1.1 | Mostly from IgG/IgA. These rise with cirrhosis severity (the GlycoCirrhoTest signal), and the cirrhosis-only group tends to have more advanced liver disease |
| Monogalactosylated and bisected galactosylated (Hex4HexNAc4/5, Hex5HexNAc5) | −0.15 to −0.7 | Same immunoglobulin / bisecting signal |
| Main A2G2S2 and other plain biantennary glycans | −0.1 to −0.25 | These decrease relative to the rest as branching and fucosylation go up |
| Truncated / paucimannose / other | 0 | No confident direction |

A positive bias of `0.6·‖w‖` shifts the cut-off so that roughly the training share of HCC (about 73%) scores above
0, assuming the inputs are centred. This changes only accuracy, sensitivity and specificity, not AUROC.

## Why I expect it to work
- The score is a weighted contrast that lines up with the two best-replicated serum N-glycome findings in chronic
  liver disease:
  - branched and (antennary) fucosylated glycans go up in HCC;
  - agalactosylated, bisected, core-fucosylated immunoglobulin glycans go up with cirrhosis.
- The inputs are already normalized within each patient, so this contrast measures composition, not concentration.
  It should hold up across measurement centres.
- Many correlated features share the same sign, which averages out noise in any single peak.
- A linear model with weights set by simple rules is unlikely to depend on quirks of any one cohort.

## Checks and limitations
- `python3 check.py` passes: `W0` has shape (2, 62) with 104 nonzero entries. On the checker's random synthetic
  inputs it predicts 55 lc and 45 hcc. That split says nothing about real patients: the inputs are random, and the
  bias was set on the assumption that real scores spread more widely than random ones (correlated inputs).
- `python3 run.py show.py` prints the weight given to each composition. I checked that every glycan lands in the
  intended class.
- Nothing has been scored on real data, so the AUROC is unknown until the hidden test.
- The weights come from published biology, but the size of each effect is a judgement call. The largest open
  question is how much liver disease differs between the HCC and cirrhosis groups in this study. If the cirrhosis
  patients are not more advanced, the negative immunoglobulin-glycan weights will help less.
