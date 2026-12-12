# Hand-written HCD fragment-intensity model: summary

## What the model does
`weights.py` builds a one-hidden-layer ReLU network (H = 45, W0 = 0, b = 0). Every weight is a constant I wrote by
hand or a value derived from one by a fixed rule. Nothing was fitted.

1. **One log-intensity score per ion class.** Each class (y/b × fragment charge 1/2/3) has its own score s(x), a
   linear function of the descriptors, in natural-log units of relative intensity.
2. **Exp via ReLU knots.** Each score goes into 4 ReLU units with knots at s = −2, −1, 0, 1. Their weights make the sum
   a piecewise-linear interpolation of e^s (zero below s = −2, linear above s = 1). Sequence effects therefore act
   multiplicatively, and ions with a low score are predicted as exactly 0. That matters because 63% of real ions are 0.
3. **Gating.** A term of −M (M = 60) inside each ReLU switches a class's units off for ions of any other class, using
   the 0/1 ion-type and charge features. Singly charged ions use separate scores for 2+ precursors (gated on
   precursor_charge == 2) and for ≥3+ precursors. The ≥3+ chain is built exactly: an ungated chain minus a copy of it
   gated on 2+. Charge-2 and charge-3 fragments use one chain each, whose score rises with precursor charge and
   fragment length.
4. **Chemistry encoded in the scores:**
   - **Proline effect:** cleavage N-terminal to Pro is strongly enhanced (+1.7 for y, +0.8 for b), and cleavage
     C-terminal to Pro is suppressed (−1.3).
   - **Aspartic-acid effect:** cleavage after Asp is enhanced, more at 2+ (few mobile protons) than at ≥3+. Glu and His
     are enhanced less, and Ile/Val/Leu slightly.
   - **Gly** lowers cleavage on both sides of it.
   - **Ion-type and size:** y ions dominate. b ions fall off quickly after b2, and Arg, Lys or His inside a b fragment
     raises its intensity.
   - **Basic residues on the other side of the bond** pull charge away from the fragment.
   - **At ≥3+:** short y ions are mostly 1+, long y ions 2+, and long b ions 2+.
   - **Additive clean-up units:** b1 is removed; y1/y2 are damped; y(n−1) is damped, since its partner b1 hardly ever
     forms; ions below m/z ≈ 140 and above ≈ 1500 are lowered.

## Why I expect it to work
Spectrum cosine depends mostly on getting the big peaks roughly right and predicting zeros where nothing is seen. The
y-ion dominance, the proline and aspartate effects, and the charge split by fragment length at higher precursor charge
are the strongest, best-established rules of how protonated peptides fragment under HCD. The exp-like ReLU mapping
puts them together multiplicatively.

## Dev results (all 10 allowed `eval_dev.py` runs)
| # | change | mean cosine | median |
|---|---|---|---|
| 1 | first version | 0.5771 | 0.6099 |
| 2 | b ions raised by +0.7, short y at 3+ lowered, stronger y1/y2 damping | 0.5724 | 0.6029 |
| 3 | b reverted; steeper rise of 2+ y intensity with length | 0.5388 | 0.5618 |
| 4 | flat 2+ y length profile | 0.5792 | 0.6153 |
| 5 | slightly falling 2+ y profile; b ions fall off faster with length | 0.5803 | 0.6136 |
| 6 | residue effects ×1.5 | 0.5707 | 0.5952 |
| 7 | (×1.0) y 2+ fragments −0.7 | 0.5771 | 0.6068 |
| 8 | y 2+ fragments +0.5 | 0.5738 | 0.6094 |
| 9 | y 2+ back to original; residue effects ×0.7 | 0.5802 | 0.6192 |
| 10 | residue effects ×0.85 + y(n−1) damping (**final**) | **0.5834** | **0.6202** |

The final `weights.py` is exactly the run-10 version (sha256 195d260c21e2). It predicts zero for 17.6% of ions.

For comparison, a constant prediction scores 0.392 on the training spectra. My knowledge-based changes plateaued around
0.58, so the dev scores show the main level settings are near their best points, but the rules are coarse. I made
about nine adjustments using dev feedback, so the hidden-test score may be slightly lower than 0.583. `sim.py` is a
helper I used to view predicted spectra for made-up peptides; it is not part of the model.
