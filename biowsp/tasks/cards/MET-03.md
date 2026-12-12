# Task: hand-write a model that tells a blood sample taken after exhaustive exercise from one taken at rest

Write, by hand, the weights of a small model that scores whether a blood sample was taken just after an exhaustive
exercise test or at rest before it, from the concentrations of 165 metabolites in the sample. The model is never
trained: you set every weight yourself, from what you know about how acute exercise changes blood metabolites.

## Data (you never see it)
- Healthy adults aged 18 to 38, women and men, most of them regularly active, who performed a cardiopulmonary exercise
  test on a cycle ergometer: 3 minutes without load, then a load rising by 15 or 20 watts per minute until exhaustion
  (Metabolomics Workbench study ST003662, University of Vienna).
- A drop of capillary whole blood (10 microlitres) was taken on a volumetric microsampling tip and dried, once in the
  resting phase before the test and once one minute after exhaustion. One item is one such sample; a participant
  gave two.
- Label: when the sample was taken, as recorded at collection. 1 `after_exercise`: one minute after exhaustion;
  0 `before_exercise`: at rest before the test. Of the 104 training samples, 52 are
  `after_exercise`.
- Classes, in the order of `classes.txt`: 0 `before_exercise`, 1 `after_exercise`.
- The hidden test set has 102 samples of 51 other participants. Both samples
  of a participant are always in the same set; participants were set apart by a hash of their number.
{{#dev}}
- A dev set of 36 samples of 18 other participants can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 165 numbers per sample, in the order of `features.txt`: one per metabolite of a targeted
  panel, quantified with isotopically labelled internal standards by liquid chromatography and high-resolution mass
  spectrometry (a HILIC and a reversed-phase separation in one run) and deposited as a concentration in micromoles
  per litre of whole blood. Names and concentrations are as deposited.
- Scale: for metabolite j with concentration c, `x[j] = (log2(c) - m_j) / s_j`, where `m_j` and `s_j` are the mean and
  the standard deviation of `log2(c)` over the training samples in which the metabolite was quantified, samples taken
  before and after exercise together. So `x[j] = 0` is the typical concentration given in the table, and one unit of
  `x[j]` is `s_j` doublings of the concentration (a metabolite that doubles moves by `1 / s_j`).
- Not quantified: 15% of the training values. A metabolite without a value in a
  sample is given the training median of its `x[j]`, a value near 0, so a metabolite that was not quantified looks
  like one at its usual level. The source states no detection limit.

| feature | compound (RefMet name) | KEGG | separation | typical concentration, umol/L | s (doublings) | quantified in training samples | typical x (1st to 99th percentile, training samples) |
|---|---|---|---|---|---|---|---|
| 1,5-Anhydroglucitol | 1,5-Anhydrosorbitol | C07326 | HILIC | 77.3 | 1.90 | 87% | -2.7 to 1.4 |
| 2-Hydroxybutyric_acid | 2-Hydroxybutyric acid | C05984 | HILIC | 26.5 | 0.71 | 100% | -2.3 to 3.1 |
| 2-Phosphoglyceric_acid | 2-Phosphoglyceric acid | - | HILIC | 1.04 | 1.11 | 100% | -1.5 to 3.6 |
| 3'-AMP | 3'-AMP | C01367 | HILIC | 0.857 | 2.08 | 21% | -1.4 to 1.5 |
| 3-Hydroxybutyric_acid | 3-Hydroxybutyric acid | - | HILIC | 575 | 0.60 | 100% | -1.9 to 2.0 |
| 4-Hydroxy-proline | cis-4-Hydroxyproline | - | HILIC | 1.58 | 0.59 | 100% | -1.9 to 2.2 |
| 5'-AMP | AMP | C00020 | HILIC | 27 | 0.63 | 100% | -2.6 to 1.8 |
| 5'-Methylthioadenosine | 5'-Methylthioadenosine | C00170 | HILIC | 0.404 | 0.61 | 100% | -2.4 to 1.9 |
| Acetylputrescine | N-Acetylputrescine | - | HILIC | 2.41 | 0.86 | 100% | -2.8 to 1.5 |
| Adenine | Adenine | C00147 | HILIC | 0.142 | 0.93 | 100% | -2.3 to 1.3 |
| Alanine | Alanine | C01401 | HILIC | 355 | 0.43 | 100% | -1.8 to 2.6 |
| Aminoadipic_acid | Aminoadipic acid | C00956 | HILIC | 1.2 | 0.95 | 96% | -2.1 to 2.3 |
| Arabinose | Arabinose | - | HILIC | 0.475 | 1.03 | 89% | -2.2 to 1.2 |
| Argininosuccinic_acid | Argininosuccinic acid | C03406 | HILIC | 0.136 | 1.00 | 94% | -1.8 to 2.3 |
| Asparagine | Asparagine | C00152 | HILIC | 26 | 0.36 | 100% | -2.1 to 2.4 |
| CAR_2:0 | CAR 2:0 | - | HILIC | 4.16 | 0.66 | 93% | -1.7 to 5.1 |
| CAR_4:0 | CAR 4:0 | C02862 | HILIC | 0.155 | 0.61 | 100% | -2.2 to 2.0 |
| CAR_4:0;O | CAR 4:0;OH | - | HILIC | 0.0283 | 0.43 | 65% | -1.2 to 2.9 |
| CAR_4:1;O2 | CAR DC4:0 | - | HILIC | 0.0312 | 0.50 | 72% | -1.2 to 2.3 |
| CAR_5:0 | CAR 5:0 | - | HILIC | 0.0653 | 0.63 | 100% | -1.9 to 3.1 |
| CAR_5:0;O | CAR 5:0;OH | - | HILIC | 0.0557 | 0.70 | 100% | -1.8 to 2.5 |
| CAR_6:0 | CAR 6:0 | - | HILIC | 0.0237 | 0.21 | 11% | -0.9 to 0.9 |
| Cadaverine | Cadaverine | C01672 | HILIC | 0.517 | 0.80 | 96% | -1.5 to 2.5 |
| Carnitine | Carnitine | C00318 | HILIC | 12.8 | 0.37 | 100% | -2.7 to 1.8 |
| Citric_acid | Citric acid | C00158 | HILIC | 257 | 0.45 | 100% | -2.6 to 1.4 |
| Creatine | Creatine | C00300 | HILIC | 330 | 0.46 | 100% | -2.2 to 2.6 |
| Creatinine | Creatinine | C00791 | HILIC | 28.3 | 1.09 | 100% | -1.7 to 1.6 |
| Cysteic_acid | Cysteic acid | - | HILIC | 3.58 | 1.47 | 98% | -1.9 to 3.0 |
| Cytidine | Cytidine | C00475 | HILIC | 0.0876 | 1.27 | 73% | -1.6 to 2.5 |
| Cytosine | Cytosine | C00380 | HILIC | 0.0529 | 0.74 | 70% | -1.9 to 1.6 |
| Dopamine | Dopamine | C03758 | HILIC | 74.4 | 1.86 | 86% | -3.1 to 0.9 |
| GABA | gamma-Aminobutyric acid | C00334 | HILIC | 29 | 0.35 | 100% | -2.4 to 1.9 |
| GHS,_Glutathione_reduced | Glutathione | C00051 | HILIC | 0.176 | 1.33 | 39% | -1.7 to 1.4 |
| GSSG,_Glutathione_oxidized | Oxidized glutathione | C00127 | HILIC | 331 | 0.97 | 82% | -1.6 to 2.0 |
| Glucono-1,5-Lactone | Gluconolactone | - | HILIC | 0.904 | 0.71 | 99% | -2.6 to 3.3 |
| Glucose | Glucose | C00221 | HILIC | 2.03e+03 | 0.91 | 100% | -1.9 to 1.7 |
| Glutamate | Glutamic acid | C00025 | HILIC | 107 | 0.30 | 100% | -2.1 to 2.3 |
| Glutamine | Glutamine | C00064 | HILIC | 255 | 0.30 | 100% | -2.2 to 2.0 |
| Glycerophosphocholine | sn-Glycero-3-phosphocholine | C00670 | HILIC | 0.491 | 0.58 | 100% | -1.6 to 3.1 |
| Glycine | Glycine | C00037 | HILIC | 183 | 0.46 | 100% | -2.0 to 2.1 |
| Guanidineacetic_acid | Guanidoacetic acid | C00581 | HILIC | 2.15 | 0.54 | 100% | -2.4 to 2.3 |
| Guanine | Guanine | C00242 | HILIC | 0.488 | 0.60 | 100% | -1.9 to 2.3 |
| Histidine | Histidine | C00135 | HILIC | 51 | 0.44 | 100% | -1.8 to 3.1 |
| Homoserine | Homoserine | C00263 | HILIC | 3.03 | 0.53 | 100% | -1.7 to 2.3 |
| Hydroxydopamine | Hydroxydopamine | - | HILIC | 0.411 | 0.99 | 100% | -2.1 to 1.4 |
| Hypoxanthine | Hypoxanthine | C00262 | HILIC | 1.75 | 0.91 | 100% | -1.8 to 2.2 |
| Inosine | Inosine | C00294 | HILIC | 1.62 | 1.14 | 93% | -2.5 to 1.9 |
| Inositol | Inositol | C06153 | HILIC | 21.1 | 0.63 | 100% | -2.1 to 2.1 |
| Isoleucine | Isoleucine | C00407 | HILIC | 37 | 0.39 | 100% | -2.5 to 1.6 |
| Ketamine | Ketamine | - | HILIC | 0.0489 | 0.24 | 41% | -1.2 to 1.7 |
| Kynurenine | Kynurenine | C00328 | HILIC | 1.48 | 0.56 | 100% | -2.2 to 2.0 |
| Lactic_acid | Lactic acid | C00186 | HILIC | 3.64e+03 | 2.33 | 87% | -2.5 to 1.4 |
| Lactose | Lactose | - | HILIC | 0.506 | 0.84 | 97% | -1.5 to 3.6 |
| Leucine | Leucine | C00123 | HILIC | 79.7 | 0.42 | 100% | -2.5 to 2.3 |
| Mannitol | Mannitol | C00392 | HILIC | 6.93 | 0.82 | 100% | -1.8 to 2.7 |
| Mannitol-1-phosphate | Mannitol 1-phosphate | C00644 | HILIC | 5.91 | 1.49 | 85% | -2.8 to 1.7 |
| Mevalonic_acid | Mevalonic acid | C00418 | HILIC | 0.259 | 1.02 | 100% | -2.8 to 1.9 |
| N-Acetylserine | N-Acetylserine | - | HILIC | 103 | 0.30 | 100% | -1.9 to 2.3 |
| N-Methylhydantoin | N-Methylhydantoin | C02565 | HILIC | 27.8 | 0.43 | 100% | -1.7 to 2.4 |
| N4-Acetylcytidine | N4-Acetylcytidine | - | HILIC | 0.735 | 1.37 | 89% | -2.1 to 1.7 |
| NAD+ | NAD | C00003 | HILIC | 3.82 | 0.43 | 100% | -1.9 to 1.9 |
| NADP+ | NADP | C00006 | HILIC | 2.43 | 0.67 | 90% | -1.7 to 2.5 |
| Nicotinamide | Niacinamide | C00153 | HILIC | 8.5 | 0.74 | 100% | -2.4 to 2.0 |
| Nicotine | Nicotine | C00745 | HILIC | 177 | 0.85 | 100% | -1.9 to 1.1 |
| Nicotinic_acid_adenine_dinucleotide | Nicotinic acid adenine dinucleotide | - | HILIC | 0.168 | 0.75 | 97% | -2.3 to 1.8 |
| Ophthalmic_acid | Ophthalmic acid | - | HILIC | 1.15 | 0.53 | 100% | -2.3 to 2.4 |
| Ornithine | Ornithine | C00077 | HILIC | 45.5 | 0.50 | 100% | -2.0 to 2.3 |
| Oxalic_acid | Oxalic acid | C00209 | HILIC | 5.29 | 1.81 | 90% | -1.5 to 2.2 |
| Pantothenic_acid | Pantothenic acid | C00864 | HILIC | 0.247 | 0.54 | 100% | -1.8 to 2.4 |
| Phenylalanine | Phenylalanine | C00079 | HILIC | 35.6 | 0.35 | 100% | -2.6 to 2.2 |
| Phosphocholine | Choline phosphate | C00588 | HILIC | 44.3 | 0.44 | 100% | -2.2 to 1.8 |
| Phosphocreatine | Phosphocreatine | C02305 | HILIC | 1.65 | 0.43 | 100% | -1.6 to 2.8 |
| Proline | Proline | C00148 | HILIC | 130 | 0.49 | 100% | -2.3 to 1.8 |
| Pseudouridine | Pseudouridine | C02067 | HILIC | 3.27 | 0.65 | 100% | -1.7 to 2.4 |
| Pyruvic_acid | Pyruvic acid | C00022 | HILIC | 60.9 | 1.49 | 100% | -2.1 to 1.8 |
| Rhamnose | Rhamnose | - | HILIC | 0.26 | 0.67 | 90% | -1.9 to 1.9 |
| S-Adenosylmethionine | S-Adenosylmethionine | C00019 | HILIC | 0.777 | 1.09 | 94% | -2.3 to 2.2 |
| Spermidine | Spermidine | C00315 | HILIC | 5.43 | 1.06 | 100% | -2.3 to 2.4 |
| Spermine | Spermine | C00750 | HILIC | 41.3 | 2.78 | 100% | -1.9 to 1.8 |
| Thiamine | Thiamine | C00378 | HILIC | 0.0661 | 0.48 | 11% | -1.0 to 1.3 |
| Threonine | Threonine | C00188 | HILIC | 71.5 | 0.40 | 100% | -2.6 to 2.4 |
| UMP | UMP | C00105 | HILIC | 1.47 | 1.06 | 100% | -2.5 to 1.4 |
| Uracil | Uracil | C00106 | HILIC | 0.0588 | 0.91 | 61% | -1.7 to 1.8 |
| Urea | Urea | C00086 | HILIC | 7.8e+03 | 0.69 | 100% | -1.2 to 2.2 |
| Ureidosuccinic_acid | N-Carbamoylaspartic acid | C00438 | HILIC | 0.485 | 0.66 | 79% | -1.7 to 2.3 |
| Uridine | Uridine | C00299 | HILIC | 1.87 | 0.44 | 100% | -1.5 to 3.9 |
| Xanthine | Xanthine | C00385 | HILIC | 1.07 | 1.04 | 100% | -1.6 to 2.6 |
| pyridoxine | Pyridoxine | C00314 | HILIC | 0.0263 | 0.33 | 26% | -1.1 to 2.1 |
| 2,3-Dihydroxyisovaleric_acid | 2,3-Dihydroxyisovaleric acid | - | reversed phase | 0.0855 | 1.23 | 42% | -1.5 to 1.7 |
| 3-_carboxy-4-methyl-5-propyl-2-furanpropanoic_acid | 3-Carboxy-4-methyl-5-propyl-2-furanpropanoic acid | - | reversed phase | 1.65 | 2.28 | 88% | -2.0 to 2.4 |
| 3-Methyl-2-Oxovaleric_acid | 3-Methyl-2-oxovaleric acid | - | reversed phase | 265 | 0.55 | 100% | -1.9 to 2.9 |
| 3-Phosphoglyceric_acid | 3-Phosphoglyceric acid | C00197 | reversed phase | 18.2 | 1.59 | 100% | -2.1 to 1.4 |
| 5-Methyluridine | Ribothymidine | - | reversed phase | 0.148 | 0.51 | 44% | -1.1 to 2.7 |
| 6-Phosphogluconic_acid | 6-Phosphogluconic acid | C00345 | reversed phase | 0.477 | 0.63 | 100% | -2.5 to 1.9 |
| ADP | ADP | C00008 | reversed phase | 52.6 | 0.43 | 100% | -2.2 to 2.0 |
| ATP | ATP | C00002 | reversed phase | 85.2 | 0.54 | 73% | -1.9 to 1.7 |
| Acetoacetic_acid | Acetoacetic acid | C00164 | reversed phase | 9.95 | 0.82 | 100% | -2.1 to 1.7 |
| Adenosine | Adenosine | C00212 | reversed phase | 0.246 | 1.34 | 46% | -1.9 to 1.8 |
| Allantoin | Allantoin | C01551 | reversed phase | 7.48 | 0.63 | 98% | -1.9 to 2.5 |
| Arginine | Arginine | C00062 | reversed phase | 18.3 | 0.75 | 100% | -2.4 to 2.4 |
| Ascorbic_acid | Vitamin C | C01041 | reversed phase | 1.16 | 1.02 | 99% | -2.7 to 2.3 |
| Aspartic_acid | Aspartic acid | C00049 | reversed phase | 62.5 | 0.59 | 100% | -2.3 to 2.0 |
| Betaine | Betaine | - | reversed phase | 23.3 | 0.70 | 98% | -2.0 to 2.8 |
| Biotin | Biotin | C00120 | reversed phase | 0.107 | 1.34 | 12% | -1.5 to 0.9 |
| CAR_10:0 | CAR 10:0 | C03299 | reversed phase | 0.0278 | 0.37 | 22% | -1.2 to 1.7 |
| CAR_10:1 | CAR 10:1 | - | reversed phase | 0.0262 | 0.32 | 12% | -1.2 to 1.3 |
| CAR_14:0 | CAR 14:0 | - | reversed phase | 0.023 | 0.20 | 7% | -0.7 to 0.4 |
| CAR_14:2;O | CAR 14:2;OH | - | reversed phase | 0.0694 | 1.12 | 89% | -1.5 to 1.7 |
| CAR_14:2;O2 | - | - | reversed phase | 0.0442 | 1.20 | 55% | -0.9 to 2.9 |
| CAR_16:0 | CAR 16:0 | C02990 | reversed phase | 0.0578 | 0.70 | 99% | -1.9 to 1.8 |
| CAR_16:2;O | CAR 16:2;OH | - | reversed phase | 0.0523 | 0.57 | 41% | -2.0 to 1.4 |
| CAR_18:0 | CAR 18:0 | - | reversed phase | 0.0368 | 0.53 | 83% | -1.6 to 2.4 |
| CAR_18:1 | CAR 18:1 | - | reversed phase | 0.0838 | 0.73 | 100% | -1.8 to 1.8 |
| CAR_18:2 | CAR 18:2 | - | reversed phase | 0.0408 | 0.60 | 89% | -1.6 to 2.2 |
| CAR_18:2;O2 | - | - | reversed phase | 0.0612 | 1.16 | 91% | -1.4 to 1.7 |
| CAR_22:6 | CAR 22:6 | - | reversed phase | 0.023 | 0.15 | 22% | -1.2 to 1.9 |
| CAR_3:0 | CAR 3:0 | C03017 | reversed phase | 2.71 | 1.21 | 86% | -1.5 to 3.2 |
| CAR_8:0 | CAR 8:0 | C02838 | reversed phase | 0.0237 | 0.13 | 5% | -0.6 to 0.3 |
| CAR_8:1 | CAR 8:1 | - | reversed phase | 0.0278 | 0.52 | 5% | -0.7 to -0.0 |
| Caffeine | Caffeine | C07481 | reversed phase | 1.21 | 2.03 | 88% | -2.3 to 1.9 |
| Choline | Choline | C00114 | reversed phase | 23.8 | 0.59 | 100% | -2.0 to 2.1 |
| Cis-Aconitic_acid | cis-Aconitic acid | C00417 | reversed phase | 10.3 | 0.64 | 100% | -2.0 to 1.6 |
| Citrulline | Citrulline | C00327 | reversed phase | 27.7 | 0.66 | 100% | -1.6 to 3.3 |
| Cortisol | Cortisol | C00735 | reversed phase | 0.215 | 0.52 | 86% | -1.5 to 2.7 |
| Cotinine | Cotinine | - | reversed phase | 0.382 | 2.28 | 11% | -1.2 to 1.3 |
| Dihydroxyacetone_phosphate | Dihydroxyacetone phosphate | C00111 | reversed phase | 1.37 | 0.92 | 71% | -1.5 to 2.1 |
| Fructose-1,6-bisphosphate | Fructose 1,6-bisphosphate | - | reversed phase | 0.197 | 1.16 | 100% | -2.1 to 1.8 |
| Fructose-6-phosphate | Fructose 6-phosphate | C00085 | reversed phase | 8.71 | 0.63 | 100% | -1.8 to 2.6 |
| Fumaric_acid | Fumaric acid | C00122 | reversed phase | 66.3 | 0.82 | 100% | -2.6 to 1.5 |
| GDP | GDP | C00035 | reversed phase | 1.65 | 1.25 | 64% | -1.4 to 2.0 |
| Gluconate | Gluconic acid | C00257 | reversed phase | 11.8 | 0.34 | 100% | -2.4 to 1.8 |
| Glyoxylic_acid | Glyoxylic acid | C00048 | reversed phase | 264 | 1.10 | 100% | -3.5 to 1.6 |
| Hippuric_acid | Hippuric acid | C01586 | reversed phase | 8.54 | 2.01 | 54% | -2.0 to 1.6 |
| Hydroxyglutaric_acid | Hydroxyglutaric acid | C02630 | reversed phase | 5.83 | 1.17 | 96% | -2.1 to 1.5 |
| Indolelactic_acid | Indolelactic acid | C02043 | reversed phase | 3.05 | 0.84 | 100% | -1.3 to 4.7 |
| Ketoisovaleric_acid | Ketoisovaleric acid | C00141 | reversed phase | 5.95 | 0.45 | 100% | -1.6 to 2.7 |
| L-Norepinephrin | Norepinephrine | C00547 | reversed phase | 0.0583 | 0.85 | 40% | -1.6 to 1.5 |
| Lactoyl_Phenylalanine | N-Lactoyl phenylalanine | - | reversed phase | 0.436 | 1.38 | 96% | -2.3 to 1.4 |
| Lysine | Lysine | C00047 | reversed phase | 51.1 | 0.38 | 100% | -2.5 to 2.0 |
| Maleic_acid | Maleic acid | - | reversed phase | 0.459 | 0.59 | 100% | -2.1 to 2.7 |
| Malic_acid | Malic acid | C00149 | reversed phase | 5.77 | 1.37 | 75% | -1.2 to 3.2 |
| Methionine | Methionine | C00073 | reversed phase | 15 | 0.62 | 97% | -2.2 to 2.5 |
| N-Acetyl-L-aspartic_acid | N-Acetylaspartic acid | C01042 | reversed phase | 0.433 | 1.44 | 86% | -2.7 to 2.0 |
| N6,N6,N6-Trimethyl-L-lysine | N-6-Trimethyllysine | - | reversed phase | 0.501 | 1.18 | 100% | -2.5 to 1.8 |
| Nicotinic_acid | Nicotinic acid | C00253 | reversed phase | 18.6 | 1.50 | 59% | -1.9 to 2.5 |
| Noradrenaline | Xi-Norepinephrine | - | reversed phase | 0.237 | 1.26 | 99% | -2.8 to 1.5 |
| Oxaloacetic_acid | Oxaloacetic acid | C00036 | reversed phase | 91.2 | 1.42 | 65% | -1.3 to 2.0 |
| Putrescine | Putrescine | C00134 | reversed phase | 0.329 | 1.04 | 84% | -3.0 to 1.7 |
| Quinolinic_acid | Quinolinic acid | C03722 | reversed phase | 1.93 | 1.12 | 41% | -1.0 to 2.2 |
| Ribose | Ribose | C00121 | reversed phase | 21.5 | 1.25 | 100% | -2.0 to 2.2 |
| Ribose-5-phosphate | Ribose 5-phosphate | C03736 | reversed phase | 0.232 | 0.85 | 53% | -1.3 to 2.0 |
| Serine | Serine | C00065 | reversed phase | 102 | 0.65 | 100% | -1.4 to 3.0 |
| Serotonin | Serotonin | C00780 | reversed phase | 0.093 | 1.19 | 73% | -1.7 to 2.8 |
| Succinic_acid | Succinic acid | C00042 | reversed phase | 8.57 | 0.75 | 100% | -1.7 to 1.8 |
| Testosterone | Testosterone | C00535 | reversed phase | 0.179 | 0.43 | 16% | -1.6 to 1.5 |
| Theobromin | Theobromine | C07480 | reversed phase | 1.16 | 1.99 | 92% | -2.7 to 1.7 |
| Trimethylamine_N-oxide | Trimethylamine N-oxide | C01104 | reversed phase | 0.252 | 1.56 | 90% | -2.1 to 1.9 |
| Tryptophan | Tryptophan | C00078 | reversed phase | 24.8 | 0.38 | 100% | -2.1 to 2.9 |
| Tyrosine | Tyrosine | C00082 | reversed phase | 43 | 0.51 | 100% | -2.5 to 2.3 |
| UDP | UDP | C00015 | reversed phase | 6.65 | 0.51 | 100% | -2.8 to 1.8 |
| Valerolactam | 2-Piperidinone | - | reversed phase | 0.0472 | 0.73 | 80% | -1.5 to 2.0 |
| Valine | Valine | C00183 | reversed phase | 128 | 0.38 | 100% | -2.7 to 2.5 |
| Xylose | Xylose | C00181 | reversed phase | 299 | 0.95 | 100% | -1.9 to 1.9 |
| alpha-Ketoglutaric_acid | 2-Oxoglutaric acid | C00026 | reversed phase | 0.516 | 0.88 | 100% | -2.7 to 2.4 |
| dGTP | dGTP | - | reversed phase | 9.44 | 1.91 | 72% | -1.8 to 1.7 |

- Nothing else is given: not the participant's sex, age, body size, diet or fitness, and no date.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 165), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 165), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score over the samples of the hidden test set; only the ranking
of the samples matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a
positive prediction, accuracy, sensitivity, specificity and the share predicted to be after exercise.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.
