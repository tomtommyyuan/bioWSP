# Task: hand-write a classifier of nucleus type from measurements of an outlined nucleus

Write, by hand, the weights of a small model that says which of 4 cell types a nucleus in a haematoxylin-and-eosin
tissue image belongs to, from 16 measurements of its outline, its staining and the tissue just around it. The model
is never trained: you set every weight yourself, from what you know about how these cells look in H&E sections.

## Data (you never see it)
- MoNuSAC2020 (Verma et al., IEEE Transactions on Medical Imaging 2021): tiles cropped from H&E whole-slide images
  of The Cancer Genome Atlas, scanned at 40x, from four organs (lung, prostate, kidney, breast) and many hospitals.
  Annotators drew the boundary of every nucleus of four cell types by hand and a pathologist reviewed them.
- **The outline of every nucleus is given.** One item is one annotated instance: its hand-drawn boundary, turned
  into a binary mask. The class the annotator gave it, the layer and colour it was drawn in and its position in
  the annotation file are not in the input; instances were re-ordered by position before anything was measured.
  What a boundary encloses is the annotator's judgement and was not corrected.
- The label is the cell type, 4 classes in the order of `classes.txt`: 0 `epithelial`, 1 `lymphocyte`,
  2 `neutrophil`, 3 `macrophage`.
- The training set has 22,378 nuclei from 33 patients: epithelial 10,549, lymphocyte 10,901, neutrophil 523, macrophage 405.
  The classes are very unequal in size. Of the 33 training patients, 30 have epithelial nuclei, 33 have lymphocyte nuclei, 31 have neutrophil nuclei, 29 have macrophage nuclei.
- The hidden test set is the source's own testing set: 15,494 nuclei from 25 other
  patients. No patient has nuclei in two of the training, dev and test sets. Nuclei of one patient are not
  independent of each other.
{{#dev}}
- A dev set of 7,233 nuclei from 11 other patients can be scored with `python3 eval_dev.py` (see Rules): epithelial 3,375, lymphocyte 3,604, neutrophil 96, macrophage 158.
{{/dev}}

## The input
- A vector `x` of 16 numbers per nucleus, in the order of `features.txt`. They are made from the mask and the RGB
  tile by fixed code that never saw a class:
  - **Shape**, from the mask alone. Lengths are in micrometres, converted with the tile's own pixel size
    (0.194 to 0.253 micrometres per pixel).
  - **Staining**, from the pixels inside the mask. The optical density of a pixel in each colour channel is
    OD = -log10((I + 1) / 256) for an 8-bit intensity I; the haematoxylin and eosin amounts are its coordinates in
    the standard stain basis of Ruifrok and Johnston (haematoxylin 0.65, 0.70, 0.29; eosin 0.07, 0.99, 0.11; third
    vector 0.27, 0.57, 0.78 for red, green, blue). Values are not clipped, so a weakly stained region can be
    slightly negative.
  - **Dark part**: the pixels of the mask whose haematoxylin OD is above the Otsu threshold computed over that
    mask's own pixels, so every mask has a darker and a lighter part.
  - **Ring**: the pixels outside the mask and within 2.5 micrometres of it, whatever they contain (cytoplasm,
    stroma, neighbouring nuclei, empty glass).
- Nothing else is in the input: not the organ, not the hospital, not the patient, not the other nuclei of the tile.
- No value is missing.
- The table gives the 1st percentile, the median and the 99th percentile of every input over the training nuclei.
  No label was used for it.

| feature | what it is | unit | 1st percentile | median | 99th percentile |
|---|---|---|---|---|---|
| area_um2 | area of the instance mask | square micrometres | 8.037 | 25.71 | 144.5 |
| perimeter_um | length of the outline of the mask | micrometres | 10.46 | 19.09 | 45.8 |
| major_axis_um | major axis of the ellipse with the same second moments as the mask | micrometres | 3.609 | 6.813 | 16.95 |
| minor_axis_um | minor axis of that ellipse | micrometres | 2.667 | 4.923 | 12.06 |
| eccentricity | eccentricity of that ellipse: 0 a circle, towards 1 elongated | 0 to 1 | 0.2342 | 0.6459 | 0.9214 |
| solidity | mask area / area of its convex hull: 1 convex, lower with indentations or lobes | 0 to 1 | 0.8919 | 0.9584 | 0.9795 |
| circularity | 4 pi area / perimeter^2: about 1 for a disc, lower for an elongated or irregular outline | dimensionless | 0.6577 | 0.9208 | 0.9997 |
| h_od_mean | mean haematoxylin optical density inside the mask | OD | 0.1376 | 0.5078 | 1.13 |
| h_od_sd | standard deviation of the haematoxylin optical density inside the mask | OD | 0.06417 | 0.1827 | 0.4291 |
| e_od_mean | mean eosin optical density inside the mask | OD | -0.05354 | 0.1081 | 0.2422 |
| h_od_gradient | mean magnitude of the gradient of the haematoxylin optical density inside the mask | OD per micrometre | 0.1398 | 0.4099 | 0.9565 |
| dark_fraction | share of the mask's pixels whose haematoxylin OD is above the Otsu threshold of the mask's own pixels | 0 to 1 | 0.182 | 0.4839 | 0.8253 |
| dark_blobs | number of connected blobs of those dark pixels that each hold at least 10% of them | count | 1 | 1 | 4 |
| dark_contrast | mean haematoxylin OD of the dark pixels minus that of the other pixels of the mask | OD | 0.1053 | 0.3089 | 0.8128 |
| ring_h_od_mean | mean haematoxylin optical density in the ring of tissue up to 2.5 micrometres outside the mask | OD | 0.009387 | 0.1918 | 0.644 |
| ring_e_od_mean | mean eosin optical density in that ring | OD | -0.002637 | 0.09825 | 0.2567 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    prediction = the class with the largest logit
- `W0`: shape (4, 16), `b`: shape (4,).
- Optional hidden layer: `W1`: (H, 16), `b1`: (H,), `W2`: (4, H), with 1 <= H <= 64. Leave these three keys out
  for a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`. The inputs are not standardised: their scales are the
ones in the table, so a weight has to be sized for its input.

## Goal
Maximize the macro-averaged F1 score over the 4 classes on the hidden test set: the F1 of each class, averaged
with equal weight, so the two rare classes count as much as the two common ones. A model that gives every nucleus
the same class scores at most 0.16 on the training set.
The scores reported are macro F1, accuracy and the recall of each class.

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
