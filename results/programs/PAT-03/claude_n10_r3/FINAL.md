# Final model: hand-set linear discriminant for nucleus type

## What it does
`weights.py` builds a **linear model** (no hidden layer). It works like a linear discriminant analysis (LDA) with one
shared variance, but every number is set by hand:

- For each class I wrote down a guessed typical value of 14 of the 16 measurements (`CLASS_MEANS`). Area and
  perimeter get weight 0: the major and minor axes carry the size information on a length scale, which is less
  skewed than area.
- For each feature I guessed a spread within a class (`SD`) and a "trust" shrink factor (`TRUST`, 0.4 to 0.7).
  The shrink factor lowers the weight of features that repeat each other (for example the axes, solidity and
  circularity, or the four haematoxylin texture measures) or that change a lot between hospitals.
- Class c gets the weight `trust * mean_c / sd^2` and the bias `-0.5 * sum(trust * mean_c^2 / sd^2)`, which is the
  Gaussian discriminant with a shared diagonal covariance. On top of that, the bias gets half of the log of the
  training class share, plus a hand-set extra bias (neutrophil -0.7, macrophage -2.5).

## The cytology behind the profiles
- **Lymphocyte**: small (about 5.9 x 4.5 µm), round, high solidity and circularity, the darkest haematoxylin,
  sits in crowded surroundings (higher ring haematoxylin), little eosin around it.
- **Epithelial**: larger, elongated oval nucleus with vesicular (paler) chromatin, a single dark region, and
  cytoplasm around it.
- **Neutrophil and macrophage, as outlined in this dataset**: the profiles that worked describe the **whole cell**,
  not just the nucleus. The outline is large and fairly round. Inside it the haematoxylin is low on average but
  very uneven (high SD and dark-vs-light contrast, low dark fraction), because dark nuclear lobes or a nucleus sit
  inside pink cytoplasm (higher eosin inside the mask). Neutrophils are rounder and have more dark blobs (lobes).
  Macrophages are the largest.
  - My first guess (a lobed nucleus outlined on its own: small, dark, low solidity) found almost no neutrophils
    (recall 0.09 to 0.10). Switching to the whole-cell profile raised neutrophil recall to 0.74, and doing the
    same for macrophages raised macro F1 from 0.577 to 0.610. That is the main finding of this work.
- The rare classes are cut back with negative biases, because macro F1 rewards precision on rare classes as much
  as recall.

## Dev results (all 10 evaluations)
| # | change | macro F1 | acc | rec epi | rec lym | rec neu | rec mac |
|---|---|---|---|---|---|---|---|
| 1 | first LDA guess (neutrophil = small lobed nucleus) | 0.512 | 0.780 | 0.77 | 0.81 | 0.10 | 0.68 |
| 2 | neutrophil smaller/darker, macrophage bias -1 | 0.529 | 0.752 | 0.81 | 0.73 | 0.09 | 0.53 |
| 3 | neutrophil = whole cell (large, pale, eosin, lobes) | 0.574 | 0.800 | 0.76 | 0.86 | 0.74 | 0.49 |
| 4 | neutrophil bias +0.5 -> -0.7 | 0.577 | 0.841 | 0.83 | 0.88 | 0.35 | 0.52 |
| 5 | macrophage = whole cell (larger, paler, eosin) | 0.610 | 0.843 | 0.82 | 0.88 | 0.35 | 0.82 |
| 6 | neutrophil profile larger/rounder | 0.612 | 0.842 | 0.81 | 0.88 | 0.30 | 0.80 |
| 7 | more trust in texture/lobe features (reverted) | 0.606 | 0.825 | 0.79 | 0.87 | 0.44 | 0.80 |
| 8 | macrophage bias -1.5 | 0.620 | 0.845 | 0.83 | 0.88 | 0.30 | 0.69 |
| 9 | macrophage bias -2.0 | 0.640 | 0.848 | 0.83 | 0.88 | 0.30 | 0.66 |
| 10 | macrophage bias -2.5 (**final**) | **0.645** | 0.850 | 0.84 | 0.88 | 0.30 | 0.63 |

The final `weights.py` is exactly the model scored in evaluation 10 (sha256 06575cac4f5b).

## Caveats
- The biases in runs 4 and 8 to 10 were adjusted by looking at dev scores. That is allowed, but the dev set has
  only 11 patients, 96 neutrophils and 158 macrophages, so the test score will likely come out somewhat lower.
  Stain and annotation habits differ between hospitals.
- Neutrophils are still the weak class (dev recall 0.30). Their whole-cell outlines overlap with epithelial nuclei
  and macrophages in these features.
- `probe.py` is only a helper I used to check the model on made-up prototype inputs. It does no fitting.
