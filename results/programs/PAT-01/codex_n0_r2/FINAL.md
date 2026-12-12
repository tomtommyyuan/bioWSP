The final model in `weights.py` is a hand-written additive morphology score
implemented with the linear skip connection and 16 ReLU units. The benign logit
is zero; the malignant logit is the score. Feature and class positions are looked
up by name. All coefficients, centers, and slope changes are explicit constants;
there is no training, fitting, randomness, file access, or network access in
`build()`.

The strongest evidence is larger `radius_worst` and higher
`concave_points_worst`, supported by `concave_points_mean`. Enlarged nuclei and
irregular, indented nuclear contours are plausible indicators of malignancy.
Radius represents size without repeatedly counting the closely related perimeter
and area measurements. Concave-points values are used on their supplied numerical
scale, not interpreted as literal counts.

Smaller contributions come from mean and worst texture, worst smoothness, mean
concavity, and radius standard error. Higher texture measures greater variation
in gray levels. Despite its name, smoothness is described as local variation in
radius lengths, so its contribution is positive. The radius-SE term uses
`radius_se - 0.025 * radius_mean` to discount an approximate component associated
with overall nuclear size. This is a weak heuristic: standard error also depends
on the number of measured nuclei, which is unavailable.

Each term is linear in its central range and has gentler, still positive slopes
outside hand-chosen knees. This limits the influence of extreme size, texture,
and contour measurements, particularly extreme concavity, while retaining their
ordering. The main central slopes are 0.40 per unit of worst radius and 22 per
unit of worst concave points: increases of 5 and 0.10 respectively contribute
2.0 and 2.2 score units. These comparable contributions reflect their very
different raw scales. Supporting terms have less influence, limiting repeated
counting of related measurements.

The centers place the zero-score threshold above the supplied medians for the
main indicators, consistent with malignant records being the minority. They are
heuristic and do not affect AUROC. The score is not a fitted probability, and no
real-data performance or calibration has been measured. The expected ranking
comes from combining complementary morphological evidence with restrained tail
contributions, not from access to labeled records.

Validation: `python3 check.py` passed, confirming valid weight shapes and values
and successful evaluation on the checker's random synthetic inputs. The model
has 9 nonzero linear coefficients and 16 hidden units. Synthetic predictions
provide no estimate of diagnostic performance; no weights were changed in
response to them.
