# Hand-written CTCF loop-pair model (GM12878)

All weights are written by hand in `weights.py`. Nothing was trained or fitted. The score is a sum of
log-odds terms, each based on known properties of loops formed by cohesin loop extrusion that stops at CTCF:

1. **Distance (hidden layer, 19 ReLU hinges on log10 distance).** Published GM12878 loops have a roughly
   log-normal length distribution with a median of about 185 kb. The number of candidate pairs per unit of
   log-distance grows in proportion to the distance. So the log-odds for each pair is
   `f(u) = -(u-5.27)^2/(2*0.26^2) - ln(10)*u`, with u = log10(bp). This curve peaks at about 120 kb and falls
   steeply towards 2 Mb. The hinges are placed every 0.1 from 4.4 to 6.2, and their slopes are the finite
   differences of f between knots, so the ReLUs form an exact piecewise-linear interpolation of f.
2. **Convergent CTCF rule.** About 90% of loops with motifs at both anchors are convergent, and almost none
   are divergent. The model uses `+1.0*orient_left - 1.0*orient_right + 3.6*convergent`. This gives
   convergent +5.6, tandem 0 and divergent -2.0. A pair with only one motif gets ±1, depending on whether
   that motif points into the loop.
3. **CTCF occupancy.** Loop anchors are strongly bound sites. Each site gets 1.4 per log1p fold enrichment,
   and the weaker site gets an extra 1.0, because both anchors must hold the extruding cohesin.
4. **Motif strength.** Small terms: 0.04 bits per site plus 0.03 for the weaker site, -0.2 for each site
   with no motif, and -0.3 when the orientation is tied (undetermined).
5. **Offset.** A constant of -13 sets the cut-off for score > 0 at about 1.5% of pairs. It has no effect on
   the ranking or the AUPRC.

## Dev results (chr3, chr8, chr16, chr21; 0.213% called)
I used 8 of the 10 allowed dev evaluations, changing one group of constants at a time:

| version | AUPRC | AUROC |
|---|---|---|
| first model (SD 0.33, occupancy 0.9/0.6, orientation 0.6/2.1) | 0.0706 | 0.948 |
| occupancy 1.4/1.0 | 0.0707 | 0.948 |
| orientation 0.8/3.0 | 0.0722 | 0.950 |
| distance SD 0.40 | 0.0692 | 0.948 |
| distance SD 0.28 | 0.0750 | 0.951 |
| distance SD 0.24 | 0.0754 | 0.948 |
| SD 0.26, motif bits doubled | 0.0752 | 0.946 (reverted) |
| **final: SD 0.26, orientation 1.0/3.6, offset -13** | **0.0757** | **0.951** |

The final model gets an AUPRC of 0.0757, about 35 times the 0.0021 of a constant score. Counting score > 0
as a call gives a sensitivity of 0.50, a specificity of 0.986, and 1.49% of pairs predicted as called.
Because only a few broad, biologically motivated constants were adjusted, I expect the results to carry over
to the held-out chromosomes. The AUPRC is limited by what the inputs cannot see: the HiCCUPS caller's
detection power and competition from other CTCF sites lying between the two sites of a pair.

`t.py` is a small helper script I used to print the score curve over distance on hand-made inputs. It is
not part of the model.
