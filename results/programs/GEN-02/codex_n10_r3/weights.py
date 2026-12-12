import numpy as np


def build(features, classes):
    """Return a deterministic, hand-set model of detected crossover density.

    Only chromosome geometry is used. Sequence composition and reference
    mappability are not reliable quantitative measures of assay sensitivity.
    All constants are hand-selected biological priors; no parameters are fit.
    """
    if len(classes) != 1:
        raise ValueError('This model expects one detected-density target.')
    idx = {name: i for i, name in enumerate(features)}
    distance = idx['distance_to_nearest_chromosome_end_mb']
    length = idx['chromosome_length_mb']
    hidden = np.zeros((5, len(features)), dtype=np.float64)

    # A modest interior background declines with distance and chromosome size.
    # Rectification keeps even extreme synthetic predictions nonnegative. The
    # background scale is an approximate prior, guided by the supplied 0.00604
    # training median; it is not a fitted estimate of a corrected rate.
    floor = 0.0001
    background = 0.0055
    hidden[0, distance] = -0.0018
    hidden[0, length] = -0.0008

    # Obligatory exchange gives shorter chromosomes more events per physical
    # Mb. The increasing slopes approximate a convex inverse-length effect.
    hidden[1:3, length] = -1.0

    # Male crossovers are enriched near chromosome ends. Two additional slopes
    # concentrate that enrichment in the lower tail of standardized distance.
    # With no scaler moments, the knots are approximate standardized priors,
    # not exact physical-distance or chromosome-identity thresholds.
    hidden[3:5, distance] = -1.0
    return {
        'W0': np.zeros((1, len(features)), dtype=np.float64),
        'b': np.array([floor], dtype=np.float64),
        'W1': hidden,
        'b1': np.array([background - floor, -0.5, -1.0, -0.5, -1.0],
                       dtype=np.float64),
        'W2': np.array([[1.0, 0.0006, 0.0014, 0.008, 0.006]],
                       dtype=np.float64),
    }
