"""Expert-specified CRC microbiome score; no data-dependent parameter fitting."""
import numpy as np


# (species, maximum contribution, log10-abundance saturation point).
# Strongest priors are replicated CRC-associated oral anaerobes.
# Most oral markers saturate at about 0.009% relative abundance: detection
# across several markers should outweigh a single highly abundant species.
MARKERS = (
    ("Fusobacterium_nucleatum", 3.0, -4.0),
    ("Parvimonas_micra", 2.8, -4.0),
    ("Peptostreptococcus_stomatis", 2.8, -4.0),
    ("Porphyromonas_asaccharolytica", 2.0, -4.0),
    ("Solobacterium_moorei", 1.8, -4.0),
    ("Gemella_morbillorum", 1.8, -4.0),
    ("Peptostreptococcus_anaerobius", 1.3, -4.0),
    ("Hungatella_hathewayi", 1.3, -2.0),
    ("Clostridium_symbiosum", 1.3, -2.0),
    ("Fusobacterium_periodonticum", 0.8, -4.0),
    ("Fusobacterium_varium", 0.7, -2.0),
    ("Fusobacterium_ulcerans", 0.7, -2.0),
    ("Fusobacterium_mortiferum", 0.5, -2.0),
    ("Porphyromonas_uenonis", 0.9, -4.0),
    ("Porphyromonas_gingivalis", 0.6, -4.0),
    ("Porphyromonas_endodontalis", 0.6, -4.0),
    ("Prevotella_intermedia", 0.8, -4.0),
    ("Eubacterium_brachy", 0.7, -4.0),
    ("Streptococcus_gallolyticus", 0.7, -2.0),
    ("Streptococcus_anginosus_group", 0.5, -2.0),
    ("Dialister_pneumosintes", 0.4, -4.0),
    ("Parvimonas_sp_oral_taxon_110", 0.4, -4.0),
)

# A fixed decision offset; the benchmark primarily evaluates score ranking.
BASE_SCORE = -1.0


def build(features, classes):
    """Build a deterministic capped log-abundance score using species names."""
    if len(classes) != 2 or set(classes) != {"control", "CRC"}:
        raise ValueError("Expected the control and CRC classes.")
    idx = {f.split("|")[-1]: i for i, f in enumerate(features)}
    markers = [(idx["s__" + name], weight, cap)
               for name, weight, cap in MARKERS
               if "s__" + name in idx]
    n = len(features)
    h = max(1, len(markers))
    if h > 64:
        raise ValueError("The model supports at most 64 marker hinges.")
    W0 = np.zeros((2, n), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((h, n), dtype=np.float64)
    b1 = np.zeros(h, dtype=np.float64)
    W2 = np.zeros((2, h), dtype=np.float64)
    crc = classes.index("CRC")
    b[crc] = BASE_SCORE
    for j, (i, weight, cap) in enumerate(markers):
        # For valid x >= -5:
        # (x + 5 - relu(x - cap)) / (cap + 5)
        # is zero at nondetection and saturates at one at x == cap.
        slope = weight / (cap + 5.0)
        W0[crc, i] += slope
        b[crc] += 5.0 * slope
        W1[j, i] = 1.0
        b1[j] = -cap
        W2[crc, j] = -slope
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
