"""Hand-set peptide retention model; no learned or fitted parameters."""

import numpy as np


def build(features, classes):
    """Return a fixed additive C18 model with ReLU retention corrections."""
    if len(classes) != 1:
        raise ValueError("This model predicts one retention-time target.")
    idx = {name: i for i, name in enumerate(features)}
    width = len(features)

    # Approximate acidic reversed-phase retention contributions. These use
    # the scale of classical peptide retention coefficients, not membrane
    # hydropathy: aromatic residues, especially W, are strongly retained.
    # C denotes carbamidomethylated cysteine, not a free thiol.
    residue = {
        "A": 1.10, "C": 0.45, "D": 0.15, "E": 0.95,
        "F": 10.90, "G": -0.35, "H": -1.45, "I": 8.00,
        "K": -2.05, "L": 9.30, "M": 6.20, "N": -0.85,
        "P": 2.10, "Q": -0.40, "R": -1.40, "S": -0.15,
        "T": 0.65, "V": 5.00, "W": 12.25, "Y": 4.85,
    }
    # The charged alpha-amino group reduces the effective contribution of
    # a hydrophobic N-terminal side chain. Values are corrections to the
    # composition contribution already present above.
    n_terminal = {
        "A": -0.75, "C": 0.45, "D": 0.35, "E": 0.05,
        "F": -3.40, "G": 0.55, "H": 1.35, "I": -2.80,
        "K": 1.45, "L": -3.75, "M": -1.80, "N": 0.15,
        "P": 0.00, "Q": 0.35, "R": 1.90, "S": 0.95,
        "T": 0.15, "V": -2.20, "W": -1.15, "Y": -1.15,
    }
    c_terminal = {
        "A": -0.30, "C": -1.25, "D": -1.25, "E": -1.45,
        "F": -0.40, "G": -0.55, "H": 0.15, "I": -0.30,
        "K": 0.15, "L": 0.30, "M": -0.40, "N": -0.75,
        "P": -0.60, "Q": -0.70, "R": 0.10, "S": -0.65,
        "T": -0.25, "V": 0.10, "W": -1.25, "Y": -0.85,
    }

    score = np.zeros(width, dtype=np.float64)
    for aa, value in residue.items():
        score[idx["n_" + aa]] = value
        score[idx["nterm_" + aa]] = n_terminal[aa]
        score[idx["cterm_" + aa]] = c_terminal[aa]

    # Formic acid provides weaker ion pairing than the TFA used in many
    # classical retention scales. Penalize additional protonated side chains
    # modestly, while exempting one basic residue typical of a tryptic peptide.
    score[idx["n_basic"]] -= 0.65
    score_offset = 0.65

    # A minutes-scale offset accounts for the initial weak-solvent portion
    # of this gradient. This is a hand-selected conversion, not an iRT map.
    minutes_offset = 8.0
    minutes_per_unit = 1.05
    w0 = minutes_per_unit * score
    bias = minutes_offset + minutes_per_unit * score_offset
    hidden_rows, hidden_biases, output_weights = [], [], []

    def hinge(row, offset, coefficient):
        hidden_rows.append(np.array(row, dtype=np.float64, copy=True))
        hidden_biases.append(float(offset))
        output_weights.append(float(coefficient))

    length_row = np.zeros(width, dtype=np.float64)
    length_row[idx["length"]] = 1.0

    # Continuous compression under a solvent gradient. Slopes in the score
    # are 1, .73, .55, .45, .20, then 0. Longer peptides are more sensitive
    # to solvent strength, so their diminishing returns start earlier.
    # Shifting the final knot in the opposite direction keeps the limiting
    # time independent of length. The knots remain positive and ordered for
    # all allowed lengths (7 through 40).
    cap_length_shift = -(0.27 * 0.40 + 0.18 * 0.70 +
                         0.10 * 0.90 + 0.25 * 0.90) / 0.20
    for threshold, slope_change, length_shift in (
        (20.0, -0.27, 0.40),
        (30.0, -0.18, 0.70),
        (45.0, -0.10, 0.90),
        (65.0, -0.25, 0.90),
        (100.0, -0.20, cap_length_shift),
    ):
        hinge(score + length_shift * length_row,
              score_offset - threshold - 15.0 * length_shift,
              minutes_per_unit * slope_change)

    # The lower hinge supplies a solvent-front floor. Because length is
    # handled inside the compression knots, long polar peptides cannot
    # acquire an unphysical negative time from a separate length penalty.
    hinge(-score, -score_offset, minutes_per_unit)

    # Small peptides make fewer simultaneous surface contacts. This is at
    # most 1.5 minutes over the permitted length range. Together, the hinges
    # bound predictions to 6.5--62.13 minutes without a second hidden layer.
    hinge(-length_row, 10.0, -0.50)

    return {
        "W0": w0.reshape(1, width),
        "b": np.array([bias], dtype=np.float64),
        "W1": np.stack(hidden_rows),
        "b1": np.array(hidden_biases, dtype=np.float64),
        "W2": np.array([output_weights], dtype=np.float64),
    }
