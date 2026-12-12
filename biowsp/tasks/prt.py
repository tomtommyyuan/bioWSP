"""PRT: analytical proteomics, three instrument readouts of known peptides of human proteins.

PRT-01  the calibrated retention time of a peptide in reversed-phase chromatography (minutes);
PRT-02  the collision cross section of a peptide ion in trapped ion mobility (square angstroms);
PRT-03  the fragment-ion intensities of a peptide's HCD spectrum, scored by the cosine of whole spectra.

The inputs are fixed descriptors computed from the sequence (every cysteine carbamidomethylated), the precursor
charge and, for PRT-03, the definition of each candidate fragment ion. PRT-01 and PRT-02 are dense models with one
output. PRT-03 applies one dense scorer with one output, with the same weights, to each of the 174 candidate ions
of a spectrum, and scores the spectrum by the cosine between max(prediction, 0) and the measured intensities over
the ions that can exist for that peptide. Peptides are grouped by parent protein, and a group lies in the same
split in all three tasks.
"""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Dense, _summary

# ------------------------------------------------------------------------------------------------ chemistry
AA = "ACDEFGHIKLMNPQRSTVWY"
# Monoisotopic masses of the elements (u) and the residue formulas (C, H, N, O, S); C is carbamidomethyl-cysteine.
ELEMENT = {"C": 12.0, "H": 1.00782503223, "N": 14.00307400443, "O": 15.99491461957, "S": 31.9720711744}
FORMULA = {"A": (3, 5, 1, 1, 0), "C": (5, 8, 2, 2, 1), "D": (4, 5, 1, 3, 0), "E": (5, 7, 1, 3, 0),
           "F": (9, 9, 1, 1, 0), "G": (2, 3, 1, 1, 0), "H": (6, 7, 3, 1, 0), "I": (6, 11, 1, 1, 0),
           "K": (6, 12, 2, 1, 0), "L": (6, 11, 1, 1, 0), "M": (5, 9, 1, 1, 1), "N": (4, 6, 2, 2, 0),
           "P": (5, 7, 1, 1, 0), "Q": (5, 8, 2, 2, 0), "R": (6, 12, 4, 1, 0), "S": (3, 5, 1, 2, 0),
           "T": (4, 7, 1, 2, 0), "V": (5, 9, 1, 1, 0), "W": (11, 10, 2, 1, 0), "Y": (9, 9, 1, 2, 0)}
RES_MASS = np.array([sum(n * ELEMENT[e] for n, e in zip(FORMULA[a], "CHNOS")) for a in AA])
WATER = 2 * ELEMENT["H"] + ELEMENT["O"]
PROTON = 1.007276466621
# Kyte-Doolittle hydropathy (1982)
KD = {"A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
      "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3}
KD_VEC = np.array([KD[a] for a in AA])
_SET = {name: np.array([a in members for a in AA]) for name, members in
        (("basic", "KRH"), ("acidic", "DE"), ("aromatic", "FWY"))}

# The candidate ions of a spectrum: fragment length 1..29, then series (y, b), then fragment charge 1..3.
#   index = (fragment_length - 1) * 6 + series * 3 + (fragment_charge - 1),   series 0 = y, 1 = b
N_POS, N_ION, SERIES = 29, 174, "yb"
ION_FEATURES = (["ion_is_b", "ion_is_y", "frag_charge_is_1", "frag_charge_is_2", "frag_charge_is_3",
                 "precursor_charge", "peptide_length", "frag_length", "frag_rel_length", "frag_mz"]
                + [f"nside_{a}" for a in AA] + [f"cside_{a}" for a in AA]
                + [f"{part}_n_{a}" for part in ("frag", "rest") for a in "RKH"]
                + ["frag_n_acidic", "rest_n_acidic", "cterm_is_K", "cterm_is_R"])


def _codes(seqs: list[str], width: int) -> np.ndarray:
    """(n, width) int8 letter codes in the order of `AA`, -1 beyond the end of a sequence."""
    lut = np.full(256, -1, dtype=np.int8)
    for i, a in enumerate(AA):
        lut[ord(a)] = i
    lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
    flat = lut[np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)]
    if len(flat) and ((flat < 0).any() or lens.max() > width):
        raise ValueError("a sequence is longer than the layout or has a letter outside the 20 standard amino acids")
    out = np.full((len(seqs), width), -1, dtype=np.int8)
    out[np.repeat(np.arange(len(seqs)), lens), np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)] = flat
    return out


def _weighted(counts: np.ndarray, weights: np.ndarray, start: float = 0.0) -> np.ndarray:
    """start + sum over the residue types of count * weight, added in the order of `AA` (row-independent bits)."""
    out = np.full(len(counts), start, dtype=np.float64)
    for a in range(len(AA)):
        out += counts[:, a] * weights[a]
    return out


def _counts(seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    codes = _codes(seqs, max(map(len, seqs)))
    return codes, np.stack([(codes == a).sum(axis=1) for a in range(len(AA))], axis=1).astype(np.float64)


def seq_descriptors(seqs, charges=None, terminal: bool = False) -> np.ndarray:
    """(n, F) float64: composition (length, mass, residue counts, hydropathy sum, basic/acidic/aromatic counts), then
    the N- and C-terminal residue if `terminal`, then the precursor charge and m/z if `charges` are given."""
    seqs = [str(s) for s in seqs]
    n = len(seqs)
    codes, counts = _counts(seqs)
    length = (codes >= 0).sum(axis=1)
    mass = _weighted(counts, RES_MASS, WATER)
    cols = [length, mass, *counts.T, _weighted(counts, KD_VEC),
            *(counts[:, _SET[k]].sum(axis=1) for k in ("basic", "acidic", "aromatic"))]
    if terminal:
        first, last = codes[:, 0], codes[np.arange(n), length - 1]
        cols += [first == a for a in range(len(AA))] + [last == a for a in range(len(AA))]
    if charges is not None:
        z = np.asarray(charges, dtype=np.float64)
        cols += [z, z == 2, z == 3, z == 4, (mass + z * PROTON) / z]
    return np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1)


def ion_descriptors(seqs, charges) -> np.ndarray:
    """(n, 174, F) float32 in the order of ION_FEATURES; an ion that cannot exist (a fragment as long as the
    peptide, or a fragment charge above the precursor's) has every descriptor 0."""
    seqs = [str(s) for s in seqs]
    n, F = len(seqs), len(ION_FEATURES)
    col = {name: i for i, name in enumerate(ION_FEATURES)}
    codes = _codes(seqs, N_POS + 1)
    z = np.asarray(charges, dtype=np.int64)
    length = (codes >= 0).sum(axis=1)
    row, row2 = np.arange(n), np.arange(n)[:, None]

    def prefix(v):                                           # (n, 31): the sum over the first j residues, j = 0..30
        return np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)

    p_mass = prefix(np.where(codes >= 0, RES_MASS[codes], 0.0))
    p_count = {a: prefix(codes == AA.index(a)) for a in "RKH"}
    p_acid = prefix((codes == AA.index("D")) | (codes == AA.index("E")))
    k = np.arange(1, N_POS + 1)[None, :]                     # fragment length
    exists = k <= length[:, None] - 1
    last = codes[row, length - 1]
    X = np.zeros((n, N_POS, len(SERIES), 3, F), dtype=np.float32)
    for s, series in enumerate(SERIES):
        # j residues lie on the N-terminal side of the cleaved bond: b_k is the first k residues, y_k the last k.
        # Where the ion does not exist j is set to 1, a valid index; the row is zeroed below.
        j = np.where(exists, k if series == "b" else length[:, None] - k, 1)
        nside, cside = codes[row2, j - 1].astype(np.intp), codes[row2, j].astype(np.intp)

        def part(p):                                         # (in the fragment, in the rest of the peptide)
            head, total = p[row2, j], p[row, length][:, None]
            return (head, total - head) if series == "b" else (total - head, head)

        frag_mass = part(p_mass)[0] + (WATER if series == "y" else 0.0)
        for c in (1, 2, 3):
            x = X[:, :, s, c - 1, :]
            x[..., col["ion_is_" + series]] = 1.0
            x[..., col[f"frag_charge_is_{c}"]] = 1.0
            x[..., col["precursor_charge"]] = z[:, None]
            x[..., col["peptide_length"]] = length[:, None]
            x[..., col["frag_length"]] = k
            x[..., col["frag_rel_length"]] = k / length[:, None]
            x[..., col["frag_mz"]] = (frag_mass + c * PROTON) / c
            x[row2, np.arange(N_POS)[None, :], col["nside_A"] + nside] = 1.0
            x[row2, np.arange(N_POS)[None, :], col["cside_A"] + cside] = 1.0
            for a in "RKH":
                x[..., col[f"frag_n_{a}"]], x[..., col[f"rest_n_{a}"]] = part(p_count[a])
            x[..., col["frag_n_acidic"]], x[..., col["rest_n_acidic"]] = part(p_acid)
            x[..., col["cterm_is_K"]] = (last == AA.index("K"))[:, None]
            x[..., col["cterm_is_R"]] = (last == AA.index("R"))[:, None]
            x *= (exists & (c <= z[:, None]))[..., None]
    return X.reshape(n, N_ION, F)


def random_peptides(length_range, charges, n: int = 100) -> tuple[list[str], np.ndarray]:
    """n random sequences (uniform letters, a K or R at the end) with lengths in the training range, and a charge
    for each from `charges`: plausible synthetic inputs, no real item."""
    rng = np.random.default_rng(1)
    lo, _, hi = length_range
    seqs = ["".join(rng.choice(list(AA), size=int(L) - 1)) + str(rng.choice(["K", "R"]))
            for L in rng.integers(int(lo), int(hi) + 1, size=n)]
    return seqs, rng.choice(charges, size=n)


# ------------------------------------------------------------------------------------------------ tasks
class RetentionTime(Dense):
    """PRT-01: a peptide's composition and terminal residues -> its calibrated retention time (minutes)."""

    id, slug, title, domain = "PRT-01", "peptide_rt", "Calibrated peptide retention time", "PRT"
    classes, primary, head, unit = ["calibrated_rt_min"], "mae", "scalar", "protein group"

    def synthetic(self) -> np.ndarray:
        seqs, _ = random_peptides(self.meta["feature_train_p01_p50_p99"]["length"], [2])
        return seq_descriptors(seqs, terminal=True)

    def report(self, m: dict) -> str:
        return (f"MAE {m['mae']:.3f} min   RMSE {m['rmse']:.3f}   R^2 {m['r2']:.4f}   Spearman {m['spearman']:.4f}   "
                f"Pearson {m['pearson']:.4f}   ({m['n']:,} peptides)")


class CrossSection(Dense):
    """PRT-02: a peptide ion's composition and charge -> its collision cross section (square angstroms)."""

    id, slug, title, domain = "PRT-02", "peptide_ccs", "Peptide collision cross section", "PRT"
    classes, primary, head, unit = ["ccs_A2"], "mae", "scalar", "protein group"

    def synthetic(self) -> np.ndarray:
        m = self.meta
        seqs, z = random_peptides(m["feature_train_p01_p50_p99"]["length"],
                                  [int(c) for c in m["split"]["train"]["by_charge"]])
        return seq_descriptors(seqs, charges=z)

    def report(self, m: dict) -> str:
        return (f"MAE {m['mae']:.2f} A^2   RMSE {m['rmse']:.2f}   R^2 {m['r2']:.4f}   Spearman {m['spearman']:.4f}   "
                f"Pearson {m['pearson']:.4f}   ({m['n']:,} peptide ions)")


class FragmentIntensity(Dense):
    """PRT-03: inputs (spectra, 174 ions, F) -> one intensity per ion; targets are -1 where an ion cannot exist."""

    id, slug, title, domain = "PRT-03", "peptide_fragment_intensity", "Peptide fragment-ion intensity", "PRT"
    classes, primary, head, unit = ["intensity"], "mean_spectrum_cosine", "scalar", "protein group"

    def forward(self, w: dict, X) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"fragment inputs are (spectra, ions, descriptors), got {X.shape}")
        n, I, F = X.shape
        return self.logits(w, X.reshape(n * I, F))[:, 0].reshape(n, I)

    def synthetic(self) -> np.ndarray:
        m = self.meta
        seqs, z = random_peptides(m["feature_train_p01_p50_p99"]["peptide_length"],
                                  [int(c) for c in m["split"]["train"]["by_precursor_charge"]])
        return ion_descriptors(seqs, z)

    def metrics(self, out, y) -> dict:
        y = np.asarray(y)
        f = M.metric_fn(self.primary, out, y)
        ok = f.scored                                  # which spectra are scored is decided by the target alone
        return {"n": int(len(y)), "mean_spectrum_cosine": f(np.ones(len(y))),
                "median_spectrum_cosine": float(np.median(f.cos[ok])) if ok.any() else float("nan"),
                "n_scored_spectra": int(ok.sum()), "n_ions": int((y >= 0).sum()),
                "share_of_predictions_below_zero": float(np.mean(np.asarray(out)[y >= 0] < 0)) if (y >= 0).any()
                else 0.0}

    def check_summary(self, out) -> str:
        return f"predicted intensities on the synthetic inputs: {_summary(out)}"

    def report(self, m: dict) -> str:
        return (f"mean spectrum cosine {m['mean_spectrum_cosine']:.4f}   median {m['median_spectrum_cosine']:.4f}   "
                f"({m['n_scored_spectra']:,} spectra, {m['n_ions']:,} ions that can exist; "
                f"{100 * m['share_of_predictions_below_zero']:.1f}% of the predictions below zero)")


TASKS = [RetentionTime(), CrossSection(), FragmentIntensity()]
