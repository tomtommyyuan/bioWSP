"""PRO-06: helix, strand or coil at every residue of a protein chain, from its sequence alone.

Source: CB513 (Cuff & Barton 1999, Proteins 34:508) as the JPred server of the University of Dundee distributes
it (`513_distribute.tar.gz`, https://www.compbio.dundee.ac.uk/jpred4/): 513 chains and domains of known structure,
one file each. Of each file three lines are read: `RES` (the residues: the input), `DSSP` (the eight-state
assignment: the label) and `RsNo` (residue numbers, only to count jumps in the numbering).

Label: the reduction of Cuff & Barton 2000 (Proteins 40:502): H is helix, E and B are strand, every other state is
coil. A residue whose DSSP field is `?` or whose letter is not one of the 20 amino acids is not scored.

Units and split: chains of one structure entry (the first four characters of the chain name) are one unit, and so
are chains whose sequences are significantly similar. Every pair of chains is aligned (Smith-Waterman, BLOSUM62, a
gap of n residues costing 11 + n) and two chains are joined when their score is expected by chance at most 0.1
times in a search of the shorter chain against the whole set (Karlin-Altschul, lambda 0.267, K 0.041). Units are
ranked by sha256("0:" + unit) and cut 35 / 20 / 45 into train, dev and test.
"""
from __future__ import annotations

import hashlib
import math
import tarfile
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCE = "cb513"
URL = "https://www.compbio.dundee.ac.uk/jpred4/downloads/513_distribute.tar.gz"
SHA256 = "6621aa7a36a45b9cf505e00dab1d41a7fe848ba61d43d35986e502b4063683e2"

SEED = 0
SPLITS = ("train", "dev", "test")
SHARES = {"train": 0.35, "dev": 0.20, "test": 0.45}
MAX_LENGTH = 1024                             # an upper bound on a chain's length
N_CHAINS = 513
PROTEIN = "ACDEFGHIKLMNPQRSTVWY"

CLASSES = ["helix", "strand", "coil"]
# DSSP's states as the archive writes them (`_` is DSSP's blank) and the class of each (Cuff & Barton 2000).
REDUCTION = {"H": 0, "E": 1, "B": 1, "G": 2, "I": 2, "T": 2, "S": 2, "_": 2}
UNASSIGNED = "?"                              # the archive has no DSSP state for this residue: not scored
NOT_USED = {"H": 0, "G": 0, "E": 1, "B": 1, "I": 2, "T": 2, "S": 2, "_": 2}

# Karlin-Altschul parameters of BLOSUM62 with a gap of n residues costing 11 + n (NCBI blast_stat.c), and the
# largest expected number of chance alignments at which two chains are still joined.
KA_LAMBDA, KA_K = 0.267, 0.041
E_JOIN = 0.1

# BLOSUM62 (NCBI), the scoring of the alignments; a gap of n residues costs GAP_OPEN + (n - 1) * GAP_EXTEND.
GAP_OPEN, GAP_EXTEND = 12, 1
_ALPHABET = "ARNDCQEGHILKMFPSTWYVBZX"
_BLOSUM62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1
-2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1
-1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1
 0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1
"""
_NEG = -(1 << 20)                             # the score of a padding position: no alignment reaches one


def download() -> Path:
    return fetch(URL, raw(SOURCE, "513_distribute.tar.gz"), SHA256)


def read_archive(archive: Path) -> list[dict]:
    """Every chain of the archive in the order of the member names: `chain`, `res`, `dssp` and `jumps` (places
    where its residue numbering does not continue)."""
    out = []
    with tarfile.open(archive) as tar:
        for m in sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: m.name):
            name = m.name.rsplit("/", 1)[-1]
            assert name.endswith(".all"), f"{m.name}: not a .all file"
            rec = {}
            for ln in tar.extractfile(m).read().decode("ascii").split("\n"):
                key, _, val = ln.partition(":")
                if key in ("RES", "DSSP", "RsNo"):
                    assert key not in rec and val.endswith(","), f"{m.name}: line {key}"
                    rec[key] = val[:-1].split(",")
            res, dssp, num = rec["RES"], rec["DSSP"], [int(v) for v in rec["RsNo"]]
            assert len(res) == len(dssp) == len(num) > 0, f"{m.name}: lines of different lengths"
            assert all(len(x) == 1 and x.isupper() for x in res), f"{m.name}: a residue that is not one capital letter"
            assert set(dssp) <= set(REDUCTION) | {UNASSIGNED}, f"{m.name}: an unknown DSSP state {set(dssp)}"
            out.append({"chain": name[:-4], "res": "".join(res), "dssp": "".join(dssp),
                        "jumps": int(sum(b not in (a, a + 1) for a, b in zip(num, num[1:])))})
    return out


def reduce_states(dssp: str, table: dict = REDUCTION) -> np.ndarray:
    """The class of every residue from its DSSP state: 0 helix, 1 strand, 2 coil, -1 where the archive has none."""
    return np.array([-1 if s == UNASSIGNED else table[s] for s in dssp], dtype=np.int8)


def scored(res: str, dssp: str) -> np.ndarray:
    """Residues with a DSSP state whose letter is one of the 20 amino acids."""
    return np.array([s != UNASSIGNED and r in PROTEIN for r, s in zip(res, dssp)], dtype=bool)


def entry_of(chain: str) -> str:
    """The structure entry a chain was cut from: the first four characters of its name."""
    return chain[:4]


def encode(seqs: list[str], alphabet: str, length: int) -> np.ndarray:
    """Integer codes (n, length), -1 for padding and for any letter outside the alphabet."""
    lut = np.full(256, -1, dtype=np.int8)
    for i, c in enumerate(alphabet):
        lut[ord(c)] = i
    out = np.full((len(seqs), length), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        a = lut[np.frombuffer(s.upper().encode("ascii", "replace"), dtype=np.uint8)][:length]
        out[i, :len(a)] = a
    return out


# ------------------------------------------------------------------------------------------------ the alignments
def _substitution() -> np.ndarray:
    """BLOSUM62 over _ALPHABET plus one padding letter (index len(_ALPHABET)) that scores _NEG against anything."""
    rows = [[int(v) for v in ln.split()] for ln in _BLOSUM62.strip().splitlines()]
    k = len(_ALPHABET)
    S = np.full((k + 1, k + 1), _NEG, dtype=np.int32)
    S[:k, :k] = np.array(rows, dtype=np.int32)
    assert S.shape == (24, 24) and (S[:k, :k] == S[:k, :k].T).all()
    return S


def _batch_scores(query: np.ndarray, targets: np.ndarray, S: np.ndarray) -> np.ndarray:
    """The optimal local alignment score of `query` (codes) against each row of `targets` (codes, padded at the end
    with the padding letter): Smith-Waterman with affine gaps (Gotoh), H = max(0, diagonal + s, E, F),
    E and F opened at GAP_OPEN and extended at GAP_EXTEND. A row is computed at once: the horizontal gap of a
    row is a running maximum of H' + k * extend, where H' leaves out E (with GAP_OPEN > GAP_EXTEND this gives the
    same E). Padding positions follow every real position of a target, so no path returns from one."""
    B, L = targets.shape
    profile = S[:, targets]                                 # (letters, B, L): the score of each letter at each place
    ramp = np.arange(L, dtype=np.int32) * GAP_EXTEND
    H = np.zeros((B, L), dtype=np.int32)
    F = np.full((B, L), _NEG, dtype=np.int32)
    D = np.empty((B, L), dtype=np.int32)
    best = np.zeros(B, dtype=np.int32)
    for r in query:
        s = profile[r]
        F = np.maximum(F - GAP_EXTEND, H - GAP_OPEN)
        D[:, 0] = s[:, 0]
        np.add(H[:, :-1], s[:, 1:], out=D[:, 1:])
        Hp = np.maximum(np.maximum(D, F), 0)
        H = Hp.copy()
        if L > 1:
            run = np.maximum.accumulate(Hp + ramp, axis=1)
            np.maximum(Hp[:, 1:], run[:, :-1] - GAP_OPEN - ramp[:-1], out=H[:, 1:])
        np.maximum(best, H.max(axis=1), out=best)
    return best


def alignment_scores(seqs: list[str], chunk: int = 96) -> np.ndarray:
    """The optimal Smith-Waterman score (BLOSUM62, a gap of n residues costing 11 + n) of every pair i < j of
    `seqs`, in the order (0, 1), (0, 2), ..., (1, 2), ... An exact integer, the same whatever program computes it."""
    lut = np.full(256, -1, dtype=np.int64)
    for k, c in enumerate(_ALPHABET):
        lut[ord(c)] = k
    codes = [lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)] for s in seqs]
    if any((c < 0).any() for c in codes):
        raise ValueError(f"a residue letter outside {_ALPHABET}")
    S = _substitution()
    pad = len(_ALPHABET)
    lens = np.array([len(c) for c in codes])
    n = len(seqs)
    out = np.zeros(n * (n - 1) // 2, dtype=np.int64)
    at = 0
    for i in range(n - 1):
        js = np.arange(i + 1, n)
        best = np.zeros(len(js), dtype=np.int64)
        order = np.argsort(lens[js], kind="stable")          # similar lengths together: less padding
        for part in np.array_split(order, max(1, math.ceil(len(js) / chunk))):
            T = np.full((len(part), int(lens[js[part]].max())), pad, dtype=np.int64)
            for row, k in enumerate(part):
                T[row, :lens[js[k]]] = codes[js[k]]
            best[part] = _batch_scores(codes[i], T, S)
        out[at:at + len(js)] = best
        at += len(js)
    return out


# ------------------------------------------------------------------------------------------------ the units
def expectation(score, len_a, len_b, total: int) -> np.ndarray:
    """Alignments scoring at least `score` expected by chance when the shorter chain is searched against `total`
    residues: K * m * total * exp(-lambda * score) (Karlin & Altschul 1990)."""
    return KA_K * np.minimum(len_a, len_b) * float(total) * np.exp(-KA_LAMBDA * np.asarray(score, dtype=np.float64))


def homology_units(names: list[str], joined: np.ndarray) -> list[str]:
    """The unit of every chain: chains are connected when they come from one structure entry or when `joined`
    (rows of two chain indices) says so; a unit is named by the first of its chains in the order of the names."""
    parent = list(range(len(names)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first = {}
    for k, name in enumerate(names):
        join(k, first.setdefault(entry_of(name), k))
    for a, b in np.asarray(joined, dtype=np.int64).reshape(-1, 2):
        join(int(a), int(b))
    order = sorted(range(len(names)), key=lambda k: names[k])
    label = {}
    for k in order:
        label.setdefault(find(k), names[k])
    return [label[find(k)] for k in range(len(names))]


def unit_rank(units) -> list[str]:
    """The distinct units in the order of sha256(f"{SEED}:{unit}")."""
    return sorted({str(u) for u in units}, key=lambda u: hashlib.sha256(f"{SEED}:{u}".encode()).hexdigest())


def assign(units) -> dict[str, str]:
    """unit -> split: the first 35% of the ranked units are train, the next 20% dev, the rest test; a cut is at
    floor(share * n + 0.5)."""
    ranked = unit_rank(units)
    n = len(ranked)
    a = int(math.floor(SHARES["train"] * n + 0.5))
    b = int(math.floor((SHARES["train"] + SHARES["dev"]) * n + 0.5))
    return {u: ("train" if k < a else "dev" if k < b else "test") for k, u in enumerate(ranked)}


# ------------------------------------------------------------------------------------------------ preparation
def prepare_secondary_structure_q3(out: Path) -> dict:
    archive = download()
    chains = read_archive(archive)
    names = [c["chain"] for c in chains]
    assert len(chains) == N_CHAINS == len(set(names)), f"{len(chains)} chains"
    assert max(len(c["res"]) for c in chains) <= MAX_LENGTH
    lens = np.array([len(c["res"]) for c in chains])
    total = int(lens.sum())

    # homology units, from the residues alone, before any chain has a split
    pi, pj = np.triu_indices(len(chains), k=1)
    score = alignment_scores([c["res"] for c in chains])
    e_real = expectation(score, lens[pi], lens[pj], total)
    join = e_real <= E_JOIN
    unit = homology_units(names, np.stack([pi[join], pj[join]], axis=1))
    part = assign(unit)
    for c, u in zip(chains, unit):
        c["unit"], c["split"], c["entry"] = u, part[u], entry_of(c["chain"])

    out.mkdir(parents=True, exist_ok=True)
    per = {}
    for split in SPLITS:
        sub = sorted((c for c in chains if c["split"] == split), key=lambda c: c["chain"])
        L = max(len(c["res"]) for c in sub)
        codes = encode([c["res"] for c in sub], PROTEIN, L)
        known = np.zeros((len(sub), L), dtype=bool)
        label = np.full((len(sub), L), -1, dtype=np.int8)
        state = np.zeros((len(sub), L), dtype=np.uint8)               # the archive's DSSP letter, 0 past the end
        for i, c in enumerate(sub):
            n = len(c["res"])
            known[i, :n] = scored(c["res"], c["dssp"])
            label[i, :n] = np.where(known[i, :n], reduce_states(c["dssp"]), -1)
            state[i, :n] = np.frombuffer(c["dssp"].encode("ascii"), dtype=np.uint8)
        assert (codes[known] >= 0).all() and (label[known] >= 0).all() and (label[~known] == -1).all()
        assert known.any(axis=1).all(), "a chain without a scored residue"
        np.savez_compressed(out / f"{split}.npz", codes=codes, known=known, label=label, state=state,
                            chain=np.array([c["chain"] for c in sub]), cluster=np.array([c["unit"] for c in sub]),
                            entry=np.array([c["entry"] for c in sub]), seq=np.array([c["res"] for c in sub]),
                            length=np.array([len(c["res"]) for c in sub]),
                            jumps=np.array([c["jumps"] for c in sub]))
        y = label[known]
        counts = np.bincount(y, minlength=len(CLASSES))
        length = [len(c["res"]) for c in sub]
        letters = "".join(c["dssp"] for c in sub)
        per[split] = {"chains": len(sub), "units": len({c["unit"] for c in sub}),
                      "entries": len({c["entry"] for c in sub}), "residues": int(sum(length)), "n": int(known.sum()),
                      "classes": dict(zip(CLASSES, counts.tolist())),
                      "class_fraction": {c: round(float(v) / int(known.sum()), 4) for c, v in zip(CLASSES, counts)},
                      "not_scored": {"no_dssp_state": int(sum(s == UNASSIGNED for s in letters)),
                                     "residue_not_one_of_the_20": int(sum(r not in PROTEIN
                                                                         for c in sub for r in c["res"])),
                                     "either": int(sum(length) - known.sum())},
                      "dssp_states": {s: letters.count(s) for s in sorted(set(letters))},
                      "chains_with_a_jump_in_residue_numbering": int(sum(c["jumps"] > 0 for c in sub)),
                      "length": {"min": int(min(length)), "median": float(np.median(length)), "max": int(max(length))}}
    joined = np.flatnonzero(join)[np.argsort(e_real[join], kind="stable")]
    return {"task": "secondary_structure_q3", "id": "PRO-06",
            "source": {"name": "CB513 (Cuff & Barton 1999, Proteins 34:508), as distributed with the JPred server of "
                               "the Barton group, University of Dundee: one file per chain with its residues and the "
                               "DSSP state of each residue; the reduction to three states is the one of Cuff & "
                               "Barton 2000 (Proteins 40:502)",
                       "url": URL, "sha256": SHA256, "lines_read": ["RES", "DSSP", "RsNo"],
                       "not_read": "STRIDE, DEFINE, DSSPACC and the alignments (align1 ...) of each file"},
            "familiar_benchmark": "CB513 has been a public benchmark of secondary-structure prediction since 1999; "
                                  "a model may have seen it, its labels and results on it in training",
            "target": "per residue: helix, strand or coil, from the DSSP state of the residue in the experimental "
                      "structure",
            "classes": CLASSES, "reduction": REDUCTION,
            "reduction_source": "Cuff & Barton 2000, 'Assessment of secondary structure prediction accuracy': E and "
                                "B were taken as strand, H as helix and all other states were taken as coil",
            "reduction_not_used": {"table": NOT_USED,
                                   "is": "H and G as helix, E and B as strand, all other states as coil; the "
                                         "eight-state letters are stored (`state`), so any reduction can be "
                                         "recomputed"},
            "not_scored_rule": f"a residue whose DSSP field is {UNASSIGNED!r} (the archive holds no state for it) "
                               f"or whose letter is not one of {PROTEIN}; decided by the archive's RES and DSSP "
                               f"lines alone, the same in every split",
            "homology": {
                "method": "Smith-Waterman local alignment of every pair of chains, BLOSUM62, a gap of n residues "
                          "costing 11 + n; the optimal score of each pair",
                "rule": f"two chains are one unit when they come from one structure entry, or when the score of "
                        f"their alignment is expected by chance at most {E_JOIN:g} times in a search of the shorter "
                        f"chain against the {total:,} residues of the set: K * m * total * exp(-lambda * score) "
                        f"<= {E_JOIN:g}",
                "constants": {"lambda": KA_LAMBDA, "K": KA_K, "expected_by_chance_at_most": E_JOIN,
                              "total_residues": total},
                "pairs": int(len(score)), "entries": int(len({entry_of(n) for n in names})),
                "joined_by_similarity": [{"chains": [names[pi[k]], names[pj[k]]], "score": int(score[k]),
                                          "expected_by_chance": float(f"{float(e_real[k]):.3g}")} for k in joined]},
            "n": int(sum(v["n"] for v in per.values())), "chains": len(chains), "split": per,
            "split_rule": "units are ranked by sha256('0:' + unit); the first 35% are train, the next 20% dev, the "
                          "rest test (a cut is at floor(share * n + 0.5)); every chain of a unit is in one split",
            "unit": "homology cluster: the chains of one structure entry, joined with every chain whose sequence "
                    "is significantly similar to one of them (single linkage)",
            "units": len(set(unit)), "left_out": [],
            "alphabet": PROTEIN, "length": MAX_LENGTH,
            "encoding": "the whole chain, one of 20 amino acids per residue in the order the archive gives them; a "
                        "residue that is not one of the 20 has no letter; the model gives three scores per residue "
                        "and only scored residues are read",
            "arrays": "codes (n, L) int8, -1 past the end and where a residue has no letter; known (n, L) bool, the "
                      "scored residues; label (n, L) int8, the class, -1 where not scored; state (n, L) uint8, the "
                      "archive's DSSP letter as ASCII, 0 past the end; chain, cluster, entry, seq, length, jumps",
            "seed": SEED}


PREPARE = {"PRO-06": prepare_secondary_structure_q3}
