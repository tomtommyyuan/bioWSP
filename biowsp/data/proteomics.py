"""PRT: three instrument readouts of known, already measured peptides of human proteins.

PRT-01  ProteomeTools retention times (PRIDE PXD004732) as processed for ProteomicsML (ProteomeTools_RT, large.zip,
        CC BY 4.0). The deposited column is the run's own retention time in minutes. Every run holds the same
        spiked-in standards; a Theil-Sen line per run, fitted to the standards alone, maps the run's minutes onto
        the scale on which each standard sits at its median over the runs. Target: the median over a peptide's runs
        of its calibrated retention time (minutes; not an iRT). The standards are items of no split.
PRT-02  Collision cross sections (A^2) of Meier et al. 2021, from the authors' evidence tables (MannLabs/
        DeepCollisionalCrossSection): human HeLa tryptic samples and the ProteomeTools synthetic sets, unmodified
        sequences. Target: the median over the two tables of a (peptide, charge).
PRT-03  ProteomeTools HCD spectra deposited with Prosit (Figshare 10.6084/m9.figshare.6860261.v1, Apache 2.0) at one
        condition, nominal NCE 28: the measured `intensities_raw` of the 174 candidate b and y ions. Target: the
        median over the spectra of a (peptide, precursor charge) of every ion; -1 where an ion cannot exist.

Units: parent-protein groups. A peptide belongs to every canonical sequence of the UniProt human reference proteome
UP000005640 (release 2026_04) that contains it, I and L taken as one residue; proteins linked by a peptide of any of
the three pools form one group, named by its smallest accession; a peptide in no such protein is left out. The
groups are split once over all three tasks (ascending sha256("0:" + group), 60/20/20 by rank), so a group lies in
the same split in every task. At most CAP[task] peptides are kept per task: those with the smallest
sha256("0:" + sequence), chosen before any target is read.

The pools, groups, split, capped selections and run calibration are computed once from all three sources
(`build_shared`, which reads no collision cross section or intensity) and kept in $BIOWSP_RAW/prt/shared/. The
inputs are the descriptors of `biowsp.tasks.prt`. Needs pandas, scipy and h5py; PRT-03 reads two HDF5 files of
5.5 GB in all.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np

from ..tasks.prt import AA, ION_FEATURES, N_ION, N_POS, ion_descriptors, seq_descriptors
from . import fetch, raw
from ._csv import exact_column

SEED = 0
NAMES = {"PRT-01": "peptide_rt", "PRT-02": "peptide_ccs", "PRT-03": "peptide_fragment_intensity"}
SHORT = {"peptide_rt": "rt", "peptide_ccs": "ccs", "peptide_fragment_intensity": "fi"}
# Unique peptides kept per task. A spectrum of the fragment task carries 174 ion slots x 60 descriptors, so that
# task is capped lower. The selection is nested (the smallest hashes).
CAP = {"peptide_rt": 50_000, "peptide_ccs": 50_000, "peptide_fragment_intensity": 20_000}
STANDARD_MIN_RUN_SHARE = 0.25     # a retention-time standard is in every pool: found in at least a quarter of the runs
MIN_STANDARDS_PER_RUN = 10        # a run with fewer identified standards is not calibrated and not used
RT_BATCH = r"-(TUM_first_pool|TUM_second_pool|TUM_third_pool|Thermo_SRM_Pool)_"   # the pool set in a raw-file name
# human samples digested with trypsin, and the synthetic ProteomeTools sets of human tryptic peptides
CCS_EXPERIMENTS = {"endogenous": ("HeLa_Trp_2", "HeLa_Trypsin_1"),
                   "proteometools": ("Proteotypic", "SRMATLAS", "MissingGeneSet")}
FI_NCE = 28.0                     # nominal normalised collision energy of the one acquisition condition
PROSIT_OXIDISED_M = 21            # `sequence_integer`: 1..20 = ACDEFGHIKLMNPQRSTVWY, 21 = oxidised M, 0 = padding
UNIPROT_RELEASE = "2026_04 (2026-11-04)"

_PML = "https://github.com/ProteomicsML/ProteomicsML/raw/4d880356ab963893de1c8b1e3cd80f4f35ed63d3/datasets"
_MANN = "https://raw.githubusercontent.com/MannLabs/DeepCollisionalCrossSection/5187be8348ecea98565ef56c7be51a8dc49d8524"
SOURCES = {  # name: (path under $BIOWSP_RAW/prt, URL, sha256)
    "fasta": ("uniprot/UP000005640_9606.fasta.gz",
              "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/reference_proteomes/"
              "Eukaryota/UP000005640/UP000005640_9606.fasta.gz",
              "9ff6719ed2f8cd86614277fec86e729d26c3cd1f8edd95e8f8d44b219f9bee01"),
    "rt": ("proteometools_rt/large.zip", f"{_PML}/retentiontime/ProteomeTools/large.zip",
           "5b69aaf912f18f80f2603657e42452ebd357ec1682b461d0f6a74469922391fb"),
    "ccs_endogenous": ("meier_ccs/evidence_aligned.csv", f"{_MANN}/output/evidence_aligned.csv",
                       "e33e354769cbf732f045f0503b8c395cb6be5733b25d42ae6728771d635174e6"),
    "ccs_proteometools": ("meier_ccs/evidence_aligned_PT.csv", f"{_MANN}/output/evidence_aligned_PT.csv",
                          "cd4ab4b21c5a2855712e728a402ca4442795d617da82cf7a7a6db4b4f1a12917"),
    "fi_holdout": ("proteometools_fi/holdout_hcd.hdf5", "https://ndownloader.figshare.com/files/12506534",
                   "e83a7f171a41b242d0dbeba0e3cf36cf16c14982f8da41169b6daa64bf7c44e3"),
    "fi_traintest": ("proteometools_fi/traintest_hcd.hdf5", "https://ndownloader.figshare.com/files/12785291",
                     "41abd80446ee74206fb50bba6315cbf346839d83f656ddf603c8b97bad2e5b7d"),
}


def source(name: str) -> Path:
    """One source file, downloaded once into $BIOWSP_RAW/prt/ and checked against its sha256."""
    rel, url, digest = SOURCES[name]
    try:
        return fetch(url, raw("prt", *rel.split("/")), digest)
    except ValueError as e:
        if name != "fasta":
            raise
        raise ValueError(f"{e}. The splits use UP000005640_9606.fasta.gz of UniProt release {UNIPROT_RELEASE}; once "
                         f"UniProt has a newer release, get that file from the release-2026_04 archive and put it at "
                         f"{raw('prt', *rel.split('/'))}") from None


def ccs_tables() -> dict:
    return {"endogenous": source("ccs_endogenous"), "proteometools": source("ccs_proteometools")}


def fi_files() -> tuple[Path, Path]:
    return source("fi_holdout"), source("fi_traintest")


# ------------------------------------------------------------------------------------------------ descriptors
# (name, meaning, unit) of every input, in the order of the descriptor functions of `biowsp.tasks.prt`
AA_NAME = {"A": "alanine", "C": "cysteine (carbamidomethylated)", "D": "aspartate", "E": "glutamate",
           "F": "phenylalanine", "G": "glycine", "H": "histidine", "I": "isoleucine", "K": "lysine", "L": "leucine",
           "M": "methionine", "N": "asparagine", "P": "proline", "Q": "glutamine", "R": "arginine", "S": "serine",
           "T": "threonine", "V": "valine", "W": "tryptophan", "Y": "tyrosine"}
COMPOSITION = ([("length", "number of residues", "count"),
                ("mass", "monoisotopic mass of the neutral peptide, every cysteine carbamidomethylated", "Da")]
               + [(f"n_{a}", f"{AA_NAME[a]} residues", "count") for a in AA]
               + [("kd_sum", "sum over the residues of the Kyte-Doolittle hydropathy value", "hydropathy units"),
                  ("n_basic", "basic residues, K + R + H", "count"),
                  ("n_acidic", "acidic residues, D + E", "count"),
                  ("n_aromatic", "aromatic residues, F + W + Y", "count")])
TERMINAL = ([(f"nterm_{a}", f"1 if the N-terminal residue is {AA_NAME[a].split(' ')[0]}", "0 or 1") for a in AA]
            + [(f"cterm_{a}", f"1 if the C-terminal residue is {AA_NAME[a].split(' ')[0]}", "0 or 1") for a in AA])
CHARGE = [("charge", "measured charge of the precursor ion", "elementary charges"),
          ("charge_is_2", "1 if the charge is 2", "0 or 1"), ("charge_is_3", "1 if the charge is 3", "0 or 1"),
          ("charge_is_4", "1 if the charge is 4", "0 or 1"),
          ("mz", "mass-to-charge ratio of the precursor ion, (mass + charge x 1.007276) / charge", "Da per charge")]
RT_FEATURES, CCS_FEATURES = COMPOSITION + TERMINAL, COMPOSITION + CHARGE
# the ion descriptors: these five have a unit; `*_n_*` are residue counts; all others are 0/1 indicators
_ION_UNITS = {"precursor_charge": "elementary charges", "peptide_length": "count", "frag_length": "count",
              "frag_rel_length": "0 to 1", "frag_mz": "Da per charge"}
ION_UNITS = [(n, "", _ION_UNITS.get(n, "count" if "_n_" in n else "0 or 1")) for n in ION_FEATURES]


def ion_layout() -> list[dict]:
    SERIES = "yb"
    return [{"index": i, "series": SERIES[(i % 6) // 3], "fragment_length": i // 6 + 1, "fragment_charge": i % 3 + 1}
            for i in range(N_ION)]


def ion_valid(lengths, charges) -> np.ndarray:
    """(n, 174) bool: the ions that can exist for a peptide, from its chemistry alone. A fragment is shorter than
    the peptide, and it cannot carry more charges than the precursor ion had."""
    i = np.arange(N_ION)
    return (((i // 6 + 1)[None, :] <= np.asarray(lengths)[:, None] - 1)
            & ((i % 3 + 1)[None, :] <= np.asarray(charges)[:, None]))


# ------------------------------------------------------------------------------------------------ units and split
def _rank(text: str) -> str:
    return hashlib.sha256(f"{SEED}:{text}".encode()).hexdigest()


def split_sizes(n: int) -> dict:
    """How many units each split gets (`round` is Python's)."""
    if n >= 250:
        n_dev = n_test = round(0.20 * n)
    elif n >= 100:
        n_test, n_dev = max(50, round(0.40 * n)), round(0.15 * n)
    else:
        n_test, n_dev = round(0.35 * n), round(0.15 * n)
    return {"train": n - n_dev - n_test, "dev": n_dev, "test": n_test}


def split_units(units) -> dict:
    """{unit id: split}: units in ascending order of sha256("0:" + id); the first ranks are train, the next dev,
    the last test."""
    order = sorted({str(u) for u in units}, key=_rank)
    k = split_sizes(len(order))
    return {u: "train" if i < k["train"] else "dev" if i < k["train"] + k["dev"] else "test"
            for i, u in enumerate(order)}


SPLIT_RULE = ("unit = parent-protein group; the groups of all three PRT tasks together, in ascending order of "
              "sha256('0:' + group id): the first 60% of the ranks are train, the next 20% dev, the last 20% test "
              "(N >= 250). A group is in the same split in every PRT task.")
GROUP_RULE = ("a peptide belongs to every sequence of the UniProt human reference proteome UP000005640 (canonical "
              f"sequences, release {UNIPROT_RELEASE}) that contains it, isoleucine and leucine taken as one residue; "
              "proteins linked by a peptide of any of the three tasks' pools form one group (connected components), "
              "named by its smallest accession; a peptide in no such protein is left out")
CAP_RULE = "the peptides of the pool with the smallest sha256('0:' + sequence), chosen before any target is read"


def cap_select(peptides, cap: int) -> list[str]:
    """The `cap` peptides with the smallest hash: a rule of the sequence alone."""
    return sorted(sorted({str(p) for p in peptides}, key=_rank)[:cap])


def read_fasta(path) -> tuple[list[str], list[str]]:
    """(accessions, sequences) of a UniProt FASTA file."""
    acc, seqs, cur = [], [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if acc:
                    seqs.append("".join(cur))
                acc.append(line.split("|")[1])
                cur = []
            else:
                cur.append(line.strip())
    seqs.append("".join(cur))
    assert len(acc) == len(seqs) == len(set(acc))
    return acc, seqs


def map_peptides(peptides: list[str], proteins: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Every (peptide index, protein index) pair in which the protein contains the peptide, I and L taken as one
    residue. The first k letters of every peptide (k the shortest peptide) are looked up among the k-mers of the
    proteins by a hash, and every hit is then compared letter by letter, so a hash collision cannot make a pair."""
    keys = [p.replace("I", "L") for p in peptides]
    lens = np.fromiter((len(s) for s in keys), dtype=np.int64, count=len(keys))
    k = int(lens.min())
    P = np.frombuffer("#".join(proteins).replace("I", "L").encode("ascii"), dtype=np.uint8)   # '#' is in no peptide
    starts = np.concatenate([[0], np.cumsum([len(p) + 1 for p in proteins])[:-1]])
    M = np.zeros((len(keys), int(lens.max())), dtype=np.uint8)
    flat = np.frombuffer("".join(keys).encode("ascii"), dtype=np.uint8)
    M[np.repeat(np.arange(len(keys)), lens), np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)] = flat
    base = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        h, hp = np.zeros(len(P) - k + 1, dtype=np.uint64), np.zeros(len(keys), dtype=np.uint64)
        for j in range(k):
            h, hp = h * base + P[j: len(P) - k + 1 + j], hp * base + M[:, j]
    order = np.argsort(hp, kind="stable")
    hs = hp[order]
    pos = np.flatnonzero(np.isin(h, hs))
    lo, hi = np.searchsorted(hs, h[pos], "left"), np.searchsorted(hs, h[pos], "right")
    rep = hi - lo
    wpos = np.repeat(pos, rep)                                # a window, once per peptide that starts with its k-mer
    pidx = order[np.repeat(lo, rep) + np.arange(len(wpos)) - np.repeat(np.cumsum(rep) - rep, rep)]
    ok = np.zeros(len(wpos), dtype=bool)
    for length in np.unique(lens[pidx]):
        sel = np.flatnonzero((lens[pidx] == length) & (wpos + length <= len(P)))
        for a in range(0, len(sel), 1_000_000):
            c = sel[a: a + 1_000_000]
            ok[c] = (P[wpos[c][:, None] + np.arange(length)] == M[pidx[c], :length]).all(axis=1)
    pair = np.unique(np.stack([pidx[ok], np.searchsorted(starts, wpos[ok], "right") - 1], axis=1), axis=0)
    return pair[:, 0], pair[:, 1]


def protein_groups(accessions: list[str], pep: np.ndarray, prot: np.ndarray) -> np.ndarray:
    """The group id of every protein: connected components of the peptide-protein graph, each named by its
    smallest accession. `pep`, `prot` are the pairs of `map_peptides`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    order = np.argsort(pep, kind="stable")
    pep, prot = pep[order], prot[order]
    first = np.flatnonzero(np.r_[True, pep[1:] != pep[:-1]])          # the first protein of every peptide
    anchor = prot[np.repeat(first, np.diff(np.r_[first, len(pep)]))]
    n = len(accessions)
    _, label = connected_components(coo_matrix((np.ones(len(prot), dtype=bool), (anchor, prot)), shape=(n, n)),
                                    directed=False)
    acc = np.asarray(accessions)
    by = np.lexsort((acc, label))                                     # within a component, accessions ascending
    lead = by[np.flatnonzero(np.r_[True, np.diff(label[by]) != 0])]   # the smallest accession of every component
    name = np.empty(label.max() + 1, dtype=acc.dtype)
    name[label[lead]] = acc[lead]
    return name[label]


# ------------------------------------------------------------------------------------------------ the three sources
def _read_rt():
    """The ProteomicsML table, exact duplicate rows dropped: (table, number of rows as deposited)."""
    import pandas as pd

    with zipfile.ZipFile(source("rt")) as z, z.open("large.csv") as f:
        t = pd.read_csv(f, index_col=0)
    assert list(t.columns) == ["raw file", "sequence", "retention time"], list(t.columns)
    t.columns = ["raw", "peptide", "rt"]
    return t.drop_duplicates(ignore_index=True), len(t)


def rt_calibration(t, standards: list[str]):
    """(standards table, runs table). A run in which at least MIN_STANDARDS_PER_RUN standards were found is
    calibrated. The reference value of a standard is the median over the calibrated runs of its retention time in
    a run (itself the median of its rows in that run), and a calibrated run gets the Theil-Sen line
    reference = intercept + slope * minutes through its standards. Only rows of the standards are read."""
    import pandas as pd
    from scipy.stats import theilslopes

    med = t[t["peptide"].isin(standards)].groupby(["raw", "peptide"])["rt"].median().unstack()
    med = med.reindex(index=sorted(t["raw"].unique()), columns=sorted(standards))
    enough = med.notna().sum(axis=1) >= MIN_STANDARDS_PER_RUN
    reference = med[enough].median(axis=0)
    rows = []
    for raw_file, r in med.iterrows():
        ok = r.notna().to_numpy()
        if not enough[raw_file]:
            rows.append((raw_file, int(ok.sum()), np.nan, np.nan, np.nan))
            continue
        x, y = r.to_numpy()[ok], reference.to_numpy()[ok]
        slope, intercept = theilslopes(y, x)[:2]
        rows.append((raw_file, int(ok.sum()), float(slope), float(intercept),
                     float(np.median(np.abs(y - (intercept + slope * x))))))
    runs = pd.DataFrame(rows, columns=["raw", "n_standards", "slope", "intercept", "median_abs_residual_min"])
    std = pd.DataFrame({"peptide": reference.index, "n_runs": med[enough].notna().sum(axis=0).to_numpy(),
                        "reference_min": reference.to_numpy()})
    return std, runs.set_index("raw")


def _read_ccs():
    """The rows of the authors' two evidence tables, with what decides eligibility: the experiment and whether
    the sequence carries a variable modification. One row is one (modified sequence, charge) of a table."""
    import pandas as pd

    parts = []
    for table, path in ccs_tables().items():
        t = pd.read_csv(path, usecols=["Modified sequence", "Sequence", "Charge", "Mass", "m/z", "Experiment", "CCS"])
        t["CCS"] = exact_column(t["CCS"], pd.read_csv(path, usecols=["CCS"], dtype=str)["CCS"])
        t["table"] = table
        t["experiment_ok"] = t["Experiment"].isin(CCS_EXPERIMENTS[table])
        parts.append(t)
    t = pd.concat(parts, ignore_index=True).rename(columns={"Sequence": "peptide", "Charge": "charge"})
    t["unmodified"] = t["Modified sequence"] == "_" + t["peptide"] + "_"
    return t


def _scan_fi():
    """The two HDF5 files without their intensities: (the spectra at the fixed collision energy: file, row,
    precursor charge, peptide, unmodified; {nominal energy: counts of spectra and of unmodified peptides};
    {file: number of spectra})."""
    import h5py
    import pandas as pd

    lut = np.frombuffer(("_" + AA + "m").encode("ascii"), dtype="S1")       # lower-case m: oxidised methionine
    parts, per, n_spectra = [], {}, {}
    for fid, path in enumerate(fi_files()):
        with h5py.File(path, "r") as f:
            n = f["intensities_raw"].shape[0]
            assert f["intensities_raw"].shape[1] == N_ION and f["sequence_integer"].shape[1] == N_POS + 1
            method, charge = f["method"][:], f["precursor_charge_onehot"][:]
            assert (method.sum(axis=1) == 1).all() and (method[:, 1] == 1).all(), "a spectrum is not HCD"
            assert (charge.sum(axis=1) == 1).all() and not f["reverse"][:].any()
            seq = np.concatenate([f["sequence_integer"][a: a + 500_000].astype(np.int8) for a in range(0, n, 500_000)])
            ce = f["collision_energy"][:, 0]
        length = (seq > 0).sum(axis=1)
        assert ((seq > 0) == (np.arange(N_POS + 1)[None, :] < length[:, None])).all(), "padding inside a sequence"
        unmodified = ~(seq == PROSIT_OXIDISED_M).any(axis=1)
        n_spectra[path.name] = int(n)
        for e in np.unique(ce):
            k = ce == e
            c = per.setdefault(float(e), {"spectra": 0, "unmodified_spectra": 0, "_peptides": []})
            c["spectra"] += int(k.sum())
            c["unmodified_spectra"] += int((k & unmodified).sum())
            c["_peptides"].append(np.unique(np.ascontiguousarray(seq[k & unmodified]).view(f"V{N_POS + 1}")))
        k = np.flatnonzero(ce == FI_NCE)
        text = np.char.rstrip(np.char.decode(lut[seq[k]].view(f"S{N_POS + 1}").ravel(), "ascii"), "_")
        parts.append(pd.DataFrame({"file": np.int8(fid), "row": k, "peptide": text, "unmodified": unmodified[k],
                                   "charge": (charge[k].argmax(axis=1) + 1).astype(np.int8)}))
    by_nce = {str(e): {"spectra": c["spectra"], "unmodified_spectra": c["unmodified_spectra"],
                       "unmodified_peptides": int(len(np.unique(np.concatenate(c["_peptides"]))))}
              for e, c in sorted(per.items())}
    return pd.concat(parts, ignore_index=True), by_nce, n_spectra


# ------------------------------------------------------------------------------------------------ the shared stage
def _tally(values) -> dict:
    """{value: how often it occurs}, values ascending, with string keys as JSON wants them."""
    return {str(k): int(v) for k, v in values.value_counts().sort_index().items()}


def build_shared(d: Path) -> dict:
    """What the three tasks share, written to `d`: every task's pool of eligible peptides, their parent-protein
    groups, the split of the groups, the capped selections and the run calibration of PRT-01. No target of a
    library peptide is read here: the retention times read are the standards', and no collision cross section or
    intensity is read at all."""
    import pandas as pd

    acc, proteins = read_fasta(source("fasta"))
    rt, n_rt_rows = _read_rt()
    ccs = _read_ccs()
    fi, fi_by_nce, fi_spectra = _scan_fi()
    # candidates: every sequence a task could use, before the human filter
    n_runs = rt["raw"].nunique()
    runs_of = rt.groupby("peptide")["raw"].nunique()
    frequent = set(runs_of.index[runs_of >= STANDARD_MIN_RUN_SHARE * n_runs])
    ccs_ok = ccs["experiment_ok"] & ccs["unmodified"]
    fi_ok = fi["unmodified"]
    cand = {"rt": set(rt["peptide"]), "ccs": set(ccs.loc[ccs_ok, "peptide"]), "fi": set(fi.loc[fi_ok, "peptide"])}
    union = sorted(cand["rt"] | cand["ccs"] | cand["fi"])
    pep, prot = map_peptides(union, proteins)
    human = {union[i] for i in np.unique(pep)}
    # PRT-01: the standards, the calibration of every run, and the peptides that have a calibrated run
    standards = sorted(frequent - human)
    std, runs = rt_calibration(rt, standards)
    calibrated = set(runs.index[runs["slope"].notna()])
    library = rt[~rt["peptide"].isin(standards)]
    cand_rt_calibrated = set(library.loc[library["raw"].isin(calibrated), "peptide"])
    pool = {"rt": cand_rt_calibrated & human, "ccs": cand["ccs"] & human, "fi": cand["fi"] & human}
    # groups: components of the graph of the pool peptides (of all three tasks) and their proteins
    pool_all = pool["rt"] | pool["ccs"] | pool["fi"]
    in_pool = np.array([u in pool_all for u in union])[pep]
    group_of_protein = protein_groups(acc, pep[in_pool], prot[in_pool])
    first = np.flatnonzero(np.r_[True, pep[1:] != pep[:-1]])
    group = dict(zip((union[i] for i in pep[first]), group_of_protein[prot[first]]))
    n_prot = dict(zip((union[i] for i in pep[first]), np.diff(np.r_[first, len(pep)]).tolist()))
    everything = sorted(pool_all)
    split = split_units(group[p] for p in everything)
    table = pd.DataFrame({"peptide": everything, "group": [group[p] for p in everything],
                          "n_proteins": [n_prot[p] for p in everything]})
    table["split"] = table["group"].map(split)
    for name in SHORT:
        s = SHORT[name]
        table[f"pool_{s}"] = table["peptide"].isin(pool[s])
        table[f"sel_{s}"] = table["peptide"].isin(cap_select(pool[s], CAP[name]))
    sel = {name: table[table[f"sel_{SHORT[name]}"]] for name in SHORT}
    # the spectra of the selected peptides of PRT-03 (file, row), for the one pass that reads their intensities
    fi_rows = fi[fi_ok & fi["peptide"].isin(set(sel["peptide_fragment_intensity"]["peptide"]))]

    d.mkdir(parents=True, exist_ok=True)
    table.to_csv(d / "peptides.tsv.gz", sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    std.to_csv(d / "rt_standards.tsv", sep="\t", index=False)
    runs.to_csv(d / "rt_calibration.tsv", sep="\t")
    np.savez_compressed(d / "fi_rows.npz", fid=fi_rows["file"].to_numpy(), row=fi_rows["row"].to_numpy(),
                        charge=fi_rows["charge"].to_numpy(), peptide=fi_rows["peptide"].to_numpy().astype(str))
    cand["rt"] = cand_rt_calibrated                                     # from here on: what the human filter sees

    def counts(name: str) -> dict:
        s, t = SHORT[name], sel[name]
        per = {sp: t.loc[t["split"] == sp, "group"] for sp in ("train", "dev", "test")}
        return {"pool_peptides": int(table[f"pool_{s}"].sum()),
                "pool_groups": int(table.loc[table[f"pool_{s}"], "group"].nunique()),
                "cap": CAP[name], "selected_peptides": int(len(t)), "selected_groups": int(t["group"].nunique()),
                "selected_by_split": {sp: {"peptides": int(len(g)), "groups": int(g.nunique()),
                                           "peptides_of_the_largest_group": int(g.value_counts().iloc[0])}
                                      for sp, g in per.items()},
                "largest_hash_kept": _rank(max(t["peptide"], key=_rank))}

    size = table.groupby("group").size()
    proteins_per_group = pd.Series(group_of_protein[np.unique(prot[in_pool])]).value_counts()
    summary = {
        "reference_proteome": {"release": UNIPROT_RELEASE, "sequences": len(acc),
                               "residues": int(sum(map(len, proteins))),
                               "proteins_with_a_pool_peptide": int(len(np.unique(prot[in_pool])))},
        "rt": {"rows_deposited": int(n_rt_rows), "rows_after_dropping_exact_duplicates": int(len(rt)),
               "runs": int(n_runs), "sequences": int(rt["peptide"].nunique()),
               "sequences_in_a_quarter_of_the_runs": int(len(frequent)),
               "of_which_in_a_human_reference_protein": int(len(frequent & human)),
               "standards": int(len(standards)),
               "most_runs_of_a_sequence_in_a_human_reference_protein": int(runs_of[runs_of.index.isin(human)].max()),
               "fewest_runs_of_a_standard": int(runs_of[standards].min()),
               "runs_calibrated": int(len(calibrated)), "runs_not_calibrated": int(n_runs - len(calibrated)),
               "rows_in_runs_not_calibrated": int((~library["raw"].isin(calibrated)).sum()),
               "library_sequences": int(library["peptide"].nunique()),
               "library_sequences_with_a_calibrated_run": int(len(cand["rt"])),
               "not_in_a_human_reference_protein": int(len(cand["rt"] - human)),
               "standards_per_calibrated_run_min_median_max": [int(v) for v in np.percentile(
                   runs.loc[runs["slope"].notna(), "n_standards"], [0, 50, 100])],
               "slope_min_median_max": [float(v) for v in np.nanpercentile(runs["slope"], [0, 50, 100])],
               "intercept_min_median_max": [float(v) for v in np.nanpercentile(runs["intercept"], [0, 50, 100])],
               "median_abs_residual_of_the_standards_min": float(np.nanmedian(runs["median_abs_residual_min"]))},
        "ccs": {"rows": {t: int((ccs["table"] == t).sum()) for t in CCS_EXPERIMENTS},
                "rows_by_experiment": _tally(ccs["Experiment"]),
                "rows_of_the_named_experiments": int(ccs["experiment_ok"].sum()),
                "of_which_unmodified": int(ccs_ok.sum()), "sequences": int(len(cand["ccs"])),
                "not_in_a_human_reference_protein": int(len(cand["ccs"] - human)),
                "charges": _tally(ccs.loc[ccs_ok, "charge"])},
        "fi": {"spectra": fi_spectra, "by_nominal_collision_energy": fi_by_nce,
               "spectra_at_the_fixed_energy": int(len(fi)),
               "of_which_unmodified": int(fi_ok.sum()), "sequences": int(len(cand["fi"])),
               "not_in_a_human_reference_protein": int(len(cand["fi"] - human)),
               "precursor_charges": _tally(fi.loc[fi_ok, "charge"]),
               "spectra_of_the_selected_peptides": int(len(fi_rows))},
        "groups": {"n": int(len(size)), "by_split": {sp: int(sum(v == sp for v in split.values()))
                                                     for sp in ("train", "dev", "test")},
                   "peptides_in_the_pools": int(len(table)),
                   "largest_groups_by_pool_peptides": {str(k): int(v) for k, v in
                                                       size.sort_values(ascending=False).head(5).items()},
                   "groups_of_one_protein": int((proteins_per_group == 1).sum()),
                   "most_proteins_in_a_group": {str(k): int(v) for k, v in proteins_per_group.head(5).items()},
                   "pool_peptides_in_more_than_one_protein": int((table["n_proteins"] > 1).sum())},
        "tasks": {name: counts(name) for name in SHORT},
        "cross_task_overlap": cross_task_overlap(sel),
    }
    (d / "shared.json").write_text(json.dumps(summary, indent=1))
    return summary


def cross_task_overlap(sel: dict) -> dict:
    """Peptides and groups shared by two tasks, and by all three, per split and in all."""
    def part(name: str, sp: str):
        return sel[name] if sp == "all" else sel[name][sel[name]["split"] == sp]

    def shared_by(names) -> dict:
        return {sp: {key: int(len(set.intersection(*(set(part(n, sp)[col]) for n in names))))
                     for key, col in (("peptides", "peptide"), ("groups", "group"))}
                for sp in ("train", "dev", "test", "all")}

    names = list(SHORT)
    return {f"{a} & {b}": shared_by((a, b)) for a, b in combinations(names, 2)} | {"all three": shared_by(names)}


_SHARED: dict = {}


def _read_floats(path: Path, columns: tuple[str, ...], **kw):
    """A table written by `build_shared`, its float columns parsed as pandas parses them on x86-64 (`_csv`)."""
    import pandas as pd

    t = pd.read_csv(path, sep="\t", **kw)
    text = pd.read_csv(path, sep="\t", dtype=str, **kw)
    for c in columns:
        t[c] = exact_column(t[c], text[c])
    return t


def shared() -> dict:
    """The shared stage, built once (`build_shared`) and read back from its tables: {"summary", "peptides",
    "runs", "standards", "dir"}."""
    import pandas as pd

    if not _SHARED:
        d = raw("prt", "shared")
        summary = (json.loads((d / "shared.json").read_text()) if (d / "shared.json").exists() else build_shared(d))
        _SHARED.update(summary=summary, dir=d,
                       peptides=pd.read_csv(d / "peptides.tsv.gz", sep="\t", keep_default_na=False),
                       runs=_read_floats(d / "rt_calibration.tsv", ("slope", "intercept", "median_abs_residual_min"),
                                         index_col=0),
                       standards=_read_floats(d / "rt_standards.tsv", ("reference_min",)))
    return _SHARED


def _selected(name: str):
    t = shared()["peptides"]
    return t.loc[t[f"sel_{SHORT[name]}"], ["peptide", "group", "split", "n_proteins"]].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ prepare
def _percentiles(X: np.ndarray, names: list[str]) -> dict:
    return {n: [float(np.percentile(X[:, i], q)) for q in (1, 50, 99)] for i, n in enumerate(names)}


def _common_meta(out: Path, name: str, features: list, Xtr: np.ndarray, sources: dict, extra: dict) -> dict:
    names = [f[0] for f in features]
    (out / "features.txt").write_text("\n".join(names) + "\n")
    m = shared()["summary"]
    return {"task": name, "source": sources, "features": names, "n_features": len(names),
            "feature_units": {f[0]: f[2] for f in features},
            "feature_train_p01_p50_p99": _percentiles(Xtr, names),
            "feature_train_mean": {n: float(Xtr[:, i].mean()) for i, n in enumerate(names)},
            "feature_is_integer": {n: bool(np.all(Xtr[:, i] == np.round(Xtr[:, i]))) for i, n in enumerate(names)},
            "missing_values": "none: every descriptor is defined for every peptide",
            "training_fitted_constants": "none in the inputs",
            "unit": "parent-protein group", "group_rule": GROUP_RULE, "split_rule": SPLIT_RULE, "cap_rule": CAP_RULE,
            "cap": CAP[name], "selection": m["tasks"][name], "groups_of_all_tasks": m["groups"],
            "reference_proteome": m["reference_proteome"], "cross_task_overlap": m["cross_task_overlap"],
            "cysteine": "carbamidomethyl-cysteine in every measurement (the fixed modification of the source)",
            "seed": SEED, "versions": {"numpy": np.__version__}, **extra}


def _target_stats(y: np.ndarray) -> dict:
    return {"target_mean": float(y.mean()), "target_sd": float(y.std(ddof=1)), "target_median": float(np.median(y)),
            "target_min": float(y.min()), "target_max": float(y.max()),
            "mae_of_the_median": float(np.mean(np.abs(y - np.median(y))))}


def prepare_peptide_rt(out: Path) -> dict:
    name = "peptide_rt"
    S = shared()
    sel = _selected(name)
    rt, _ = _read_rt()
    runs = S["runs"]
    rows = rt[rt["peptide"].isin(set(sel["peptide"]))].join(runs[["slope", "intercept"]], on="raw")
    rows = rows[rows["slope"].notna()]                                    # the runs that could be calibrated
    rows["calibrated"] = rows["intercept"] + rows["slope"] * rows["rt"]
    per_run = rows.groupby(["peptide", "raw"], sort=False).agg(rt=("rt", "median"), calibrated=("calibrated", "median"))
    per = per_run.groupby("peptide").agg(y=("calibrated", "median"), raw_min=("rt", "median"), n_runs=("rt", "size"),
                                         sd_calibrated=("calibrated", "std"), sd_raw=("rt", "std"))
    sel = sel.join(per, on="peptide")
    assert sel["y"].notna().all() and len(sel) == sel["peptide"].nunique()
    sel["n_rows"] = sel["peptide"].map(rows.groupby("peptide").size())
    # the pool set (measurement batch) of every run, from its file name: stored per item, never an input
    per_run = per_run.reset_index()
    per_run["batch"] = per_run["raw"].str.extract(RT_BATCH)[0]
    assert per_run["batch"].notna().all()
    sel["batch"] = sel["peptide"].map(per_run.groupby("peptide")["batch"].agg(lambda v: "+".join(sorted(set(v)))))
    X = seq_descriptors(sel["peptide"].tolist(), terminal=True)
    per_split = {}
    for sp in ("train", "dev", "test"):
        k = (sel["split"] == sp).to_numpy()
        d = sel[k]
        np.savez_compressed(out / f"{sp}.npz", X=X[k], y=d["y"].to_numpy(dtype=np.float64),
                            group=d["group"].to_numpy().astype(str), peptide=d["peptide"].to_numpy().astype(str),
                            median_uncalibrated_min=d["raw_min"].to_numpy(dtype=np.float64),
                            n_runs=d["n_runs"].to_numpy(dtype=np.int64), batch=d["batch"].to_numpy().astype(str))
        per_split[sp] = {"n": int(k.sum()), "peptides": int(k.sum()), "units": int(d["group"].nunique()),
                         "source_rows": int(d["n_rows"].sum()), "run_measurements": int(d["n_runs"].sum()),
                         "by_batch": _tally(d["batch"])}
        if sp != "test":                                                   # no statistic of the test targets is kept
            per_split[sp] |= _target_stats(d["y"].to_numpy())
    m, std = S["summary"]["rt"], S["standards"]
    return _common_meta(out, name, RT_FEATURES, X[(sel["split"] == "train").to_numpy()], {
        "name": "ProteomeTools retention times (Zolg et al. 2017, Nat Methods 14:259; PRIDE PXD004732) as processed "
                "for ProteomicsML, data set ProteomeTools_RT, file large.zip at commit 4d88035 of "
                "ProteomicsML/ProteomicsML (CC BY 4.0)"}, {
        "n": int(len(sel)), "split": per_split, "source_counts": m,
        "length_min_max": [int(sel["peptide"].str.len().min()), int(sel["peptide"].str.len().max())],
        "target": "calibrated retention time in minutes: the median over a peptide's runs of intercept(run) + "
                  "slope(run) * retention time, each run's line fitted to its spiked-in standards only",
        "target_column_as_deposited": "retention time of the run in minutes, not a calibrated iRT",
        "calibration": {"standards": {r.peptide: {"runs": int(r.n_runs), "reference_min": float(r.reference_min)}
                                      for r in std.itertuples()},
                        "standard_rule": f"a sequence found in at least {STANDARD_MIN_RUN_SHARE:.0%} of the runs "
                                         "that is in no human reference protein",
                        "reference": "the median over the calibrated runs of a standard's retention time in a run",
                        "line": "Theil-Sen (scipy.stats.theilslopes), reference on the run's minutes, per run",
                        "min_standards_per_run": MIN_STANDARDS_PER_RUN,
                        "fitted_on": "the standards alone, which are items of no split"},
        "aggregation": "rows of a peptide in a run -> their median; runs of a peptide -> the median",
        "left_out": {"sequences that are retention-time standards": m["standards"],
                     "library sequences without a calibrated run":
                         m["library_sequences"] - m["library_sequences_with_a_calibrated_run"],
                     "sequences in no human reference protein": m["not_in_a_human_reference_protein"],
                     "eligible peptides beyond the cap": S["summary"]["tasks"][name]["pool_peptides"] - int(len(sel))},
        "runs_per_peptide_train_p01_p50_p99": [float(np.percentile(sel.loc[sel["split"] == "train", "n_runs"], q))
                                               for q in (1, 50, 99)]})


def prepare_peptide_ccs(out: Path) -> dict:
    name = "peptide_ccs"
    S = shared()
    sel = _selected(name)
    t = _read_ccs()
    t = t[t["experiment_ok"] & t["unmodified"] & t["peptide"].isin(set(sel["peptide"]))]
    item = t.groupby(["peptide", "charge"], sort=True).agg(
        y=("CCS", "median"), n_values=("CCS", "size"), spread=("CCS", lambda v: float(v.max() - v.min())),
        tables=("table", lambda v: "+".join(sorted(set(v))))).reset_index()
    item = item.merge(sel, on="peptide", how="left")
    assert item["split"].notna().all() and set(item["peptide"]) == set(sel["peptide"])
    X = seq_descriptors(item["peptide"].tolist(), charges=item["charge"].to_numpy())
    per_split = {}
    for sp in ("train", "dev", "test"):
        k = (item["split"] == sp).to_numpy()
        d = item[k]
        np.savez_compressed(out / f"{sp}.npz", X=X[k], y=d["y"].to_numpy(dtype=np.float64),
                            group=d["group"].to_numpy().astype(str), peptide=d["peptide"].to_numpy().astype(str),
                            charge=d["charge"].to_numpy(dtype=np.int64), n_values=d["n_values"].to_numpy(dtype=np.int64),
                            tables=d["tables"].to_numpy().astype(str))
        per_split[sp] = {"n": int(k.sum()), "peptides": int(d["peptide"].nunique()), "units": int(d["group"].nunique()),
                         "source_rows": int(d["n_values"].sum()), "by_charge": _tally(d["charge"]),
                         "by_table": _tally(d["tables"])}
        if sp != "test":
            per_split[sp] |= _target_stats(d["y"].to_numpy())
            per_split[sp]["target_by_charge"] = {str(c): {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                                                 for c, v in d.groupby("charge")["y"]}
    two = item[(item["split"] == "train") & (item["n_values"] == 2)]
    m = S["summary"]["ccs"]
    return _common_meta(out, name, CCS_FEATURES, X[(item["split"] == "train").to_numpy()], {
        "name": "Meier et al. 2021 (Nat Commun 12:1185, CC BY 4.0; PRIDE PXD019086, PXD010012): the authors' evidence "
                "tables output/evidence_aligned.csv and output/evidence_aligned_PT.csv at commit 5187be8 of "
                "MannLabs/DeepCollisionalCrossSection (MIT)"}, {
        "n": int(len(item)), "split": per_split, "source_counts": m,
        "length_min_max": [int(item["peptide"].str.len().min()), int(item["peptide"].str.len().max())],
        "target": "collision cross section in A^2 (trapped ion mobility, Mason-Schamp), as the authors report it "
                  "after aligning experiments by a constant offset and averaging repeated measurements",
        "human_rule": "the row's experiment is a human (HeLa) sample digested with trypsin or a ProteomeTools set "
                      "of synthetic human tryptic peptides, and the sequence is in a human reference protein",
        "experiments": {k: list(v) for k, v in CCS_EXPERIMENTS.items()},
        "aggregation": "the values of a (peptide, charge) in the two tables (at most one each) -> their median",
        "left_out": {"rows of other experiments (other organisms, LysC, LysN)":
                         int(sum(m["rows"].values()) - m["rows_of_the_named_experiments"]),
                     "rows with a variable modification (oxidised M, acetylated N-terminus)":
                         int(m["rows_of_the_named_experiments"] - m["of_which_unmodified"]),
                     "sequences in no human reference protein": m["not_in_a_human_reference_protein"],
                     "eligible peptides beyond the cap": S["summary"]["tasks"][name]["pool_peptides"] - int(len(sel))},
        "repeatability_train": {"items_with_a_value_in_both_tables": int(len(two)),
                                "median_abs_difference_A2": float(two["spread"].median()),
                                "median_abs_relative_difference": float((two["spread"] / two["y"]).median())}})


def _read_intensities(rows: dict) -> np.ndarray:
    """`intensities_raw` of the given (file, row) pairs, in their order. The files are compressed column by
    column, so each is read in consecutive blocks and the wanted rows are kept."""
    import h5py

    out = np.empty((len(rows["row"]), N_ION), dtype=np.float64)
    for fid, path in enumerate(fi_files()):
        want = np.flatnonzero(rows["fid"] == fid)
        want = want[np.argsort(rows["row"][want], kind="stable")]
        r = rows["row"][want]
        with h5py.File(path, "r") as f:
            ds = f["intensities_raw"]
            for a in range(0, ds.shape[0], 53_032):
                lo, hi = np.searchsorted(r, [a, a + 53_032])
                if hi > lo:
                    out[want[lo:hi]] = ds[a: a + 53_032][r[lo:hi] - a]
    return out


def prepare_peptide_fragment_intensity(out: Path) -> dict:
    import pandas as pd

    name = "peptide_fragment_intensity"
    S = shared()
    sel = _selected(name)
    z = np.load(S["dir"] / "fi_rows.npz")
    rows = {k: z[k] for k in ("fid", "row", "charge", "peptide")}
    Y = _read_intensities(rows)
    # the source's -1 against the chemistry rule, for every spectrum read
    length = np.char.str_len(rows["peptide"])
    valid = ion_valid(length, rows["charge"])
    mask_mismatch = int(((Y >= 0) != valid).sum())
    assert mask_mismatch == 0, f"{mask_mismatch} entries where the source's -1 is not the chemistry rule"
    assert ((Y[valid] >= 0) & (Y[valid] <= 1)).all() and (Y[~valid] == -1).all()
    # replicate spectra of a (peptide, precursor charge) -> the median of every ion
    pair = pd.DataFrame({"peptide": rows["peptide"], "charge": rows["charge"]})
    gid = pair.groupby(["peptide", "charge"], sort=True).ngroup().to_numpy()
    order = np.argsort(gid, kind="stable")
    start = np.flatnonzero(np.r_[True, np.diff(gid[order]) != 0])
    end = np.r_[start[1:], len(order)]
    item = pair.iloc[order[start]].reset_index(drop=True)
    item["n_spectra"] = end - start
    y = np.stack([np.median(Y[order[a:b]], axis=0) for a, b in zip(start, end)])
    v = ion_valid(item["peptide"].str.len().to_numpy(), item["charge"].to_numpy())
    assert ((y >= 0) == v).all()
    y = np.where(v, y, -1.0)                          # the stored mask is the chemistry rule, whatever the source holds
    item = item.merge(sel, on="peptide", how="left")
    assert item["split"].notna().all() and set(item["peptide"]) == set(sel["peptide"])
    positive = (np.where(v, y, 0.0) > 0).any(axis=1)
    n_no_positive = int((~positive).sum())
    item, y, v = item[positive].reset_index(drop=True), y[positive], v[positive]
    per_split, Xtr = {}, None
    for sp in ("train", "dev", "test"):
        k = (item["split"] == sp).to_numpy()
        d = item[k]
        X = np.concatenate([ion_descriptors(d["peptide"].tolist()[a: a + 2048], d["charge"].to_numpy()[a: a + 2048])
                            for a in range(0, len(d), 2048)])
        np.savez_compressed(out / f"{sp}.npz", X=X, y=y[k].astype(np.float32),
                            group=d["group"].to_numpy().astype(str), peptide=d["peptide"].to_numpy().astype(str),
                            charge=d["charge"].to_numpy(dtype=np.int64),
                            n_spectra=d["n_spectra"].to_numpy(dtype=np.int64))
        per_split[sp] = {"n": int(k.sum()), "spectra": int(k.sum()), "peptides": int(d["peptide"].nunique()),
                         "units": int(d["group"].nunique()), "source_spectra": int(d["n_spectra"].sum()),
                         "ions_that_can_exist": int(v[k].sum()), "by_precursor_charge": _tally(d["charge"])}
        if sp == "train":
            Xtr = X[v[k]]                                                  # the ions that can exist, one row each
            yk = y[k]
            flat = np.where(v[k], yk, 0.0)
            per_split[sp] |= {
                "share_of_possible_ions_measured_as_zero": float(np.mean(yk[v[k]] == 0)),
                "share_of_spectra_whose_largest_intensity_is_1": float(np.mean(np.isclose(flat.max(axis=1), 1.0))),
                "mean_cosine_of_a_flat_spectrum": float(np.mean(flat.sum(axis=1) / np.sqrt(v[k].sum(axis=1))
                                                                / np.linalg.norm(flat, axis=1))),
                "mean_intensity_of_possible_ions": float(yk[v[k]].mean())}
    m = S["summary"]["fi"]
    meta = _common_meta(out, name, ION_UNITS, Xtr, {
        "name": "ProteomeTools HCD spectra (Zolg et al. 2017; PRIDE PXD004732) as annotated and deposited with Prosit "
                "(Gessulat et al. 2019): Figshare doi:10.6084/m9.figshare.6860261.v1, Apache 2.0, holdout_hcd.hdf5 and "
                "traintest_hcd.hdf5; ProteomicsML data set ProteomeTools_FI"}, {
        "n": int(len(item)), "split": per_split, "source_counts": m,
        "length_min_max": [int(item["peptide"].str.len().min()), int(item["peptide"].str.len().max())],
        "target": "measured relative intensity of every candidate b and y ion (the source's intensities_raw, "
                  "between 0 and 1), -1 where the ion cannot exist; a measured zero is a zero",
        "condition": {"fragmentation": "HCD", "nominal_normalised_collision_energy": FI_NCE, "readout": "Orbitrap",
                      "method": "the producer's survey method (raw files tagged DDA)"},
        "precursor_charge": "an input descriptor; every precursor charge of the source (1 to 6) is kept",
        "aggregation": "the spectra of a (peptide, precursor charge) at the fixed condition -> the median of every ion",
        "ion_layout": {"n_ions": N_ION, "index": "(fragment_length - 1) * 6 + series * 3 + (fragment_charge - 1)",
                       "series": {"0": "y", "1": "b"}, "fragment_length": [1, N_POS], "fragment_charge": [1, 3],
                       "ions": ion_layout()},
        "mask_rule": "an ion can exist if fragment_length <= peptide length - 1 and fragment_charge <= precursor charge",
        "left_out": {"spectra at other collision energies":
                         int(sum(m["spectra"].values()) - m["spectra_at_the_fixed_energy"]),
                     "spectra of peptides with oxidised methionine":
                         int(m["spectra_at_the_fixed_energy"] - m["of_which_unmodified"]),
                     "sequences in no human reference protein": m["not_in_a_human_reference_protein"],
                     "eligible peptides beyond the cap": S["summary"]["tasks"][name]["pool_peptides"] - int(len(sel)),
                     "(peptide, charge) pairs whose median spectrum has no positive intensity": n_no_positive}})
    meta["missing_values"] = "none; an ion that cannot exist has every descriptor 0, target -1, and is not scored"
    meta["feature_statistics_over"] = "the ions that can exist in the training spectra"
    return meta


PREPARE = {"PRT-01": prepare_peptide_rt, "PRT-02": prepare_peptide_ccs, "PRT-03": prepare_peptide_fragment_intensity}
