"""Aqueous solubility of existing compounds (AqSolDB): MOL-04.

Each record's published structure is standardised with RDKit (parse, largest organic fragment, uncharge) and
described by a fixed panel of named descriptors plus the Wildman-Crippen logP; the target is the curated log
solubility (log mol/L). Records with more than one component (salts, hydrates, mixtures) are left out, because the
measured solubility is not the parent's, and so are structures without carbon or with an element outside
H B C N O F Si P S Cl Br I. Records with the same parent InChIKey are merged (mean target).

The unit is the Bemis-Murcko scaffold of the parent (a ring-free molecule is its own unit), and whole units go to
train / dev / test by a hash of the scaffold (50 / 15 / 35). `<split>_in_esol_training.npy` marks the compounds
that are also in the training set of the ESOL equation (Delaney 2004).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import fetch, raw
from ._csv import exact_column

SOURCES = {  # file under $BIOWSP_RAW: (url, sha256)
    "mol/aqsoldb/dataverse_curated-solubility-dataset.csv": (
        "https://dataverse.harvard.edu/api/access/datafile/3407241?format=original",
        "7c47e021d03a5720f53cfddb7aef90c8911ea276a36306c839798733d8630332"),
    "mol/aqsoldb/delaney-processed.csv": (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189"),
}
ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
SPLIT_SEED, SPLIT_CUTS = 0, (("train", 0.50), ("dev", 0.65), ("test", 1.0))

# (name, meaning, unit), in the order of features.txt
DESCRIPTORS = [
    ("mol_wt", "average molecular weight", "g/mol"),
    ("n_heavy", "heavy (non-hydrogen) atoms", "count"),
    ("n_c", "carbon atoms", "count"),
    ("n_n", "nitrogen atoms", "count"),
    ("n_o", "oxygen atoms", "count"),
    ("n_s", "sulfur atoms", "count"),
    ("n_p", "phosphorus atoms", "count"),
    ("n_f", "fluorine atoms", "count"),
    ("n_cl", "chlorine atoms", "count"),
    ("n_br", "bromine atoms", "count"),
    ("n_i", "iodine atoms", "count"),
    ("n_aromatic_atoms", "heavy atoms in aromatic rings", "count"),
    ("aromatic_proportion", "n_aromatic_atoms / n_heavy", "0 to 1"),
    ("n_rings", "rings (smallest set of smallest rings)", "count"),
    ("n_aromatic_rings", "aromatic rings", "count"),
    ("n_aliphatic_rings", "non-aromatic rings", "count"),
    ("n_rotatable", "rotatable bonds (RDKit's strict definition)", "count"),
    ("fraction_csp3", "sp3 carbons / all carbons", "0 to 1"),
    ("tpsa", "topological polar surface area (Ertl; N and O contributions)", "A^2"),
    ("n_hbd", "hydrogen-bond donor atoms (RDKit NumHDonors; each donating atom counted once)", "count"),
    ("n_hba", "hydrogen-bond acceptor atoms (RDKit NumHAcceptors; excludes non-accepting heteroatoms)", "count"),
    ("net_charge", "sum of formal charges after uncharging (non-zero only for permanent charges)", "e"),
    ("carboxylic_acid", "carboxylic acid groups, -C(=O)OH", "count"),
    ("ester", "carboxylic ester groups, C-C(=O)O-C", "count"),
    ("amide", "amide groups, N-C(=O)-C", "count"),
    ("amine_aliphatic", "basic sp3 amine nitrogens: not amide, sulfonamide or aniline, not bonded to N or O", "count"),
    ("amine_aromatic", "amine nitrogens bonded to an aromatic ring (aniline type), not amide or sulfonamide", "count"),
    ("quaternary_n", "quaternary ammonium nitrogens (four substituents, no H)", "count"),
    ("hydroxyl", "aliphatic hydroxyl groups, O-H on an sp3 carbon", "count"),
    ("phenol", "hydroxyl groups on an aromatic carbon", "count"),
    ("ether", "ether oxygens, C-O-C with neither carbon a carbonyl", "count"),
    ("carbonyl", "ketone and aldehyde carbonyls", "count"),
    ("nitro", "nitro groups", "count"),
    ("nitrile", "nitrile groups", "count"),
    ("sulfonamide", "sulfonamide groups, S(=O)(=O)-N", "count"),
    ("sulfonic_acid", "sulfonic acid and sulfate groups, S(=O)(=O)-OH", "count"),
    ("aromatic_n", "aromatic nitrogens without a hydrogen (pyridine type)", "count"),
    ("aromatic_nh", "aromatic nitrogens bearing a hydrogen (pyrrole, indole type)", "count"),
    ("amidine", "amidine and guanidine groups, N-C=N", "count"),
]
CALC_LOGP = ("calc_logp", "calculated octanol/water logP of the neutral molecule (Wildman-Crippen atom "
                          "contributions, as in RDKit)", "log units")
SMARTS = {
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "amine_aliphatic": "[NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-a);!$(N-[#7,#8]);!$(N-C#N)]",
    "amine_aromatic": "[NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-[#7,#8])]-a",
    "quaternary_n": "[NX4+;H0]",
    "hydroxyl": "[OX2H][CX4]",
    "phenol": "[OX2H]c",
    "ether": "[OD2]([#6;!$(C=O)])[#6;!$(C=O)]",
    "carbonyl": "[CX3;$(C([#6,#1])[#6,#1])]=[OX1]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "nitrile": "[CX2]#[NX1]",
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "sulfonic_acid": "[SX4](=O)(=O)[OX2H1]",
    "aromatic_n": "[nX2]",
    "aromatic_nh": "[nX3;H1]",
    "amidine": "[NX3][CX3]=[NX2]",
}
_PATTERNS: dict = {}


def _chem():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not _PATTERNS:
        _PATTERNS.update({k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()})
    return Chem


def standardise(smiles: str):
    """(parent mol or None, number of components, reason it is unusable or None)."""
    Chem = _chem()
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None, 0, "unparseable"
    n = len(Chem.GetMolFrags(mol))
    mol = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(mol))
    el = {a.GetSymbol() for a in mol.GetAtoms()}
    if "C" not in el:
        return None, n, "no carbon"
    if el - ELEMENTS:
        return None, n, "element outside H B C N O F Si P S Cl Br I"
    return mol, n, None


def descriptors(mol) -> list[float]:
    """The descriptor panel of one parent molecule, then its Crippen logP."""
    Chem = _chem()
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

    cnt = lambda s: sum(a.GetSymbol() == s for a in mol.GetAtoms())  # noqa: E731
    nh = mol.GetNumHeavyAtoms()
    na = sum(a.GetIsAromatic() for a in mol.GetAtoms())
    v = {"mol_wt": Descriptors.MolWt(mol), "n_heavy": nh, "n_c": cnt("C"), "n_n": cnt("N"), "n_o": cnt("O"),
         "n_s": cnt("S"), "n_p": cnt("P"), "n_f": cnt("F"), "n_cl": cnt("Cl"), "n_br": cnt("Br"), "n_i": cnt("I"),
         "n_aromatic_atoms": na, "aromatic_proportion": na / nh if nh else 0.0,
         "n_rings": rdMolDescriptors.CalcNumRings(mol), "n_aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
         "n_aliphatic_rings": rdMolDescriptors.CalcNumAliphaticRings(mol),
         "n_rotatable": rdMolDescriptors.CalcNumRotatableBonds(mol, True),
         "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(mol), "tpsa": rdMolDescriptors.CalcTPSA(mol),
         "n_hbd": Lipinski.NumHDonors(mol), "n_hba": Lipinski.NumHAcceptors(mol), "net_charge": Chem.GetFormalCharge(mol)}
    v |= {k: len(mol.GetSubstructMatches(p)) for k, p in _PATTERNS.items()}
    return [float(v[name]) for name, _, _ in DESCRIPTORS] + [float(Crippen.MolLogP(mol))]


def unit_of(mol) -> str:
    """The Bemis-Murcko scaffold; a ring-free molecule has none and is its own unit (its InChIKey)."""
    Chem = _chem()
    from rdkit.Chem.Scaffolds import MurckoScaffold

    s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return s if s else "acyclic:" + Chem.MolToInchiKey(mol)


def split_of(unit: str) -> str:
    u = int(hashlib.sha256(f"{SPLIT_SEED}:{unit}".encode()).hexdigest()[:16], 16) / 2 ** 64
    return next(s for s, cut in SPLIT_CUTS if u < cut)


def feature_names() -> list[str]:
    return [d[0] for d in DESCRIPTORS] + [CALC_LOGP[0]]


def prepare_aqsoldb_logs(out: Path) -> dict:
    import pandas as pd
    import rdkit

    Chem = _chem()
    files = {name: fetch(url, raw(name), sha) for name, (url, sha) in SOURCES.items()}
    table = files["mol/aqsoldb/dataverse_curated-solubility-dataset.csv"]
    df = pd.read_csv(table)
    solubility = exact_column(df.Solubility, pd.read_csv(table, usecols=["Solubility"], dtype=str).Solubility)
    rows = list(zip(df.ID, df.SMILES, solubility))

    # standardise, then merge records with the same parent (mean target)
    left_out, by_key = {}, {}
    for sid, smi, y in rows:
        mol, n, why = standardise(smi)
        if why is None and n > 1:
            why = "more than one component (salt, hydrate or mixture)"
        if why:
            left_out[why] = left_out.get(why, 0) + 1
            continue
        by_key.setdefault(Chem.MolToInchiKey(mol), []).append((sid, mol, y, n))
    recs, n_dup = [], 0
    for key in sorted(by_key):
        g = by_key[key]
        if len(g) > 1:
            n_dup += len(g) - 1
        recs.append((key, g[0][0], g[0][1], float(np.mean([x[2] for x in g])), g[0][3]))
    X = np.array([descriptors(m) for _, _, m, _, _ in recs], dtype=np.float64)
    y = np.array([r[3] for r in recs], dtype=np.float64)
    unit = np.array([unit_of(r[2]) for r in recs])
    split = np.array([split_of(u) for u in unit])
    smiles = np.array([Chem.MolToSmiles(r[2]) for r in recs])
    inchikey = np.array([r[0] for r in recs])
    names = feature_names()
    (out / "features.txt").write_text("\n".join(names) + "\n")
    per = {}
    for s in ("train", "dev", "test"):
        k = split == s
        np.savez_compressed(out / f"{s}.npz", X=X[k], y=y[k], unit=unit[k], smiles=smiles[k],
                            inchikey=inchikey[k], source_id=np.array([str(r[1]) for r in recs])[k])
        per[s] = {"n": int(k.sum()), "units": int(len(set(unit[k]))),
                  "acyclic_units": int(sum(u.startswith("acyclic:") for u in set(unit[k]))),
                  "target_mean": float(y[k].mean()), "target_sd": float(y[k].std(ddof=1)),
                  "target_min": float(y[k].min()), "target_max": float(y[k].max())}

    # which compounds are also in the training set of the ESOL equation
    esol = set()
    for smi in pd.read_csv(files["mol/aqsoldb/delaney-processed.csv"])["smiles"]:
        mol, _, why = standardise(smi)
        if why is None:
            esol.add(Chem.MolToInchiKey(mol))
    overlap = {}
    for s in ("train", "dev", "test"):
        ik = np.load(out / f"{s}.npz")["inchikey"]
        hit = np.array([k in esol for k in ik])
        np.save(out / f"{s}_in_esol_training.npy", hit)
        overlap[s] = int(hit.sum())

    tr = X[split == "train"]
    return {"task": "aqsoldb_logs",
            "source": {"name": "AqSolDB (Sorkun, Khetan and Er 2019, Sci Data 6:143), Harvard Dataverse "
                               "doi:10.7910/DVN/OVHAW8 version 1.0, CC0 1.0; the ESOL training set (Delaney 2004) "
                               "as distributed by MoleculeNet, for the overlap flags",
                       "files": {name: sha for name, (_, sha) in SOURCES.items()}},
            "target": "log solubility in water (log mol/L), the mean over records of the same parent",
            "n_source_records": len(rows), "left_out": left_out, "n_duplicate_records_merged": n_dup,
            "n": int(len(recs)), "split": per,
            "split_rule": f"unit = Bemis-Murcko scaffold of the parent (a ring-free molecule is its own unit); "
                          f"u = first 8 bytes of sha256('{SPLIT_SEED}:' + unit) / 2^64; train u < 0.50, dev u < 0.65, "
                          f"test otherwise",
            "features": names, "n_features": len(names),
            "feature_descriptions": {n_: f"{d} ({u})" for n_, d, u in DESCRIPTORS + [CALC_LOGP]},
            "feature_train_p01_p50_p99": {n_: [float(np.percentile(tr[:, i], q)) for q in (1, 50, 99)]
                                          for i, n_ in enumerate(names)},
            "feature_is_integer": {n_: bool(np.all(tr[:, i] == np.round(tr[:, i]))) for i, n_ in enumerate(names)},
            "esol_training_overlap": overlap,
            "standardisation": "RDKit: parse, largest organic fragment, Uncharger",
            "versions": {"rdkit": rdkit.__version__, "numpy": np.__version__}, "seed": SPLIT_SEED}


PREPARE = {"MOL-04": prepare_aqsoldb_logs}
