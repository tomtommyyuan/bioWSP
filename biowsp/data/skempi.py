"""PPI-02: the change in binding free energy of a human protein complex caused by one amino-acid substitution.

Sources (downloaded once into $BIOWSP_RAW/skempi/):
  - SKEMPI 2.0 (Jankauskaite et al. 2019, CC BY 4.0, https://life.bsc.es/pid/skempi2): the measurement table
    `skempi_v2.csv` and the cleaned reference structures `SKEMPI2_PDBs.tgz`;
  - the RCSB GraphQL metadata (source organism, chains, canonical sequences, UniProt accessions; CC0) of the 345
    PDB entries the table names, fetched live and stored in a canonical JSON form whose sha256 is checked.

Items. Rows qualify when the mutation is one standard substitution, both affinities are exact positive molar
numbers whose raw and parsed columns agree, the temperature is an explicit Kelvin value in 250..400 (rows marked
"assumed" are left out) and every named interface chain is of exclusively human (taxon 9606) source. The five
T-cell-receptor / peptide-MHC complexes are outside the task's scope and are removed. One item is one key
complex + cleaned substitution + temperature; its target is the median over its reports of
(R / 4184) * T * (ln Kd_mutant - ln Kd_wild_type) in kcal/mol (positive = weaker binding), after byte-identical
duplicate rows are dropped.

Inputs (52, unscaled): one-hot wild-type and mutant residues, three scale differences (Kyte-Doolittle hydropathy,
heavy side-chain atoms, formal charge), Shrake-Rupley surfaces of the wild-type residue unbound / bound / buried,
heavy-atom contacts with the partner and the own side, the buried interface area of the complex and the
measurement temperature, all computed from the wild-type structure.

Split: whole homology components of complexes. Complexes are joined by a shared PDB entry, a shared UniProt
accession, SKEMPI's hold-out relations, or a pair of interacting chains (>= 30 residues) at >= 30% identity over
>= 70% of the shorter chain (free-end-gap alignment). Components are ordered by sha256 of a fixed key and cut
60% / 20% / 20% (by component count) into train / dev / test.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import re
import statistics
import tarfile
import urllib.request
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from . import fetch, raw, sha256_file

SOURCE = "skempi"
SPLITS = ("train", "dev", "test")

CSV_URL = "https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv"
CSV_SHA256 = "76f8e60d09eaa4f05fb265063886859a86895c0b2fb225e31fe82928a883972d"
PDBS_URL = "https://life.bsc.es/pid/skempi2/database/download/SKEMPI2_PDBs.tgz"
PDBS_SHA256 = "82418131a3864aa8484ea6ec300e58f9bc0349e21530f83f7ce336b41589a95a"
RCSB_URL = "https://data.rcsb.org/graphql"
# sha256 of the canonical form (see `canonical_rcsb`) of RCSB answers known to rebuild the published splits.
RCSB_KNOWN = {
    "c1518cb641862f0e1de348e1e8282c4e032bf49a03c638a8767926bbef6764dc": "the answer the splits were built from",
    "ba9eeb086929e4c70b494be2dd5477ece2b91fc16581f141705dae7233f502bd": ("a later answer; its changes reach no "
                                                                         "item, and the splits are identical"),
}

# T-cell-receptor / peptide-MHC complexes (SKEMPI hold-out type `TCR/pMHC`): outside the task's scope, removed in
# full before anything is keyed, labelled or split.
EXCLUDED_COMPLEXES = {
    "1OGA_ABC_DE": "HLA-A2 plus flu peptide / JM22 TCR",
    "2BNQ_ABC_DE": "HLA-A2 plus NY-ESO peptide / 1G4 TCR",
    "2BNR_ABC_DE": "HLA-A2 plus NY-ESO peptide / 1G4 TCR",
    "4JFF_ABC_DE": "HLA-A2 plus MART-1 peptide / a24b17 TCR",
    "4L3E_ABC_DE": "HLA-A2 plus MART-1 peptide / DMF5 TCR",
}
# The fixed hash key of the published splits: its exact bytes decide every split.
SPLIT_KEY = bytes.fromhex("7031302d70706930322d7631").decode()
SPLIT_SHARES = {"train": 0.60, "dev": 0.20, "test": 0.20}

# ------------------------------------------------------------------------------------------------ fixed constants
R_KCAL = 8.31446261815324 / 4184.0
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
MUTATION = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([ACDEFGHIKLMNPQRSTVWY])\Z")
REQUIRED = {"#Pdb", "Mutation(s)_PDB", "Mutation(s)_cleaned", "Hold_out_type",
            "Hold_out_proteins", "Affinity_mut (M)", "Affinity_wt (M)",
            "Affinity_mut_parsed", "Affinity_wt_parsed", "Temperature", "Reference", "Method"}
AA = "ACDEFGHIKLMNPQRSTVWY"
AA3 = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
               "ARNDCQEGHILKMFPSTWYV"))
# Kyte & Doolittle (1982) hydropathy scale.
HYDROPATHY = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2,
              "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
              "Y": -1.3, "V": 4.2}
# Heavy atoms of the side chain (every atom of the residue beyond N, CA, C and O).
SIDE_CHAIN_HEAVY = {"G": 0, "A": 1, "S": 2, "C": 2, "T": 3, "V": 3, "P": 3, "N": 4, "D": 4, "L": 4, "I": 4,
                    "M": 4, "Q": 5, "E": 5, "K": 5, "H": 6, "R": 7, "F": 7, "Y": 8, "W": 10}
# Formal side-chain charge at pH 7 (histidine 0).
FORMAL_CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0}
# Shrake-Rupley surface: Bondi radii, a 1.4 A probe, a fixed 256-point golden-spiral sphere per atom.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
VDW_DEFAULT = 1.70
PROBE = 1.4
SPHERE_POINTS = 256
CONTACT_RADII = (5.0, 8.0)
# Homology: free-end-gap alignment scored match 1, mismatch -0.25, gap -2; an edge at >= 30% identity over >= 70%
# of the shorter chain, for chains of at least 30 residues.
ALIGN_MATCH, ALIGN_MISMATCH, ALIGN_GAP = 1.0, -0.25, -2.0
HOMOLOGY_IDENTITY, HOMOLOGY_COVERAGE, HOMOLOGY_MIN_CHAIN = 0.30, 0.70, 30
# A pH written in the source's Notes; read only to flag a key whose reports are a pH series.
PH_IN_NOTES = re.compile(r"\bp[hH]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)

FEATURE_TABLE: list[tuple[str, str, str]] = (
    [(f"wt_{a}", f"the replaced (wild-type) residue is {a}", "0 or 1") for a in AA]
    + [(f"mut_{a}", f"the residue that replaces it is {a}", "0 or 1") for a in AA]
    + [("d_hydropathy", "Kyte-Doolittle hydropathy of the new residue minus the old one", "hydropathy units"),
       ("d_sidechain_heavy_atoms", "heavy side-chain atoms of the new residue minus the old one", "atoms"),
       ("d_formal_charge", "formal side-chain charge at pH 7 of the new residue minus the old one", "charge"),
       ("sasa_unbound_A2", "solvent-accessible surface of the wild-type residue with the partner removed",
        "square angstroms"),
       ("sasa_bound_A2", "the same residue's solvent-accessible surface in the whole complex", "square angstroms"),
       ("sasa_buried_A2", "surface of the residue buried by binding the partner (unbound minus bound)",
        "square angstroms"),
       ("min_dist_partner_A", "shortest distance from a heavy atom of the residue to a heavy atom of the partner",
        "angstroms"),
       ("partner_atoms_5A", "partner heavy atoms within 5 A of a heavy atom of the residue", "atoms"),
       ("partner_atoms_8A", "partner heavy atoms within 8 A of a heavy atom of the residue", "atoms"),
       ("own_side_atoms_8A", "heavy atoms of the residue's own side within 8 A of it, itself excluded", "atoms"),
       ("interface_area_A2", "area buried between the two sides of the whole complex", "square angstroms"),
       ("temperature_K", "the temperature at which this affinity pair was measured, as the source records it",
        "kelvin")]
)
INTEGER_FEATURES = {f for f, _, u in FEATURE_TABLE if u in ("0 or 1", "atoms", "charge")}
SPLIT_RULE = ("whole homology components: components sorted by sha256 of '<fixed key>|<component id>', the first "
              "60% of components to train, the next 20% to dev, the last 20% to test; every component's items are "
              "in one split")
LABEL_RULE = ("the median of the reports at the key 'complex + cleaned single substitution + explicitly recorded "
              "temperature', each report being (R/4184) * T * (ln Kd_mutant - ln Kd_reference) in kcal/mol from "
              "that row's own exact molar affinities; positive means weaker binding")


def _raw(*parts: str) -> Path:
    return raw(SOURCE, *parts)


def features() -> list[str]:
    return [f for f, _, _ in FEATURE_TABLE]


# ------------------------------------------------------------------------------------------------ the sources
def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("SKEMPI CSV schema mismatch")
        return list(reader)


def canonical_rcsb(payload: dict) -> bytes:
    """The RCSB answer with entries, entities, organisms and identifier lists in a fixed order, so that transport
    and list order do not change its digest (a changed record does)."""
    value = copy.deepcopy(payload)
    entries = value.get("data", {}).get("entries")
    if value.get("errors") or not isinstance(entries, list) or any(x is None for x in entries):
        raise ValueError("incomplete or failed RCSB query")
    for entry in entries:
        entities = entry.get("polymer_entities") or []
        entities.sort(key=lambda x: x["rcsb_id"])
        for entity in entities:
            organisms = entity.get("rcsb_entity_source_organism")
            if organisms is not None:
                organisms.sort(key=lambda x: json.dumps(x, sort_keys=True))
            identifiers = entity["rcsb_polymer_entity_container_identifiers"]
            for key in ("auth_asym_ids", "uniprot_ids"):
                if identifiers.get(key) is not None:
                    identifiers[key] = sorted(identifiers[key])
    entries.sort(key=lambda x: x["rcsb_id"])
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def rcsb_entities(csv_path: Path) -> Path:
    """The RCSB metadata of every PDB entry the table names, in canonical form.

    RCSB is a live resource: the answer is fetched once and kept. An answer whose canonical digest is not one of
    `RCSB_KNOWN` may have changed a record that reaches an item; it is used with a warning, and `biowsp verify
    PPI-02` then shows whether the splits still equal the published ones.
    """
    dest = _raw("skempi_rcsb_entities.json")
    if not dest.exists():
        ids = sorted({r["#Pdb"].split("_")[0].upper() for r in _read_csv(csv_path)})
        query = ('{entries(entry_ids:' + json.dumps(ids) + '){rcsb_id polymer_entities{rcsb_id '
                 'entity_poly{pdbx_strand_id pdbx_seq_one_letter_code_can} '
                 'rcsb_entity_source_organism{ncbi_taxonomy_id ncbi_scientific_name} '
                 'rcsb_polymer_entity_container_identifiers{auth_asym_ids uniprot_ids}}}}')
        with urllib.request.urlopen(RCSB_URL + "?" + urlencode({"query": query}), timeout=120) as response:
            body = response.read(10_000_001)
        if len(body) > 10_000_000:
            raise ValueError("unexpected RCSB response size")
        payload = json.loads(body)
        content = canonical_rcsb(payload)
        got = [x["rcsb_id"] for x in payload["data"]["entries"]]
        if len(got) != len(set(got)) or set(got) != set(ids):
            raise ValueError("the RCSB response does not cover each requested PDB entry exactly once")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    digest = sha256_file(dest)
    if digest not in RCSB_KNOWN:
        warnings.warn(f"{dest}: RCSB's metadata of the SKEMPI entries (canonical sha256 {digest[:12]}...) is not "
                      f"an answer the published PPI-02 splits are known to rebuild from; compare the prepared "
                      f"splits with `biowsp verify PPI-02`")
    return dest


def download() -> dict[str, Path]:
    paths = {"csv": fetch(CSV_URL, _raw("skempi_v2.csv"), CSV_SHA256),
             "structures": fetch(PDBS_URL, _raw("SKEMPI2_PDBs.tgz"), PDBS_SHA256)}
    paths["entities"] = rcsb_entities(paths["csv"])
    return paths


# ------------------------------------------------------------------------------- eligibility, labels, grouping
def exact_positive(text: str) -> float:
    """An exact positive number; inequalities and censored values are refused, never stripped."""
    text = text.strip()
    if not NUMBER.fullmatch(text):
        raise ValueError("not an exact number")
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("not finite and positive")
    return value


def label(row: dict) -> float:
    kd_mut = exact_positive(row["Affinity_mut (M)"])
    kd_wt = exact_positive(row["Affinity_wt (M)"])
    temperature = exact_positive(row["Temperature"])
    if not 250 <= temperature <= 400:
        raise ValueError("temperature must be in Kelvin, within 250..400 K")
    return R_KCAL * temperature * (math.log(kd_mut) - math.log(kd_wt))


def chain_metadata(payload: dict) -> dict:
    """{PDB id: {chain: {taxon, uniprot, sequence}}} from the RCSB answer; a mixed or unknown source organism is
    left unresolved (an empty taxon list)."""
    if payload.get("errors") or not isinstance(payload.get("data", {}).get("entries"), list):
        raise ValueError("incomplete RCSB GraphQL response")
    result = {}
    for entry in payload["data"]["entries"]:
        if entry is None:
            raise ValueError("unresolved RCSB entry")
        chains = {}
        for entity in entry.get("polymer_entities") or []:
            ids = entity["rcsb_polymer_entity_container_identifiers"]
            organisms = entity.get("rcsb_entity_source_organism") or []
            taxon = sorted({x["ncbi_taxonomy_id"] for x in organisms}) if organisms and all(
                isinstance(x.get("ncbi_taxonomy_id"), int) for x in organisms) else []
            for chain in ids.get("auth_asym_ids") or []:
                if chain in chains:
                    raise ValueError(f"ambiguous chain {entry['rcsb_id']}:{chain}")
                chains[chain] = {"taxon": taxon, "uniprot": ids.get("uniprot_ids") or [],
                                 "sequence": entity["entity_poly"]["pdbx_seq_one_letter_code_can"]}
        result[entry["rcsb_id"].upper()] = chains
    return result


def complex_metadata(name: str, metadata: dict) -> tuple[str, list[str]]:
    parts = name.split("_")
    if len(parts) != 3 or not parts[1] or not parts[2]:
        return "invalid_complex_id", []
    chains = metadata.get(parts[0].upper(), {})
    required = set(parts[1] + parts[2])
    if not required.issubset(chains):
        return "unresolved_chain", []
    if any(not chains[c]["taxon"] for c in required):
        return "unresolved_taxon", []
    if any(chains[c]["taxon"] != [9606] for c in required):
        return "nonhuman_or_mixed_complex", []
    return "human", sorted({u for c in required for u in chains[c]["uniprot"]})


def grouping(rows: list[dict], metadata: dict) -> dict[str, str]:
    """Provisional groups over all source rows: a shared PDB entry, SKEMPI's hold-out proteins and types, and a
    shared UniProt accession on either side join complexes, transitively."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for row in rows:
        name = row["#Pdb"]
        find(name)
        union(name, "pdb:" + name.split("_")[0].upper())
        for token in (row["Hold_out_proteins"] + "," + row["Hold_out_type"]).split(","):
            if token.strip():
                union(name, token.strip())
        parts = name.split("_")
        if len(parts) == 3:
            for chain in set(parts[1] + parts[2]):
                for uniprot in metadata.get(parts[0].upper(), {}).get(chain, {}).get("uniprot", []):
                    union(name, "uniprot:" + uniprot)
    return {r["#Pdb"]: find(r["#Pdb"]) for r in rows}


def eligible_rows(rows: list[dict], metadata: dict) -> tuple[list[dict], dict]:
    """The rows that pass every gate, in source order (gates applied in this order), and the exclusion counts."""
    groups = grouping(rows, metadata)
    exclusions = Counter()
    eligible = []
    for number, row in enumerate(rows, 2):
        if not MUTATION.fullmatch(row["Mutation(s)_PDB"]):
            exclusions["not_single_standard_substitution"] += 1
            continue
        try:
            for side in ("mut", "wt"):
                value = exact_positive(row[f"Affinity_{side} (M)"])
                parsed = exact_positive(row[f"Affinity_{side}_parsed"])
                if not math.isclose(value, parsed, rel_tol=1e-10):
                    raise ValueError("raw/parsed mismatch")
        except ValueError:
            exclusions["affinity_not_exact_or_inconsistent"] += 1
            continue
        try:
            ddg = label(row)
        except ValueError:
            exclusions["temperature_missing_assumed_or_invalid"] += 1
            continue
        status, uniprot = complex_metadata(row["#Pdb"], metadata)
        if status != "human":
            exclusions[status] += 1
            continue
        eligible.append({"source_line": number, "complex": row["#Pdb"],
                         "mutation_pdb": row["Mutation(s)_PDB"],
                         "mutation_cleaned": row["Mutation(s)_cleaned"],
                         "temperature_K": float(row["Temperature"]),
                         "ddg_kcal_mol": ddg, "reference": row["Reference"],
                         "method": row["Method"], "provisional_group": groups[row["#Pdb"]],
                         "uniprot": uniprot})
    assert sum(exclusions.values()) + len(eligible) == len(rows)
    return eligible, {"source_rows": len(rows), "sequential_exclusions": dict(exclusions),
                      "eligible_measurement_rows": len(eligible),
                      "eligible_complexes": len({r["complex"] for r in eligible})}


def _key(row: dict) -> tuple[str, str, float]:
    return (row["complex"], row["mutation_cleaned"], float(row["temperature_K"]))


def aggregate(eligible: list[dict], raw_rows: dict[int, dict]) -> tuple[list[dict], dict]:
    """One item per complex + cleaned substitution + temperature: byte-identical duplicate rows dropped, the
    target the median of the remaining reports, with their number, range and a pH-series flag."""
    buckets: dict[tuple, list[dict]] = {}
    for row in eligible:
        buckets.setdefault(_key(row), []).append(row)
    items = []
    for key in sorted(buckets):
        rows = buckets[key]
        seen, unique = set(), []
        for row in sorted(rows, key=lambda r: r["source_line"]):
            source = raw_rows[row["source_line"]]
            text = tuple(sorted((str(k), str(v)) for k, v in source.items()))
            if text in seen:
                continue
            seen.add(text)
            unique.append(row)
        values = sorted(r["ddg_kcal_mol"] for r in unique)
        notes = sorted({(raw_rows[r["source_line"]]["Notes"] or "").strip() for r in unique})
        ph = sorted({v for n in notes for v in PH_IN_NOTES.findall(n)}, key=float)
        items.append({"complex": key[0], "mutation_cleaned": key[1], "temperature_K": key[2],
                      "ddg_kcal_mol": float(statistics.median(values)),
                      "n_reports": len(unique), "ddg_range": values[-1] - values[0],
                      "condition_series": "pH" if len(ph) > 1 else None,
                      "provisional_group": unique[0]["provisional_group"]})
    census = {"rows_in_scope": len(eligible), "items": len(items),
              "items_with_several_reports": sum(i["n_reports"] > 1 for i in items),
              "items_that_are_a_ph_series": sum(bool(i["condition_series"]) for i in items),
              "aggregation": "median of the reports at the key; byte-identical duplicate rows removed first"}
    return items, census


# --------------------------------------------------------------------------------------------- sequence homology
def _sphere(n: int = SPHERE_POINTS) -> np.ndarray:
    """A fixed golden-spiral point set on the unit sphere."""
    k = np.arange(n)
    z = 1.0 - (2.0 * k + 1.0) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


UNIT_SPHERE = _sphere()


def align(a: str, b: str) -> tuple[int, int]:
    """(identical columns, aligned columns) of the optimal free-end-gap alignment of two sequences.

    Dynamic programming over the anti-diagonals; each cell takes the best of a diagonal, a vertical and a
    horizontal step (ties in that order) and carries the identities and aligned columns of that choice. `X` never
    counts as an identity.
    """
    n, m = len(a), len(b)
    av = np.frombuffer(a.encode(), dtype=np.uint8)
    bv = np.frombuffer(b.encode(), dtype=np.uint8)
    same = (av[:, None] == bv[None, :]) & (av[:, None] != ord("X"))
    score = np.where(same, ALIGN_MATCH, ALIGN_MISMATCH).astype(np.float32)
    H = np.zeros((n + 1, m + 1), dtype=np.float32)
    M = np.zeros((n + 1, m + 1), dtype=np.int32)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    for d in range(2, n + m + 1):
        i = np.arange(max(1, d - m), min(n, d - 1) + 1)
        if not len(i):
            continue
        j = d - i
        diagonal = H[i - 1, j - 1] + score[i - 1, j - 1]
        vertical = H[i - 1, j] + ALIGN_GAP
        horizontal = H[i, j - 1] + ALIGN_GAP
        best = np.maximum(np.maximum(diagonal, vertical), horizontal)
        take_diagonal = diagonal == best
        take_vertical = (~take_diagonal) & (vertical == best)
        H[i, j] = best
        M[i, j] = np.where(take_diagonal, M[i - 1, j - 1] + same[i - 1, j - 1],
                           np.where(take_vertical, M[i - 1, j], M[i, j - 1]))
        D[i, j] = np.where(take_diagonal, D[i - 1, j - 1] + 1,
                           np.where(take_vertical, D[i - 1, j], D[i, j - 1]))
    ends = np.concatenate([H[n, 1:], H[1:, m]])
    k = int(np.argmax(ends))
    return int(np.concatenate([M[n, 1:], M[1:, m]])[k]), int(np.concatenate([D[n, 1:], D[1:, m]])[k])


def identity_coverage(a: str, b: str) -> tuple[float, float]:
    """(identity over the aligned columns, aligned columns over the shorter sequence)."""
    if a == b:
        return 1.0, 1.0
    identities, aligned = align(a, b)
    return (identities / aligned if aligned else 0.0), aligned / min(len(a), len(b))


def homology_edges(sequences: dict) -> dict:
    """Every pair of distinct chain sequences of at least `HOMOLOGY_MIN_CHAIN` residues, aligned; the pairs that
    meet the identity and coverage criterion are the edges."""
    distinct = sorted({s for s in sequences.values() if len(s) >= HOMOLOGY_MIN_CHAIN})
    hits, scored = {}, 0
    for x in range(len(distinct)):
        for y in range(x + 1, len(distinct)):
            identity, coverage = identity_coverage(distinct[x], distinct[y])
            scored += 1
            if identity >= HOMOLOGY_IDENTITY and coverage >= HOMOLOGY_COVERAGE:
                hits[f"{x}|{y}"] = {"identity": round(identity, 4), "coverage": round(coverage, 4)}
    return {"aligned_sequences": len(distinct), "pairs_aligned": scored, "edges": hits,
            "criterion": (f"identity >= {HOMOLOGY_IDENTITY} over >= {HOMOLOGY_COVERAGE} of the shorter chain, "
                          f"free-end-gap alignment, match {ALIGN_MATCH}, mismatch {ALIGN_MISMATCH}, "
                          f"gap {ALIGN_GAP}, chains of at least {HOMOLOGY_MIN_CHAIN} residues"),
            "sequence_index": distinct}


class _Union:
    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def components(complexes: list[str], provisional: dict[str, str], chains: dict[tuple[str, str], str],
               edges: dict) -> tuple[dict[str, str], dict]:
    """Complex -> homology component id ('cmp:<smallest complex id>'), from the provisional groups, chains shared
    between complexes and the sequence-homology edges."""
    union = _Union()
    for name in complexes:
        union.find(name)
    for name in complexes:
        union.union(name, "provisional:" + provisional[name])
    index = edges["sequence_index"]
    owners: dict[str, set] = {}
    for (name, chain), sequence in chains.items():
        owners.setdefault(sequence, set()).add(name)
    for sequence, names in owners.items():                      # the same chain in two complexes is one edge
        for name in sorted(names)[1:]:
            union.union(sorted(names)[0], name)
    for pair in edges["edges"]:
        x, y = (int(v) for v in pair.split("|"))
        for first in sorted(owners.get(index[x], ())):
            for second in sorted(owners.get(index[y], ())):
                union.union(first, second)
    members: dict[str, list[str]] = {}
    for name in complexes:
        members.setdefault(union.find(name), []).append(name)
    canonical = {root: "cmp:" + min(names) for root, names in members.items()}
    mapping = {name: canonical[union.find(name)] for name in complexes}
    census = {"complexes": len(complexes), "provisional_groups": len(set(provisional.values())),
              "components": len(set(mapping.values())),
              "members": {canonical[root]: sorted(names) for root, names in sorted(members.items())}}
    return mapping, census


# -------------------------------------------------------------------------------------- the reference structures
def parse_structure(text: str) -> dict:
    """Heavy atoms of the ATOM records (altloc blank or A) of a cleaned reference structure."""
    chain, resseq, icode, atom, element, resname, xyz = [], [], [], [], [], [], []
    for line in text.splitlines():
        if not line.startswith("ATOM  ") or line[16] not in " A":
            continue
        kind = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
        if kind in ("H", "D"):
            continue
        chain.append(line[21])
        resseq.append(int(line[22:26]))
        icode.append(line[26].strip())
        atom.append(line[12:16].strip())
        element.append(kind)
        resname.append(line[17:20].strip())
        xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return {"chain": np.array(chain), "resseq": np.array(resseq, dtype=np.int64), "icode": np.array(icode),
            "atom": np.array(atom), "element": np.array(element), "resname": np.array(resname),
            "xyz": np.array(xyz, dtype=np.float64)}


def sasa(xyz: np.ndarray, radii: np.ndarray, which) -> np.ndarray:
    """Shrake-Rupley solvent-accessible surface (square angstroms) of the atoms `which` inside the structure."""
    from scipy.spatial import cKDTree

    extended = np.asarray(radii, dtype=np.float64) + PROBE
    tree = cKDTree(xyz)
    out = np.zeros(len(which))
    for n, i in enumerate(which):
        neighbours = np.asarray(tree.query_ball_point(xyz[i], extended[i] + extended.max()), dtype=np.int64)
        neighbours = neighbours[neighbours != i]
        points = xyz[i] + extended[i] * UNIT_SPHERE
        if len(neighbours):
            d2 = ((points[:, None, :] - xyz[neighbours][None, :, :]) ** 2).sum(axis=2)
            free = (d2 >= (extended[neighbours] ** 2)[None, :]).all(axis=1)
        else:
            free = np.ones(len(points), dtype=bool)
        out[n] = 4.0 * np.pi * extended[i] ** 2 * float(free.mean())
    return out


def _structures(path: Path) -> dict[str, str]:
    """The cleaned reference structures of the archive by PDB id (AppleDouble `._NAME` files skipped)."""
    out = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if not member.isfile() or not name.lower().endswith(".pdb") or name.startswith("._"):
                continue
            out[Path(name).stem.upper()] = archive.extractfile(member).read().decode("latin-1")
    return out


def structure_features(items: list[dict], structures: dict[str, str]) -> np.ndarray:
    """The 12 structural and scale inputs of every item, from the wild-type structure of its complex (complex-wide
    quantities computed once per complex). The structure's residue must be the substitution's wild type."""
    radii_of = lambda st: np.array([VDW.get(e, VDW_DEFAULT) for e in st["element"]])  # noqa: E731
    per_complex: dict[str, dict] = {}
    rows, mismatches = np.zeros((len(items), 12)), []
    for position, item in enumerate(items):
        name = item["complex"]
        pdb, side_a, side_b = name.split("_")
        if name not in per_complex:
            structure = parse_structure(structures[pdb.upper()])
            keep = np.isin(structure["chain"], list(side_a + side_b))
            radii = radii_of(structure)
            total = {}
            for part, chains in (("complex", side_a + side_b), ("side_a", side_a), ("side_b", side_b)):
                sel = np.flatnonzero(keep & np.isin(structure["chain"], list(chains)))
                total[part] = float(sasa(structure["xyz"][sel], radii[sel], np.arange(len(sel))).sum())
            per_complex[name] = {"structure": structure, "keep": keep, "radii": radii,
                                 "interface_area": (total["side_a"] + total["side_b"] - total["complex"]) / 2.0}
        bundle = per_complex[name]
        structure, keep, radii = bundle["structure"], bundle["keep"], bundle["radii"]
        wild, chain, number, insertion, mutant = item["parsed_mutation"]
        residue = keep & (structure["chain"] == chain) & (structure["resseq"] == int(number)) \
            & (structure["icode"] == insertion)
        if not residue.any():
            raise ValueError(f"{name} {item['mutation_cleaned']}: the residue is not in the reference structure")
        found = {AA3.get(r, "X") for r in structure["resname"][residue]}
        if found != {wild}:
            mismatches.append(f"{name} {item['mutation_cleaned']}: {sorted(found)}")
        side = side_a if chain in side_a else side_b
        other = side_b if chain in side_a else side_a
        own = np.flatnonzero(keep & np.isin(structure["chain"], list(side)))
        partner = np.flatnonzero(keep & np.isin(structure["chain"], list(other)))
        whole = np.flatnonzero(keep)
        target = np.flatnonzero(residue)
        bound = sasa(structure["xyz"][whole], radii[whole],
                     [int(np.flatnonzero(whole == a)[0]) for a in target]).sum()
        unbound = sasa(structure["xyz"][own], radii[own],
                       [int(np.flatnonzero(own == a)[0]) for a in target]).sum()
        distance = np.linalg.norm(structure["xyz"][target][:, None, :] - structure["xyz"][partner][None, :, :],
                                  axis=2)
        near = [int((distance < r).any(axis=0).sum()) for r in CONTACT_RADII]
        own_without_residue = np.setdiff1d(own, target)
        own_distance = np.linalg.norm(structure["xyz"][target][:, None, :]
                                      - structure["xyz"][own_without_residue][None, :, :], axis=2)
        rows[position] = [HYDROPATHY[mutant] - HYDROPATHY[wild],
                          SIDE_CHAIN_HEAVY[mutant] - SIDE_CHAIN_HEAVY[wild],
                          FORMAL_CHARGE.get(mutant, 0.0) - FORMAL_CHARGE.get(wild, 0.0),
                          unbound, bound, unbound - bound, float(distance.min()), near[0], near[1],
                          int((own_distance < CONTACT_RADII[1]).any(axis=0).sum()), bundle["interface_area"],
                          item["temperature_K"]]
    if mismatches:
        raise ValueError(f"the reference residue differs from the substitution: {mismatches}")
    return rows


# ------------------------------------------------------------------------------------------------ the build
def _split_hash(component: str) -> str:
    return hashlib.sha256(f"{SPLIT_KEY}|{component}".encode()).hexdigest()


def assign_splits(components_in_use: list[str]) -> dict[str, str]:
    """Components sorted by the sha256 of their keyed id: the first 60% to train, the next 20% to dev, the rest to
    test."""
    order = sorted(set(components_in_use), key=lambda c: (_split_hash(c), c))
    n = len(order)
    cut_train = round(n * SPLIT_SHARES["train"])
    cut_dev = cut_train + round(n * SPLIT_SHARES["dev"])
    return {c: ("train" if i < cut_train else "dev" if i < cut_dev else "test") for i, c in enumerate(order)}


def build_items(paths: dict[str, Path]) -> tuple[list[dict], dict]:
    """Every item with its target, inputs, homology component and split.

    The homology components are computed over all eligible complexes (the excluded ones included), so that they do
    not depend on the scope; the excluded complexes contribute no item.
    """
    rows = _read_csv(paths["csv"])
    raw_rows = {n: row for n, row in enumerate(rows, 2)}
    metadata = chain_metadata(json.loads(paths["entities"].read_text()))
    audited, eligibility = eligible_rows(rows, metadata)
    eligible = [r for r in audited if r["complex"] not in EXCLUDED_COMPLEXES]
    items, census = aggregate(eligible, raw_rows)
    complexes = sorted({r["complex"] for r in audited})
    chains = {(name, chain): metadata[name.split("_")[0].upper()][chain]["sequence"]
              for name in complexes for chain in name.split("_")[1] + name.split("_")[2]}
    edges = homology_edges(chains)
    mapping, groups = components(complexes, {r["complex"]: r["provisional_group"] for r in audited}, chains, edges)
    for item in items:
        match = MUTATION.fullmatch(item["mutation_cleaned"])
        if match is None:
            raise ValueError(f"{item['complex']} {item['mutation_cleaned']}: not a single substitution")
        item["parsed_mutation"] = list(match.groups())
        item["component"] = mapping[item["complex"]]
    X = structure_features(items, _structures(paths["structures"]))
    split_of = assign_splits([i["component"] for i in items])
    for item, row in zip(items, X):
        item["split"] = split_of[item["component"]]
        item["features"] = {name: float(v) for name, v in zip(features()[2 * len(AA):], row)}
    record = {"eligibility": eligibility,
              "scope": {"excluded_complexes": EXCLUDED_COMPLEXES,
                        "rows_removed": len(audited) - len(eligible), "rows_in_scope": len(eligible),
                        "complexes_in_scope": len({r["complex"] for r in eligible})},
              "aggregation": census, "groups": groups,
              "homology": {k: (len(v) if k == "edges" else v) for k, v in edges.items() if k != "sequence_index"}}
    return items, record


def _matrix(items: list[dict], names: list[str]) -> np.ndarray:
    """The items' inputs in the canonical order: the two one-hot blocks and the structural quantities."""
    X = np.zeros((len(items), len(names)))
    column = {f: j for j, f in enumerate(names)}
    for n, item in enumerate(items):
        wild, mutant = item["parsed_mutation"][0], item["parsed_mutation"][4]
        X[n, column[f"wt_{wild}"]] = 1.0
        X[n, column[f"mut_{mutant}"]] = 1.0
        for name, value in item["features"].items():
            X[n, column[name]] = value
    return X


def prepare_ppi_mutation_ddg(out: Path) -> dict:
    paths = download()
    rcsb_sha256 = sha256_file(paths["entities"])
    items, record = build_items(paths)
    names = features()
    split_meta, components_by_split = {}, {}
    for split in SPLITS:
        rows = [i for i in items if i["split"] == split]
        X = _matrix(rows, names)
        y = np.array([i["ddg_kcal_mol"] for i in rows], dtype=np.float64)
        group = np.array([i["component"] for i in rows])
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError(f"{split}: a feature or a target is not finite")
        np.savez_compressed(out / f"{split}.npz", X=X.astype(np.float64), y=y, group=group,
                            complex=np.array([i["complex"] for i in rows]),
                            mutation=np.array([i["mutation_cleaned"] for i in rows]),
                            n_reports=np.array([i["n_reports"] for i in rows]))
        components_by_split[split] = sorted(set(group.tolist()))
        split_meta[split] = {"n": len(rows), "units": len(components_by_split[split]),
                             "complexes": len({i["complex"] for i in rows}),
                             "measurement_rows": sum(i["n_reports"] for i in rows),
                             "items_with_several_reports": sum(i["n_reports"] > 1 for i in rows),
                             "items_flagged_condition_series": sum(bool(i["condition_series"]) for i in rows)}
    shared = [(a, b) for n, a in enumerate(SPLITS) for b in SPLITS[n + 1:]
              if set(components_by_split[a]) & set(components_by_split[b])]
    if shared:
        raise ValueError(f"a homology component is in two splits: {shared}")
    (out / "features.txt").write_text("\n".join(names) + "\n")

    train = [i for i in items if i["split"] == "train"]
    target = np.array([i["ddg_kcal_mol"] for i in train])
    Xtr = _matrix(train, names)
    split_meta["train"].update(
        target_mean=float(target.mean()), target_sd=float(target.std(ddof=1)),
        target_median=float(np.median(target)), target_min=float(target.min()), target_max=float(target.max()),
        mae_of_the_median=float(np.abs(target - np.median(target)).mean()),
        mae_of_zero=float(np.abs(target).mean()), share_above_zero=float((target > 0).mean()))
    return {
        "task": "ppi_mutation_ddg", "pid": "PPI-02", "domain": "PPI",
        "what": ("the reference structure of a human protein complex and one amino-acid substitution -> the "
                 "measured change in binding free energy in kcal/mol (positive = weaker binding); one item is one "
                 "complex/substitution/temperature measurement key"),
        "label": {"rule": LABEL_RULE, "unit": "kcal/mol", "sign": "positive = weaker binding (larger Kd)",
                  "formula": "(8.31446261815324 / 4184) * T_kelvin * (ln Kd_mutant - ln Kd_reference)",
                  "source_of_the_formula": "https://life.bsc.es/pid/skempi2/info/faq_and_help",
                  "exactness": ("both affinities are exact positive molar numbers whose raw and parsed columns "
                                "agree; a censored or limit value (n.b, unf, <x, >x) is excluded"),
                  "temperature": ("explicitly recorded Kelvin only, within 250..400 K; a '298(assumed)' row is "
                                  "excluded"),
                  "aggregation": record["aggregation"]},
        "features": names, "n_features": len(names),
        "feature_table": [list(row) for row in FEATURE_TABLE],
        "feature_definition": ("physical quantities of the reference (wild-type) structure and of the substitution "
                               "itself, unscaled; nothing is fitted, imputed or selected"),
        "never_inputs": ["every affinity, kinetic and thermodynamic value and the target itself",
                         "any published or software prediction of this quantity",
                         "the assay method, the PubMed reference and the source's Notes text",
                         "SKEMPI's hold-out type and hold-out protein fields",
                         "the PDB identifier, the chain name, the residue number, the row order",
                         "the split and the homology component", "the mutant structure, where the source has one"],
        "eligibility": record["eligibility"],
        "scope": {**record["scope"], "reason": ("T-cell-receptor / peptide-MHC (immune recognition) complexes are "
                                                "outside the task's scope")},
        "split": split_meta, "split_rule": SPLIT_RULE,
        "unit": "homology component", "groups": record["groups"], "homology": record["homology"],
        "source": {"skempi_v2.csv": {"url": CSV_URL, "sha256": CSV_SHA256},
                   "SKEMPI2_PDBs.tgz": {"url": PDBS_URL, "sha256": PDBS_SHA256},
                   "skempi_rcsb_entities.json": {"url": RCSB_URL, "canonical_sha256": rcsb_sha256},
                   "licence": "SKEMPI 2.0: CC BY 4.0; RCSB metadata: CC0"},
        "feature_train_p01_p50_p99": {f: [float(np.percentile(Xtr[:, j], p)) for p in (1, 50, 99)]
                                      for j, f in enumerate(names)},
        "feature_train_mean": {f: float(Xtr[:, j].mean()) for j, f in enumerate(names)},
        "feature_is_integer": {f: f in INTEGER_FEATURES for f in names},
    }


PREPARE = {"PPI-02": prepare_ppi_mutation_ddg}
