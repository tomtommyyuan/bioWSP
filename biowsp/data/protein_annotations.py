"""Protein sequence annotations: PRO-01 (signal peptides), PRO-02 (residue disorder), PRO-05 (subcellular location).

The sources name a kingdom ("EUKARYA", "Metazoa") or nothing at all, so the organism, lineage and signal-peptide
feature of every accession are looked up in UniProt (REST `uniprotkb/accessions`) and cached in
$BIOWSP_RAW/pro/uniprot_taxonomy/. The splits behind the paper used UniProt release 2026_04; the release a later
lookup reports is recorded in meta.json.

PRO-01  SignalP 6.0 training set: the first 70 residues of mammalian proteins, labelled by whether they begin with
        a Sec/SPI signal peptide; an entry is kept only when its label agrees with UniProt's own evidence. The
        authors' homology partitions 0/1/2 are train/dev/test; identical windows are one item.
PRO-02  CAID2 disorder-PDB reference, mammalian proteins: per residue, 1 = experimentally disordered (DisProt),
        0 = resolved in a PDB structure, unknown residues masked. Homology clusters (shared 5-mers) go to
        train/dev/test by a hash (35/20/45).
PRO-05  DeepLoc 2.0, human proteins: six compartments (multilabel), from the SwissProt table (partitions 0-2 train,
        3 dev, 4 source_test) and the independent Human Protein Atlas set (test). The input is the first and the
        last 500 residues.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from ..families import PROTEIN, encode
from . import fetch, raw

SOURCES = {  # file under $BIOWSP_RAW: (url, sha256)
    "pro/signalp6/train_set.fasta": (
        "https://services.healthtech.dtu.dk/services/SignalP-6.0/public_data/train_set.fasta",
        "18ebf6dcc43ed4d9197155d9e9a405e3ac040ec3bcee05fc570d0e88f439642c"),
    "pro/caid2/disorder_pdb.fasta": (
        "https://caid.idpcentral.org/assets/sections/challenge/static/references/2/disorder_pdb.fasta",
        "559a70179aecaee5a7178acd2e16de4e5adbcca951d41ec5543a4270452d896f"),
    "pro/disprot/disprot_2025_06_regions.tsv": (
        "https://disprot.org/api/search?release=2025_06&show_ambiguous=false&show_obsolete=false&format=tsv"
        "&namespace=all&get_consensus=false",
        "d5572576d35dc32aaa59ab048e737205ed90391ce33cf4cae77fc55e4c639496"),
    "pro/deeploc2/Swissprot_Train_Validation_dataset.csv": (
        "https://services.healthtech.dtu.dk/services/DeepLoc-2.0/data/Swissprot_Train_Validation_dataset.csv",
        "29a07b293fed2994a966b70bdcd6bacc59915b8b01fa200cb2b07d8db18384a2"),
    "pro/deeploc2/hpa_testset.csv": (
        "https://services.healthtech.dtu.dk/services/DeepLoc-2.0/data/hpa_testset.csv",
        "557553bcd35e3dcb59bbfe90e1fd63341549f0a693c0e725d6c2c8387a463b37"),
}
UNIPROT = "https://rest.uniprot.org/uniprotkb/accessions"
FIELDS = "accession,organism_id,organism_name,lineage_ids,reviewed,ft_signal"
BATCH = 400
MAMMALIA, HUMAN, SEED = "40674", "9606", 0


def _source(name: str) -> Path:
    url, sha = SOURCES[name]
    return fetch(url, raw(name), sha)


def _hash01(key: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:16], 16) / 2 ** 64


# ------------------------------------------------------------------------------------------------ UniProt lookup
def _lookup(batch: list[str]) -> tuple[list[list[str]], str]:
    q = urllib.parse.urlencode({"accessions": ",".join(batch), "fields": FIELDS, "format": "tsv", "size": 500})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{UNIPROT}?{q}", headers={"User-Agent": "biowsp"}),
                                        timeout=120) as r:
                rows = [ln.split("\t") for ln in r.read().decode().splitlines()[1:] if ln]
                return rows, r.headers.get("X-UniProt-Release", "")
        except Exception:  # noqa: BLE001
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError


def taxonomy(accessions) -> tuple[dict, dict]:
    """(accession -> its UniProt row with `lineage` as a set of taxon ids, the releases the lookups reported).

    Rows are cached in $BIOWSP_RAW/pro/uniprot_taxonomy/taxonomy.tsv; only accessions not looked up before are
    requested. An accession the release no longer serves (merged or deleted) has no row.
    """
    d = raw("pro", "uniprot_taxonomy")
    d.mkdir(parents=True, exist_ok=True)
    table, rel = d / "taxonomy.tsv", d / "release.json"
    have = {}
    if table.exists():
        with open(table, encoding="utf-8") as f:
            for r in csv.reader(f, delimiter="\t"):
                if r and r[0] != "accession":
                    have[r[0]] = r
    record = json.loads(rel.read_text()) if rel.exists() else {}
    record.setdefault("uniprot_release_reported", {})
    record.setdefault("not_served", [])
    want, not_served = sorted(set(accessions)), set(record["not_served"])
    missing = [a for a in want if a not in have and a not in not_served]
    releases = {}
    for i in range(0, len(missing), BATCH):
        got, r = _lookup(missing[i: i + BATCH])
        have.update({g[0]: (g + [""] * 6)[:6] for g in got})
        releases[r] = releases.get(r, 0) + 1
        time.sleep(0.3)
    if missing:
        tmp = d / "taxonomy.tsv.part"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("accession\torganism_id\torganism_name\tlineage_ids\treviewed\tft_signal\n")
            for a in sorted(have):
                f.write("\t".join((list(have[a]) + [""] * 6)[:6]) + "\n")
        tmp.rename(table)
        for k, v in releases.items():
            record["uniprot_release_reported"][k] = record["uniprot_release_reported"].get(k, 0) + v
        record["not_served"] = sorted(set(record["not_served"]) | (set(missing) - set(have)))
        rel.write_text(json.dumps(record, indent=1))
    out = {}
    if not table.exists():
        return out, record["uniprot_release_reported"]
    with open(table, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            r["lineage"] = {x.split(" ")[0] for x in r["lineage_ids"].split(", ")}
            out[r["accession"]] = r
    return out, record["uniprot_release_reported"]


# ------------------------------------------------------------------------------------------------ PRO-01
LENGTH, IDENTITY = 70, 0.5
PARTITION = {0: "train", 1: "dev", 2: "test"}


def signal_evidence(ft_signal: str) -> str:
    """What UniProt's own signal-peptide feature rests on: experimental, other, predicted, or no feature."""
    if not ft_signal:
        return "none"
    if "ECO:0000269" in ft_signal:
        return "experimental"
    return "predicted" if "ECO:0000255" in ft_signal else "other"


def clusters(seqs: list[str], threshold: float = IDENTITY) -> np.ndarray:
    """A cluster id per window: single linkage on position-by-position identity over the window's length."""
    n = len(seqs)
    A = encode(seqs, PROTEIN, LENGTH)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(0, n, 256):
        same = (A[i:i + 256, None, :] == A[None, :, :]) & (A[i:i + 256, None, :] >= 0)
        ident = same.sum(axis=2) / LENGTH
        for r, c in zip(*np.nonzero(ident >= threshold)):
            a, b = find(i + int(r)), find(int(c))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)])


def prepare_signalp_sp1(out: Path) -> dict:
    path = _source("pro/signalp6/train_set.fasta")
    lines = [ln.rstrip("\n") for ln in open(path, encoding="utf-8")]
    assert len(lines) % 3 == 0
    tax, releases = taxonomy(lines[i][1:].split("|")[0] for i in range(0, len(lines), 3)
                             if lines[i][1:].split("|")[1] == "EUKARYA")
    census = {"entries": len(lines) // 3, "eukaryotic": 0, "without_a_uniprot_row": 0, "not_mammalian": 0,
              "mammalian": 0, "human": 0, "label_and_uniprot_evidence": {}}
    rows = []
    for i in range(0, len(lines), 3):
        acc, kingdom, typ, part = lines[i][1:].split("|")
        if kingdom != "EUKARYA":
            continue
        census["eukaryotic"] += 1
        assert typ in ("SP", "NO_SP"), f"{acc}: a eukaryotic entry of type {typ}"
        r = tax.get(acc)
        if r is None:
            census["without_a_uniprot_row"] += 1
            continue
        if MAMMALIA not in r["lineage"]:
            census["not_mammalian"] += 1
            continue
        census["mammalian"] += 1
        census["human"] += r["organism_id"] == HUMAN
        ev = signal_evidence(r["ft_signal"])
        key = f"{typ} / {ev}"
        census["label_and_uniprot_evidence"][key] = census["label_and_uniprot_evidence"].get(key, 0) + 1
        if not ((typ == "SP" and ev == "experimental") or (typ == "NO_SP" and ev == "none")):
            continue                                   # the label and UniProt's evidence disagree: left out
        seq, lab = lines[i + 1], lines[i + 2]
        rows.append({"acc": acc, "y": int(typ == "SP"), "part": PARTITION[int(part)], "seq": seq,
                     "sp_length": lab.count("S"), "organism": r["organism_name"].split(" (")[0],
                     "human": r["organism_id"] == HUMAN})
    census["kept_after_the_evidence_rule"] = len(rows)

    per, seen = {}, {}
    for split in ("train", "dev", "test"):
        sub = sorted((r for r in rows if r["part"] == split), key=lambda r: r["acc"])
        first, copies = {}, {}
        for r in sub:                                   # entries with the same 70 residues are one item
            if r["seq"] in first:
                assert first[r["seq"]]["y"] == r["y"], f"{r['acc']}: one window, two labels"
                copies[r["seq"]] += 1
            else:
                first[r["seq"]], copies[r["seq"]] = r, 1
        items = list(first.values())
        for r in items:
            assert r["seq"] not in seen, f"{r['acc']}: the same window is in {seen[r['seq']]} and {split}"
            seen[r["seq"]] = split
        seqs = [r["seq"] for r in items]
        cl = clusters(seqs)
        y = np.array([r["y"] for r in items])
        np.savez_compressed(out / f"{split}.npz", X=encode(seqs, PROTEIN, LENGTH), y=y.astype(np.int64),
                            group=np.array([f"{split}:{c}" for c in cl]), acc=np.array([r["acc"] for r in items]),
                            seq=np.array(seqs), sp_length=np.array([r["sp_length"] for r in items]),
                            organism=np.array([r["organism"] for r in items]),
                            human=np.array([r["human"] for r in items]),
                            entries=np.array([copies[s] for s in seqs]))
        sp = np.array([r["sp_length"] for r in items])[y == 1]
        per[split] = {"n": len(items), "entries": len(sub), "positive": int(y.sum()),
                      "prevalence": round(float(y.mean()), 4), "units": int(len(set(cl))),
                      "units_with_a_positive": int(len(set(cl[y == 1]))), "human": int(sum(r["human"] for r in items)),
                      "organisms": int(len({r["organism"] for r in items})),
                      "shorter_than_the_window": int(sum(len(s) < LENGTH for s in seqs)),
                      "signal_peptide_length": {"min": int(sp.min()), "median": float(np.median(sp)),
                                                "max": int(sp.max())}}
    return {"task": "signalp_sp1",
            "source": {"name": "Teufel et al. 2022 (Nat Biotechnol 40:1023), SignalP 6.0: the training set published "
                               "with the method (`train_set.fasta`), N-terminal 70 residues with the authors' "
                               "homology partitions; organism, lineage and the signal-peptide feature of each "
                               "accession from UniProt",
                       "files": {"pro/signalp6/train_set.fasta": SOURCES["pro/signalp6/train_set.fasta"][1]},
                       "uniprot_release": releases},
            "target": "1 if the protein has a classical secretory signal peptide (Sec translocon, signal peptidase "
                      "I) with experimental support, 0 if it is experimentally localised and has none",
            "kind_of_signal_peptide": "Sec/SPI only: it is the only type the source records for eukaryotes",
            "evidence_rule": "an entry is kept when its label and UniProt's own feature agree: a positive has a "
                             "signal peptide with experimental evidence, a negative has no signal-peptide feature. "
                             "No predicted annotation is a label",
            "census": census,
            "secondary": "the signal peptide's length (the cleavage position) is stored per item and is not a task",
            "n": int(sum(v["n"] for v in per.values())), "split": per,
            "split_rule": "the source's own homology partitions: 0 is train, 1 is dev, 2 is test; entries with "
                          "identical windows are one item",
            "unit": f"homology cluster: windows of a split at least {int(IDENTITY * 100)}% identical position by "
                    f"position, single linkage",
            "alphabet": PROTEIN, "length": LENGTH,
            "encoding": f"the first {LENGTH} residues, one of 20 amino acids per position starting at the "
                        f"initiator methionine; a protein shorter than {LENGTH} is padded on the right, and a padded "
                        f"position contributes nothing to any filter",
            "versions": {"numpy": np.__version__}, "seed": SEED}


# ------------------------------------------------------------------------------------------------ PRO-02
# CAID2's "disorder-PDB" reference: a residue is disordered where DisProt holds experimental evidence of disorder,
# ordered where it is resolved in a PDB structure, and unknown (never scored) everywhere else. Only mammalian
# proteins are kept (162), so the splits are by homology cluster: proteins sharing at least a fifth of the shorter
# one's 5-mers are joined (single linkage).
MAX_LENGTH, KMER, SHARED = 4096, 5, 0.2


def kmer_clusters(seqs: list[str], k: int = KMER, shared: float = SHARED) -> np.ndarray:
    """A cluster id per protein: single linkage where two proteins share >= `shared` of the shorter one's k-mers."""
    sets = [{s[i:i + k] for i in range(len(s) - k + 1)} for s in seqs]
    parent = list(range(len(seqs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            if len(sets[i] & sets[j]) >= shared * max(1, min(len(sets[i]), len(sets[j]))):
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(seqs))])


def prepare_disorder_experimental(out: Path) -> dict:
    caid, disprot = _source("pro/caid2/disorder_pdb.fasta"), _source("pro/disprot/disprot_2025_06_regions.tsv")
    lines = [ln.rstrip("\n") for ln in open(caid, encoding="utf-8")]
    assert len(lines) % 3 == 0
    targets = {lines[i][1:].strip() for i in range(0, len(lines), 3)}
    acc_of, wanted = {}, set()
    with open(disprot, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            acc_of.setdefault(r["disprot_id"], r["acc"])
            if r["disprot_id"] in targets:
                wanted.add(r["acc"])
    tax, releases = taxonomy(wanted)
    census = {"targets": len(lines) // 3, "not_in_disprot_2025_06": 0, "without_a_uniprot_row": 0,
              "not_mammalian": 0, "mammalian": 0}
    rows = []
    for i in range(0, len(lines), 3):
        dp, seq, lab = lines[i][1:].strip(), lines[i + 1], lines[i + 2]
        assert len(seq) == len(lab) and set(lab) <= set("01-")
        if dp not in acc_of:
            census["not_in_disprot_2025_06"] += 1
            continue
        t = tax.get(acc_of[dp])
        if t is None:
            census["without_a_uniprot_row"] += 1
            continue
        if MAMMALIA not in t["lineage"]:
            census["not_mammalian"] += 1
            continue
        census["mammalian"] += 1
        rows.append({"id": dp, "acc": acc_of[dp], "seq": seq, "lab": lab,
                     "organism": t["organism_name"].split(" (")[0]})
    rows.sort(key=lambda r: r["id"])
    assert max(len(r["seq"]) for r in rows) <= MAX_LENGTH
    cl = kmer_clusters([r["seq"] for r in rows])
    for r, c in zip(rows, cl):
        r["cluster"] = rows[int(c)]["id"]                       # a cluster is named by its first protein
        u = _hash01(r["cluster"])
        r["part"] = "train" if u < 0.35 else ("dev" if u < 0.55 else "test")

    per = {}
    for split in ("train", "dev", "test"):
        sub = [r for r in rows if r["part"] == split]
        L = max(len(r["seq"]) for r in sub)
        codes = encode([r["seq"] for r in sub], PROTEIN, L)
        label = np.full((len(sub), L), -1, dtype=np.int8)
        for i, r in enumerate(sub):
            label[i, :len(r["lab"])] = [{"0": 0, "1": 1, "-": -1}[ch] for ch in r["lab"]]
        known = label >= 0
        assert (codes[known] >= 0).all()
        np.savez_compressed(out / f"{split}.npz", codes=codes, known=known, label=label,
                            protein=np.array([r["id"] for r in sub]), acc=np.array([r["acc"] for r in sub]),
                            cluster=np.array([r["cluster"] for r in sub]),
                            organism=np.array([r["organism"] for r in sub]),
                            length=np.array([len(r["seq"]) for r in sub]))
        y = label[known]
        per[split] = {"proteins": len(sub), "units": len({r["cluster"] for r in sub}),
                      "n": int(known.sum()), "disordered": int((y == 1).sum()), "ordered": int((y == 0).sum()),
                      "prevalence": round(float((y == 1).mean()), 4),
                      "residues_not_scored": int((codes >= 0).sum() - known.sum()),
                      "proteins_with_both_classes": int(sum(("1" in r["lab"]) and ("0" in r["lab"]) for r in sub)),
                      "proteins_with_no_ordered_residue": int(sum("0" not in r["lab"] for r in sub)),
                      "human": int(sum(r["organism"] == "Homo sapiens" for r in sub)),
                      "length": {"min": int(min(len(r["seq"]) for r in sub)),
                                 "median": float(np.median([len(r["seq"]) for r in sub])), "max": int(L)}}
    return {"task": "disorder_experimental",
            "source": {"name": "CAID2, the second Critical Assessment of protein Intrinsic Disorder (Conte et al. "
                               "2023, Proteins 91:1925): the disorder-PDB reference; DisProt 2025_06 for each "
                               "target's UniProt accession; UniProt for the organism",
                       "files": {k: SOURCES[k][1] for k in ("pro/caid2/disorder_pdb.fasta",
                                                            "pro/disprot/disprot_2025_06_regions.tsv")},
                       "uniprot_release": releases},
            "target": "per residue: 1 where DisProt holds experimental evidence of intrinsic disorder, 0 where the "
                      "residue is resolved in a PDB structure; a residue with neither is unknown and is not scored",
            "unknown_is_not_ordered": "the reference's `-` residues are masked in every split; they are neither a "
                                      "negative nor an input label",
            "census": census,
            "n": int(sum(v["n"] for v in per.values())), "proteins": len(rows), "split": per,
            "split_rule": "homology clusters are divided 35/20/45 into train, dev and test by a hash of the "
                          "cluster's first protein; a protein and its homologues are in one split",
            "unit": f"homology cluster: proteins sharing at least {int(SHARED * 100)}% of the shorter one's "
                    f"{KMER}-mers, single linkage",
            "units": int(len({r["cluster"] for r in rows})),
            "alphabet": PROTEIN, "length": MAX_LENGTH,
            "encoding": "the whole sequence, one of 20 amino acids per residue; the model gives one score per "
                        "residue and only residues with a known label are scored",
            "versions": {"numpy": np.__version__}, "seed": SEED}


# ------------------------------------------------------------------------------------------------ PRO-05
# The development set is DeepLoc 2.0's SwissProt table (locations with experimental support in UniProt); the test
# set is the same authors' Human Protein Atlas set (immunofluorescence), chosen to share at most 30% identity with
# the development proteins. Six compartments: those both sources annotate with at least 50 positives each.
HALF, WINDOWS, MIN_POSITIVE = 500, 1000, 50
PART = {"0": "train", "1": "train", "2": "train", "3": "dev", "4": "source_test"}
NOT_A_LOCATION = ("Membrane",)                  # the table's membrane-association flag: topology, not a compartment
CLASSES = ["Cytoplasm", "Nucleus", "Cell membrane", "Endoplasmic reticulum", "Mitochondrion", "Golgi apparatus"]


def two_ends(seq: str) -> str:
    """The first HALF residues from position 0 and the last HALF residues ending at position WINDOWS - 1."""
    head, tail = seq[:HALF], seq[-HALF:]
    return head + "-" * (HALF - len(head)) + "-" * (HALF - len(tail)) + tail


def kmer_units(seqs: list[str], k: int = KMER, shared: float = SHARED) -> np.ndarray:
    """A cluster id per protein: single linkage where two share >= `shared` of the shorter one's distinct k-mers."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    index, rows, cols = {}, [], []
    for i, s in enumerate(seqs):
        for km in {s[j:j + k] for j in range(len(s) - k + 1)}:
            rows.append(i)
            cols.append(index.setdefault(km, len(index)))
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(seqs), max(1, len(index))))
    n = np.asarray(M.sum(axis=1)).ravel()
    S = (M @ M.T).tocoo()
    keep = (S.row < S.col) & (S.data >= shared * np.maximum(1, np.minimum(n[S.row], n[S.col])))
    graph = sp.csr_matrix((np.ones(int(keep.sum())), (S.row[keep], S.col[keep])), shape=(len(seqs), len(seqs)))
    return connected_components(graph, directed=False)[1]


def prepare_human_compartment(out: Path) -> dict:
    dev_table = _source("pro/deeploc2/Swissprot_Train_Validation_dataset.csv")
    hpa_table = _source("pro/deeploc2/hpa_testset.csv")
    csv.field_size_limit(10 ** 9)
    dev_rows = list(csv.DictReader(open(dev_table, newline="", encoding="utf-8")))
    hpa_rows = list(csv.DictReader(open(hpa_table, newline="", encoding="utf-8")))
    tax, releases = taxonomy(r["ACC"] for r in dev_rows)
    dev_comp = [c for c in dev_rows[0] if c not in ("", "ACC", "Kingdom", "Partition", "Sequence") + NOT_A_LOCATION]
    hpa_comp = [c for c in hpa_rows[0] if c not in ("sid", "Lengths", "fasta")]
    human = [r for r in dev_rows if r["ACC"] in tax and tax[r["ACC"]]["organism_id"] == HUMAN]
    census = {"development_proteins": len(dev_rows), "kingdom_metazoa": sum(r["Kingdom"] == "Metazoa" for r in dev_rows),
              "without_a_uniprot_row": sum(r["ACC"] not in tax for r in dev_rows), "human": len(human),
              "human_by_partition": {p: sum(r["Partition"] == p for r in human) for p in sorted(PART)},
              "hpa_test_proteins": len(hpa_rows)}
    count = lambda rows, c: int(sum(float(r[c]) > 0 for r in rows))  # noqa: E731
    support = {c: {"human_development": count(human, c), "hpa_test": count(hpa_rows, c) if c in hpa_comp else None}
               for c in dev_comp}
    classes = sorted((c for c in dev_comp if c in hpa_comp and support[c]["human_development"] >= MIN_POSITIVE
                      and support[c]["hpa_test"] >= MIN_POSITIVE), key=lambda c: -support[c]["human_development"])
    assert classes == CLASSES, classes

    items = {"train": [], "dev": [], "source_test": [], "test": []}
    for r in human:
        items[PART[r["Partition"]]].append({"id": r["ACC"], "seq": r["Sequence"],
                                            "y": [int(float(r[c]) > 0) for c in classes],
                                            "elsewhere": [c for c in dev_comp if c not in classes and float(r[c]) > 0]})
    for r in hpa_rows:
        items["test"].append({"id": r["sid"], "seq": r["fasta"], "y": [int(float(r[c]) > 0) for c in classes],
                              "elsewhere": [c for c in hpa_comp if c not in classes and float(r[c]) > 0]})
    seen = {}
    for split, rows in items.items():
        for r in rows:
            assert r["seq"] not in seen or seen[r["seq"]] == split, f"{r['id']}: in {seen[r['seq']]} and {split}"
            seen[r["seq"]] = split

    per = {}
    for split, rows in items.items():
        rows.sort(key=lambda r: r["id"])
        seqs = [r["seq"] for r in rows]
        y = np.array([r["y"] for r in rows], dtype=np.int64)
        units = kmer_units(seqs)
        names = np.array([f"{split}:{u}" for u in units])
        codes = encode([two_ends(s) for s in seqs], PROTEIN, WINDOWS)
        n = np.array([len(s) for s in seqs])
        np.savez_compressed(out / f"{split}.npz", X=codes, y=y, group=names,
                            id=np.array([r["id"] for r in rows]), length=n,
                            other_locations=np.array([";".join(r["elsewhere"]) for r in rows]))
        per[split] = {"n": len(rows), "units": int(len(set(units))),
                      "positive": {c: int(v) for c, v in zip(classes, y.sum(axis=0))},
                      "prevalence": {c: round(float(v), 4) for c, v in zip(classes, y.mean(axis=0))},
                      "labels_per_protein": {str(k): int(v) for k, v in zip(*np.unique(y.sum(axis=1), return_counts=True))},
                      "in_none_of_the_six": int((y.sum(axis=1) == 0).sum()),
                      "longer_than_the_two_windows": int((n > WINDOWS).sum()),
                      "shorter_than_one_window": int((n < HALF).sum()),
                      "length_median": float(np.median(n)),
                      "residues_outside_the_alphabet": int(sum(sum(ch not in PROTEIN for ch in s) for s in seqs))}
    return {"task": "human_compartment",
            "source": {"name": "Thumuluri et al. 2022 (Nucleic Acids Res 50:W228), DeepLoc 2.0: the SwissProt "
                               "training and validation table with the authors' five homology partitions, and "
                               "their independent Human Protein Atlas test set; UniProt for the organism",
                       "files": {k: SOURCES[k][1] for k in ("pro/deeploc2/Swissprot_Train_Validation_dataset.csv",
                                                            "pro/deeploc2/hpa_testset.csv")},
                       "uniprot_release": releases},
            "target": "for each of six compartments, whether the source records the protein there; a protein can "
                      "be in several, or in none of the six",
            "classes": classes,
            "class_rule": f"the compartments both sources annotate with at least {MIN_POSITIVE} positives each "
                          f"(human development set and HPA test set), in the order of their development support",
            "support_of_every_compartment": support,
            "not_a_location": list(NOT_A_LOCATION),
            "absence": "a zero is the absence of an annotation in that source, scored as a negative; it is not a "
                       "demonstration that the protein is never in that compartment",
            "label_provenance": {"train, dev, source_test": "locations with experimental support in UniProt",
                                 "test": "locations seen by immunofluorescence in the Human Protein Atlas"},
            "homology_control": "the HPA set was chosen by its authors to share at most 30% identity with the "
                                "development proteins; here no test sequence equals a development one",
            "census": census, "n": int(sum(v["n"] for v in per.values())), "split": per,
            "split_rule": "human proteins of the source's partitions 0-2 are train, partition 3 dev, partition 4 "
                          "source_test (the same kind of label as training); the HPA set is test",
            "unit": f"homology cluster: proteins of a split sharing at least {int(SHARED * 100)}% of the shorter "
                    f"one's distinct {KMER}-mers, single linkage",
            "alphabet": PROTEIN, "length": WINDOWS,
            "encoding": f"two windows of {HALF}: the first {HALF} residues from position 0, and the last {HALF} "
                        f"ending at position {WINDOWS - 1}. A protein longer than {WINDOWS} loses its middle; a "
                        f"shorter one appears in both windows. A position with no residue, or with one outside the "
                        f"20 amino acids, contributes nothing to any filter",
            "versions": {"numpy": np.__version__}, "seed": SEED}


PREPARE = {"PRO-01": prepare_signalp_sp1, "PRO-02": prepare_disorder_experimental,
           "PRO-05": prepare_human_compartment}
