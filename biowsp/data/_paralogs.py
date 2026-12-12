"""Paralog families shared by DEV-01 and GEN-01, the HGNC gene map, and the training-only scaling of both tasks.

An item of either task is one human gene; its independent unit is its paralog family: the connected component of
the Ensembl Compara release-116 human paralogue graph (relations `within_species_paralog`, `other_paralog`,
`gene_split`) that holds it. The graph is closed recursively from the genes of both tasks, so unlabelled genes that
bridge two task genes join their families too. A family is named by its smallest Ensembl gene id and goes whole to
train (60%), dev (20%) or test (20%) by a fixed hash of that name, so a gene that both tasks hold has one family and
one split in both.

The graph is read from the Ensembl REST service, one condensed paralogue query per gene (about 4,700 queries,
cached under $BIOWSP_RAW/gene_units/ensembl_116/ and resumed from there). The service answers only for its current
release, so new queries are refused unless it still serves release 116. A gene the service has no record for is
left out only when its own `/lookup/id` shows it is not a protein-coding gene of that release (Compara builds gene
trees from protein-coding genes); any other empty answer is an error.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file

SOURCE = "gene_units"
SPLITS = ("train", "dev", "test")
# The fixed hash key of the published splits: its exact bytes decide every split.
SPLIT_KEY = bytes.fromhex("7031302d67656e2d6465762d7631").decode()

RELEASE = 116
REST = "https://rest.ensembl.org"
RELATIONS = {"within_species_paralog", "other_paralog", "gene_split"}
TREE_ELIGIBLE_BIOTYPES = {"protein_coding"}
RATE = 6                       # at most this many new queries per second
IN_FLIGHT = 12                 # queries open at once
GENE_ID = re.compile(r"ENSG[0-9]+")

# HGNC complete set: HGNC id -> Ensembl gene id. The splits were built from the set HGNC served in November 2026
# (sha256 6df77ac3cbaeb86a6dce5e17d851ebb27b6b3cdcd2471a211a3d8464f00c54c4), which HGNC does not archive; its
# monthly archive of 2026-12-01 maps every gene of both tasks to the same Ensembl gene.
HGNC_URL = ("https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/"
            "hgnc_complete_set_2026-12-01.txt")
HGNC_SHA256 = {"93072525b78fe9af096a1ce20faf94aaa2f82344ee45bf690bd7111cf8937d6f",   # 2026-12-01 archive
               "6df77ac3cbaeb86a6dce5e17d851ebb27b6b3cdcd2471a211a3d8464f00c54c4"}   # the November 2026 set


def _raw(*parts: str) -> Path:
    return raw(SOURCE, *parts)


def tsv(path: Path) -> list[dict]:
    """A tab-separated table (gzipped or not) as a list of row dicts."""
    opener = gzip.open if Path(path).suffix in (".gz", ".bgz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def hgnc_file() -> Path:
    path = fetch(HGNC_URL, _raw("hgnc_complete_set.txt"))
    if sha256_file(path) not in HGNC_SHA256:
        raise ValueError(f"{path}: not the pinned HGNC complete set ({HGNC_URL}); delete it and download again")
    return path


def hgnc_table() -> list[dict]:
    return tsv(hgnc_file())


def hgnc_to_ensembl() -> dict[str, str]:
    """HGNC id -> Ensembl gene id, for every HGNC gene that has one."""
    return {r["hgnc_id"]: r["ensembl_gene_id"] for r in hgnc_table() if r.get("ensembl_gene_id")}


def split_of(family: str) -> str:
    """train / dev / test of a paralog family: the first 8 bytes of sha256(key + '|' + family id), 60/20/20."""
    u = int.from_bytes(hashlib.sha256((SPLIT_KEY + "|" + family).encode()).digest()[:8], "big") / 2**64
    return "train" if u < .6 else "dev" if u < .8 else "test"


# ------------------------------------------------------------------------------ the Ensembl Compara closure
def _request(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "biowsp", "Accept": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            time.sleep(float(error.headers.get("Retry-After") or 2 ** attempt))
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def homology_url(gene: str) -> str:
    if not GENE_ID.fullmatch(gene):
        raise ValueError(f"invalid Ensembl gene identifier {gene!r}")
    return (f"{REST}/homology/id/human/{gene}?type=paralogues;target_species=human;format=condensed;"
            "content-type=application/json")


def lookup_url(gene: str) -> str:
    if not GENE_ID.fullmatch(gene):
        raise ValueError(f"invalid Ensembl gene identifier {gene!r}")
    return f"{REST}/lookup/id/{gene}?content-type=application/json"


def no_record(payload: bytes) -> bool:
    """Whether the homology service answered with no record at all (`{"data":[]}`)."""
    try:
        return json.loads(payload).get("data") == []
    except (ValueError, AttributeError):
        return False


def tree_member(payload: bytes, gene: str) -> tuple[bool, dict]:
    """(whether the release has this id as a protein-coding gene, the facts of its `/lookup/id` answer).

    Only False may leave a gene out; an unreadable answer counts as True, so that no exclusion follows from a
    response nobody parsed.
    """
    try:
        found = json.loads(payload)
    except ValueError:
        return True, {"resolved": False}
    if not isinstance(found, dict) or found.get("id") != gene:
        return False, {"resolved": False}
    return found.get("biotype") in TREE_ELIGIBLE_BIOTYPES, {
        "resolved": True, **{k: found.get(k) for k in ("display_name", "biotype", "description")}}


def neighbors(payload: bytes, gene: str) -> set[str]:
    """The paralogues of `gene` in its one homology record."""
    records = json.loads(payload).get("data")
    if not isinstance(records, list) or len(records) != 1 or records[0].get("id") != gene:
        raise ValueError("unknown/unresolved query is not a proven singleton")
    out = set()
    for row in records[0]["homologies"]:
        if row.get("species") != "homo_sapiens" or row.get("type") not in RELATIONS:
            raise ValueError("unexpected species/relation in paralog-only response")
        other = row["id"]
        homology_url(other)
        if other != gene:
            out.add(other)
    return out


def components(nodes: set[str], edges: set[tuple[str, str]]) -> dict[str, str]:
    """{gene: its component's smallest gene id} (union-find)."""
    parent = {g: g for g in nodes}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for a, b in sorted(edges):
        a, b = sorted((find(a), find(b)))
        parent[b] = a
    return {g: find(g) for g in nodes}


class _Excluded(Exception):
    def __init__(self, gene: str, facts: dict):
        super().__init__(gene)
        self.gene, self.facts = gene, facts


def _save(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def closure(seeds: set[str]) -> tuple[dict[str, str], dict]:
    """({gene: family id} over every gene reachable from `seeds`, a summary), from cached or fresh queries."""
    cache = _raw(f"ensembl_{RELEASE}")
    cache.mkdir(parents=True, exist_ok=True)
    checked = [False]

    def release_checked() -> None:
        if not checked[0]:
            served = json.loads(_request(f"{REST}/info/data?content-type=application/json")).get("releases")
            if served != [RELEASE]:
                raise RuntimeError(f"the Ensembl REST service now serves release {served}, not {RELEASE}: the "
                                   f"paralog families cannot be completed from it. Put the cached release-{RELEASE} "
                                   f"responses (<gene>.json) in {cache}")
            checked[0] = True

    def query(gene: str) -> tuple[str, set[str]]:
        path = cache / f"{gene}.json"
        if path.exists():
            data = path.read_bytes()
        else:
            release_checked()
            data = _request(homology_url(gene))
        try:
            hits = neighbors(data, gene)
        except ValueError:
            if not no_record(data):
                raise
            lookup = cache / f"{gene}.lookup.json"
            if lookup.exists():
                found = lookup.read_bytes()
            else:
                release_checked()
                found = _request(lookup_url(gene))
            eligible, facts = tree_member(found, gene)
            if eligible:
                raise
            for where, blob in ((path, data), (lookup, found)):
                if not where.exists():
                    _save(where, blob)
            raise _Excluded(gene, facts) from None
        if not path.exists():
            _save(path, data)
        return gene, hits

    discovered, done, edges, errors, excluded = set(seeds), set(), set(), {}, {}
    starts: list[float] = []                   # times of the last network queries, for the rate limit

    def pace() -> None:
        while len(starts) >= RATE and time.monotonic() - starts[-RATE] < 1.0:
            time.sleep(max(0.0, 1.0 - (time.monotonic() - starts[-RATE])))
        starts.append(time.monotonic())

    running: dict = {}
    with ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:
        while True:
            busy = set(running.values())
            for gene in sorted(discovered - done - errors.keys() - excluded.keys() - busy,
                               key=lambda g: (g not in seeds, g)):
                if len(running) >= IN_FLIGHT:
                    break
                if not (cache / f"{gene}.json").exists():
                    pace()
                running[pool.submit(query, gene)] = gene
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                gene = running.pop(future)
                try:
                    gene, hits = future.result()
                    done.add(gene)
                    discovered.update(hits)
                    edges.update(tuple(sorted((gene, h))) for h in hits)
                except _Excluded as gone:
                    excluded[gone.gene] = gone.facts
                    print(f"  {gone.gene}: not a protein-coding gene of release {RELEASE}; no family", file=sys.stderr)
                except Exception as error:  # noqa: BLE001  (recorded; the closure is then incomplete)
                    errors[gene] = f"{type(error).__name__}: {error}"
                if len(done) % 500 == 0:
                    print(f"  paralog closure: {len(done)} of {len(discovered)} genes queried", file=sys.stderr)
    if errors:
        raise RuntimeError(f"{len(errors)} paralogue queries failed (e.g. {sorted(errors.items())[:3]}); run again "
                           f"to resume from the cache in {cache}")
    contradicted = sorted(e for e in edges if e[0] in excluded or e[1] in excluded)
    if contradicted:
        raise ValueError(f"a gene left out as not protein-coding is another gene's paralogue: {contradicted[:5]}")
    groups = components(discovered - excluded.keys(), edges)
    return groups, {"seed_genes": len(seeds), "genes": len(groups), "families": len(set(groups.values())),
                    "undirected_edges": len(edges), "excluded": excluded}


def families(seeds: set[str]) -> tuple[dict[str, tuple[str, str]], dict]:
    """({gene: (family id, split)}, summary); the table is also written to gene_groups.csv."""
    groups, info = closure(seeds)
    path = _raw(f"ensembl_{RELEASE}", "gene_groups.csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["gene", "group", "split"])
        writer.writeheader()
        writer.writerows([{"gene": g, "group": groups[g], "split": split_of(groups[g])} for g in sorted(groups)])
    info["gene_groups_sha256"] = sha256_file(path)
    return {g: (groups[g], split_of(groups[g])) for g in groups}, info


def shared_families() -> tuple[dict[str, tuple[str, str]], dict]:
    """The paralog families of the union of both tasks' candidate genes (the same table for DEV-01 and GEN-01)."""
    from . import haploinsufficiency, knockout_lethality

    hgnc = {r["hgnc_id"]: r["ensembl_gene_id"] for r in hgnc_table()}
    seeds = set()
    for row in knockout_lethality.embryo_candidates():
        gene = hgnc.get(row["hgnc_id"])
        if not gene:
            raise ValueError(f"DEV-01 candidate {row['hgnc_id']} has no Ensembl gene id")
        seeds.add(gene)
    seeds |= {r["ensembl_gene_id"] for r in haploinsufficiency.constraint_free_candidates()[1]}
    return families(seeds)


# ------------------------------------------------------------------------------ training-only fill and scaling
def train_only_matrix(values: np.ndarray, is_train: np.ndarray, channels: list[str],
                      splits: np.ndarray) -> tuple[np.ndarray, dict]:
    """(the standardized panel, per-channel statistics) of a panel with `np.nan` for a missing cell.

    A missing cell is filled with its channel's median over the training rows; each channel is then standardized
    with its training mean and standard deviation.
    """
    if values.shape[1] != len(channels) or values.shape[0] != len(is_train) or len(is_train) != len(splits):
        raise ValueError("the panel, the channel names and the split assignment disagree")
    out = np.array(values, dtype=np.float64, copy=True)
    info = {}
    for j, name in enumerate(channels):
        column = out[:, j]
        observed = np.isfinite(column)
        train_observed = observed & is_train
        if not train_observed.any():
            raise ValueError(f"{name}: no training row has a value, so no train-only fill exists")
        fill = float(np.median(column[train_observed]))
        column[~observed] = fill
        mean, sd = float(column[is_train].mean()), float(column[is_train].std())
        out[:, j] = (column - mean) / (sd if sd > 0 else 1.0)
        info[name] = {"train_fill_value": fill, "train_mean": mean, "train_sd": sd,
                      "constant_in_train": sd == 0,
                      "missing": {s: int((~observed & (splits == s)).sum()) for s in SPLITS},
                      "missing_total": int((~observed).sum()),
                      "train_p01_p50_p99": [float(np.percentile(out[is_train, j], p)) for p in (1, 50, 99)]}
    if not np.isfinite(out).all():
        raise ValueError("a standardized value is not finite")
    return out, info


def split_census(units: np.ndarray, y: np.ndarray, splits: np.ndarray, split: str) -> dict:
    take = splits == split
    u, yy = units[take], y[take]
    return {"n": int(take.sum()), "positive": int(yy.sum()), "negative": int((yy == 0).sum()),
            "units": int(len(set(u.tolist()))),
            "positive_units": int(len({g for g, l in zip(u, yy) if l == 1})),
            "negative_units": int(len({g for g, l in zip(u, yy) if l == 0})),
            "largest_unit": int(max(np.unique(u, return_counts=True)[1]))}


def no_family_in_two_splits(units: np.ndarray, splits: np.ndarray) -> None:
    overlap = {f"{a}|{b}": sorted(set(units[splits == a]) & set(units[splits == b]))
               for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    if any(overlap.values()):
        raise ValueError(f"a paralog family is in two splits: { {k: v for k, v in overlap.items() if v} }")


UNIT = ("paralog family: one connected component of the Ensembl Compara release-116 human paralogue graph "
        "(within_species_paralog, other_paralog, gene_split), closed over the genes of DEV-01 and GEN-01 and their "
        "unlabelled paralogues; the unit id is the component's smallest Ensembl gene id, the same in both tasks")
SPLIT_RULE = ("whole paralog families: the first 8 bytes of sha256 of a fixed key and the family id send a family "
              "to train (60%), dev (20%) or test (20%); no family is in two splits, a gene held by both DEV-01 and "
              "GEN-01 is in the same split in both, and no label or feature was read to make the assignment")
