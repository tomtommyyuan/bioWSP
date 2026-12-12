"""GEN-04 (cross-ancestry replication of GWAS leads) and GEN-05 (transferability of LD tag SNPs), built together.

Sources (all public): Pan-UK Biobank per-phenotype summary statistics for standing height (50), LDL direct (30780),
platelet count (30080) and automated systolic blood pressure (4080) with their phenotype manifest (~9 GB), and the
1000 Genomes Phase 3 (20130502, v5b, GRCh37) autosome VCFs with the release's sample panel, pedigree and related-
sample list (~15 GB).

Steps, each cached under $BIOWSP_RAW/gwas/work:
1. keep every Pan-UKB row with discovery (EUR) -log10 P > 7.3010299957;
2. EUR and AFR reference samples: unrelated by the release pedigree and related-sample list;
3. one streaming pass per chromosome: packed phased haplotypes of the EUR-common SNVs and discovery positions;
4. discovery-only clumping per trait: smallest P first (ties by chr, pos, ref, alt), drop everything within 1 Mb
   with EUR r^2 >= 0.1; a variant whose LD cannot be evaluated is rejected;
5. GEN-04 rows: lead x target (CSA; AFR is a sensitivity arm, not exported). Label 1 when the target effect has the
   discovery sign and -log10 P_target > log10(m / 0.05), m = the complete eligible set of that (trait, target);
   a missing or low-confidence target is unknown and excluded. Features: discovery statistics, frequencies, cohort
   sizes and EUR LD context;
6. GEN-05 rows: each lead's EUR tags (r^2 >= 0.8 within 500 kb, both EUR-common); label 1 when the pair's AFR r^2
   >= 0.8, unknown when either variant is rare in AFR. Features: EUR r^2, both populations' frequencies, distance;
7. one union-find over GRCh37 loci for both tasks (pair edges, and leads within 1 Mb), a hash-rank 60/20/20 split of
   the components, and training-only median imputation, missingness indicators and z-scores per task.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch, raw
from ._tables import read_csv, write_splits

# The fixed hash salt of the published splits: its exact bytes decide every split.
SPLIT_SALT = bytes.fromhex("62696f7773702d7031312d67656e2d7631").decode()
NAMESPACE = "human_GRCh37_locus"
GENOME_WIDE_NEGLOG10 = 7.3010299957          # P < 5e-8
CLUMP_R2, CLUMP_WINDOW_BP = 0.1, 1_000_000
TAG_WINDOW_BP, TAG_SOURCE_R2, TARGET_LABEL_R2 = 500_000, 0.8, 0.8
COMMON_AF_LO, COMMON_AF_HI = 0.05, 0.95
MIN_MINOR_HAPLOTYPES = 10                    # LD reliability floor, both panels
DISCOVERY, PRIMARY_TARGET = "EUR", "CSA"

PAN_URL = "https://pan-ukb-us-east-1.s3.amazonaws.com/"
PAN_MANIFEST = ("sumstats_release/phenotype_manifest.tsv.bgz",
                "58343c50b06be5cee7a56a1d1a38c30065aa4321a8d8e6b3471d971e0a5b812c")
PAN_TRAITS = {
    "50": {"filename": "continuous-50-both_sexes-irnt.tsv.bgz", "targets": ["CSA", "AFR"],
           "sha256": "4e5d5be06d2dff77e842751b3bca37bcb2ecca2603702f92ce101b1ee45d51ac"},
    "30780": {"filename": "biomarkers-30780-both_sexes-irnt.tsv.bgz", "targets": ["CSA"],
              "sha256": "4ef3a62b6622e160b6a7cd55c2d0c80369557eabce9b7f9bbe23b20140997002"},
    "30080": {"filename": "continuous-30080-both_sexes-irnt.tsv.bgz", "targets": ["CSA", "AFR"],
              "sha256": "603ac64bb20b02d1bb7b6ea5863252f629c793b60bd860ccd5c5bff751ed1145"},
    "4080": {"filename": "continuous-4080-both_sexes-irnt.tsv.bgz", "targets": ["CSA"],
             "sha256": "2602b3a2e87b9373da904608229d388cba1712b07a1a21fe85ed83692e283c53"},
}
KG_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/"
KG_VCF = "ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
KG_SUPPORT = {"integrated_call_samples_v3.20130502.ALL.panel":
              "b4023dc6ee2d62ee89c8d4d347db4d348e65518d66d346574cdae7a4bbd76858",
              "integrated_call_samples_v3.20200731.ALL.ped":
              "9e6cfba34e94eafb93100ac77e8dd97d9a51cc0164dbe64290d8d0bf437cbc47",
              "20140625_related_individuals.txt":
              "359d59d1263c208fe8876817cc1ddc98aa3096c2c2212d3e13fdfb92b25ece3d"}
KG_VCF_SHA256 = {
    "1": "d259ae8ba408048e9b793dd70970fde5d426e8f165464d5e6bdee7963f27c4b9",
    "2": "537f740d03c872933310523d8b06e896ef166b70d546b2cfeab1ceee0bc566dd",
    "3": "8ad55cd4e47512c365431a36274f94ec5a6df0db6bf2e1a9b865692eb8c3270d",
    "4": "630228658cebc54f82716b9df511ee418ead88010487695d24553340ee8d950b",
    "5": "3b9341901d5aa42bc15c6cc87d683dac4f1e1591dd82a4bb7c78c5081ef85227",
    "6": "f54a80c00fbfbe3e89a9e877d382e4f8afad4911597ad79bdcaa9db51f44c983",
    "7": "f67f9531b34b278a25a450216bc2609251bbe15d91cc0a4b67dcb02e110631f8",
    "8": "55e2ff63b4e67b816d4584f7f9775714beff63c6bf3bb3e614ed9402044ea4e8",
    "9": "ada97534be62e5153822257bc17c2436eed16c3494c8e83bc7cd8be690b2afc1",
    "10": "b3d73ae3e6c3999ddc1fba4bf4322e07bdc225b54f5d4603eabc9f67ec10ff54",
    "11": "64b9f63f6d3b5056f60cb297016d9da169e0668083620e4819c934259cd5b6d1",
    "12": "05845d1e5b8720a27298ddebaf76234744d308916d97f54355cf98a1f9962fc5",
    "13": "564ebefc96e4b5c795979eebc81d57aca11b1b61ddec8085772864e227824f8d",
    "14": "e39a17eb5004440697f27678c8a67b80054d880bb20a58ccde341cb34a4b7378",
    "15": "79c35fdbc2eb00ef8220c7825283851e2aed14a56704b5f9c7f9156f99e96ef0",
    "16": "9c021e589e619c77d0efdfb3ad9bf89752d32cd9b3916d2efb88168dbeef6284",
    "17": "dd7082883b50aac8126c6e9864158cd875c5a60780f1bff700ce9cb85d0383c1",
    "18": "820017d0708a8beb856c997470ba06bd9e39e886b3818a6f398a6e6159cd1c2c",
    "19": "26683a440906e6a789636ccff4b039e923a5c7d31bde50351a760e494c1bf0c3",
    "20": "1bbddc1eac3b35d9408bdfb435632126614a7ac89d32d27aa30db6dc94600fec",
    "21": "1942e0709625d77928b191e5a1bfbf523aad2fee1764994a599ae4623305cace",
    "22": "a90c16c4ff2b3196476d506ae13cb3047fae8670163c7c932c4b0239aef3daf5",
}
AUTOSOMES = [str(c) for c in range(1, 23)]
GRCH37_LEN = {"1": 249250621, "2": 243199373, "3": 198022430, "4": 191154276, "5": 180915260, "6": 171115067,
              "7": 159138663, "8": 146364022, "9": 141213431, "10": 135534747, "11": 135006516, "12": 133851895,
              "13": 115169878, "14": 107349540, "15": 102531392, "16": 90354753, "17": 81195210, "18": 78077248,
              "19": 59128983, "20": 63025520, "21": 48129895, "22": 51304566}
# Free-text pedigree comments that leave kinship or identity unresolved: such a sample is excluded.
UNRESOLVED_PEDIGREE_WORDS = ("trio", "directional", "contaminat", "duplicate", "related", "sibling", "parent",
                             "child", "twin", "mislabel", "swap", "uncertain")
BASES = {"A", "C", "G", "T"}
TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
GEN04_FEATURES = ["beta_discovery", "abs_beta_discovery", "se_discovery", "z_discovery", "abs_z_discovery",
                  "neglog10_pval_discovery", "af_discovery", "maf_discovery", "af_target_marginal",
                  "maf_target_marginal", "abs_af_difference", "log_effective_n_ratio", "log10_n_target",
                  "ld_tag_count_r2_80", "ld_score_sum_r2", "n_significant_within_1mb", "log1p_distance_nearest_lead",
                  "is_transition"]
GEN05_FEATURES = ["source_r2", "af_source_index", "af_source_tag", "maf_source_index", "maf_source_tag",
                  "abs_af_difference_source", "af_target_index", "af_target_tag", "maf_target_index",
                  "maf_target_tag", "abs_af_difference_target", "abs_af_shift_index", "abs_af_shift_tag",
                  "log1p_distance_bp", "is_transition_index", "is_transition_tag"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def variant_id(chrom, pos, ref, alt) -> str:
    return f"{chrom}:{pos}:{ref}:{alt}"


def is_snv(ref: str, alt: str) -> bool:
    return len(ref) == 1 and len(alt) == 1 and ref in BASES and alt in BASES and ref != alt


def work(*parts: str) -> Path:
    return raw("gwas", "work", *parts)


def _done(path: Path, write) -> Path:
    """Write `path` once (through a temporary name); reuse it afterwards."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        write(tmp)
        tmp.rename(path)
    return path


def _open_text(path: Path):
    """A byte stream of a gzip/BGZF file; the external gzip is used when present (much faster)."""
    try:
        proc = subprocess.Popen(["gzip", "-cd", str(path)], stdout=subprocess.PIPE, bufsize=1 << 22)
        return proc.stdout, proc
    except FileNotFoundError:
        return gzip.open(path, "rb"), None


def _close(stream, proc, what: str) -> None:
    if proc is not None:
        proc.stdout.close()
        if proc.wait() != 0:
            raise ValueError(f"{what}: decompression failed")
    else:
        stream.close()


# ------------------------------------------------------------------------------------------------- Pan-UKB
def pan_file(code: str) -> Path:
    spec = PAN_TRAITS[code]
    return fetch(PAN_URL + "sumstats_flat_files/" + spec["filename"], raw("gwas", "pan_ukb", spec["filename"]),
                 spec["sha256"])


def pan_traits() -> dict:
    """Per trait, from the publisher manifest: the EUR discovery size and each target's size and QC."""
    path = fetch(PAN_URL + PAN_MANIFEST[0], raw("gwas", "pan_ukb", "phenotype_manifest.tsv.bgz"), PAN_MANIFEST[1])
    manifest = pd.read_csv(path, sep="\t", compression="gzip", dtype={"phenocode": str})
    rows = manifest[(manifest.phenocode.isin(PAN_TRAITS)) & (manifest.pheno_sex == "both_sexes")
                    & (manifest.modifier == "irnt")]
    require(len(rows) == len(PAN_TRAITS), "trait panel changed in the manifest")
    out = {}
    for row in rows.sort_values("phenocode").to_dict("records"):
        code = row["phenocode"]
        require(row["filename"] == PAN_TRAITS[code]["filename"], f"{code}: manifest filename changed")
        passed = str(row["pops_pass_qc"]).split(",")
        require(DISCOVERY in passed, f"{code}: EUR does not pass manifest QC")
        targets = {}
        for target in PAN_TRAITS[code]["targets"]:
            targets[target] = {"n": _as_int(row.get(f"n_cases_{target}")), "pass_qc": target in passed,
                               "role": "primary" if target == PRIMARY_TARGET else "sensitivity"}
            require(targets[target]["pass_qc"], f"{code}/{target}: manifest QC does not support this target")
        out[code] = {"n_discovery_EUR": _as_int(row.get("n_cases_EUR")), "targets": targets}
    return out


def _as_int(x):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return None
        return int(float(x))
    except (TypeError, ValueError):
        return None


def significant_rows(code: str) -> Path:
    """One pass over a trait file, keeping the rows with discovery -log10 P > 7.3010299957 (needed columns only)."""
    def write(tmp: Path):
        spec = PAN_TRAITS[code]
        stream, proc = _open_text(pan_file(code))
        header = stream.readline().decode().rstrip("\n").split("\t")
        index = {name: i for i, name in enumerate(header)}
        need = ["chr", "pos", "ref", "alt"]
        for pop in [DISCOVERY] + spec["targets"]:
            need += [f"{p}{pop}" for p in ("beta_", "se_", "neglog10_pval_", "af_", "low_confidence_")]
        missing = [c for c in need if c not in index]
        require(not missing, f"{code}: missing columns {missing}")
        take = [index[c] for c in need]
        p_col, ncol = index[f"neglog10_pval_{DISCOVERY}"], len(header)
        with gzip.open(tmp, "wt", compresslevel=6) as out:
            out.write("\t".join(need) + "\n")
            for line in stream:
                field = line.rstrip(b"\n").split(b"\t")
                if len(field) != ncol:
                    continue
                try:
                    int(field[1])
                except ValueError:
                    continue
                p = field[p_col]
                if p == b"NA" or float(p) <= GENOME_WIDE_NEGLOG10:
                    continue
                out.write("\t".join(field[i].decode() for i in take) + "\n")
        _close(stream, proc, code)
    return _done(work("pan", f"pan_sig_{code}.tsv.gz"), write)


def load_significant(code: str) -> pd.DataFrame:
    frame = read_csv(significant_rows(code), sep="\t", dtype={"chr": str, "ref": str, "alt": str},
                     na_values=["NA", ""], keep_default_na=False)
    frame["pos"] = frame["pos"].astype(np.int64)
    frame["trait"] = code
    return frame


def candidate_positions() -> dict:
    """{chrom: sorted discovery-significant positions of any trait}; the haplotype cache keeps them."""
    def write(tmp: Path):
        per = defaultdict(set)
        for code in sorted(PAN_TRAITS):
            frame = load_significant(code)
            for chrom, pos in zip(frame["chr"], frame["pos"]):
                if chrom in GRCH37_LEN:
                    per[chrom].add(int(pos))
        tmp.write_text(json.dumps({c: sorted(v) for c, v in per.items()}))
    return json.loads(_done(work("pan", "candidate_positions.json"), write).read_text())


# ------------------------------------------------------------------------------------------- 1000 Genomes
def kg_file(name: str) -> Path:
    return fetch(KG_URL + name, raw("gwas", "kg1000", name), KG_SUPPORT[name])


def population_samples(populations=("EUR", "AFR")) -> dict:
    """{population: unrelated samples in panel order}. Unknown kinship is excluded; super_pop is no evidence."""
    def write(tmp: Path):
        panel = pd.read_csv(kg_file("integrated_call_samples_v3.20130502.ALL.panel"), sep="\t")
        panel = panel.dropna(axis=1, how="all")
        ped = pd.read_csv(kg_file("integrated_call_samples_v3.20200731.ALL.ped"), sep="\t", dtype=str).fillna("")
        ped.columns = [c.strip() for c in ped.columns]
        ped = ped.set_index("Individual ID" if "Individual ID" in ped.columns else ped.columns[1])
        related_rows = [ln.strip().split("\t") for ln in
                        kg_file("20140625_related_individuals.txt").read_text().splitlines() if ln.strip()]
        related_ids = {r[0] for r in related_rows[1:]}
        in_panel = set(panel["sample"])
        rel_cols = [c for c in ("Paternal ID", "Maternal ID", "Siblings", "Second Order", "Third Order", "Children")
                    if c in ped.columns]
        comment_col = "Other Comments" if "Other Comments" in ped.columns else None
        decisions = {}
        for sample in sorted(in_panel):
            if sample in related_ids or sample not in ped.index:
                decisions[sample] = "excluded"
                continue
            row = ped.loc[sample]
            if isinstance(row, pd.DataFrame):
                decisions[sample] = "excluded"
                continue
            linked = set()
            for col in rel_cols:
                value = str(row.get(col, "")).strip()
                if value in ("", "0", "nan"):
                    continue
                for token in value.replace(";", ",").split(","):
                    token = token.strip()
                    if token and token not in ("0", "-"):
                        linked.add(token)
            note = str(row.get(comment_col, "")).strip() if comment_col else ""
            uncertain = any(word in note.lower() for word in UNRESOLVED_PEDIGREE_WORDS)
            decisions[sample] = "excluded" if (linked & in_panel) or uncertain else "retained"
        keep = {pop: [s for s in panel.loc[panel.super_pop == pop, "sample"].tolist()
                      if decisions[s] == "retained"] for pop in populations}
        tmp.write_text(json.dumps(keep))
    return json.loads(_done(work("kg1000_samples.json"), write).read_text())


class HaplotypeBlock:
    """Packed phased haplotypes for one chromosome, plus allele frequencies."""

    def __init__(self, path: Path, populations=("EUR", "AFR")):
        z = np.load(path, allow_pickle=False)
        self.chrom, self.pos, self.ref, self.alt = str(z["chrom"]), z["pos"], z["ref"], z["alt"]
        self.packed = {p: z[f"packed_{p}"] for p in populations}
        self.n_hap = {p: int(z[f"n_hap_{p}"]) for p in populations}
        self.af = {p: z[f"af_{p}"] for p in populations}

    def haplotypes(self, rows, population: str) -> np.ndarray:
        """Unpack rows -> (len(rows), n_hap) uint8 of 0/1 alleles."""
        bits = np.unpackbits(self.packed[population][rows], axis=1)
        return bits[:, :self.n_hap[population]]


def _parse_gt_block(tail: bytes, n_samples: int):
    """Exact parse of `0|0`-style phased GT for every sample; None when not that shape."""
    if len(tail) != 4 * n_samples - 1:
        return None
    arr = np.frombuffer(tail, dtype=np.uint8)
    if not (arr[1::4] == 0x7C).all():            # '|' everywhere: phased only
        return None
    if n_samples > 1 and not (arr[3::4] == 0x09).all():
        return None
    a = arr[0::4].astype(np.int16) - 48
    b = arr[2::4].astype(np.int16) - 48
    if a.min() < 0 or a.max() > 1 or b.min() < 0 or b.max() > 1:
        return None
    out = np.empty(2 * n_samples, dtype=np.uint8)
    out[0::2] = a
    out[1::2] = b
    return out


def haplotype_cache(chrom: str) -> Path:
    """One streaming pass over a chromosome's VCF: PASS biallelic SNVs that are EUR-common or discovery
    positions, with packed haplotypes, allele frequencies and minor-allele counts per population."""
    def write(tmp: Path):
        samples = population_samples()
        candidates = set(candidate_positions().get(chrom, []))
        vcf = fetch(KG_URL + KG_VCF.format(c=chrom), raw("gwas", "kg1000", KG_VCF.format(c=chrom)),
                    KG_VCF_SHA256[chrom])
        populations = list(samples)
        stream, proc = _open_text(vcf)
        order, n_samples, index, seen = None, 0, {}, set()
        pos_list, ref_list, alt_list = [], [], []
        packed = {p: [] for p in populations}
        af = {p: [] for p in populations}
        mac = {p: [] for p in populations}
        for line in stream:
            if line.startswith(b"#"):
                if line.startswith(b"#CHROM"):
                    ids = line.rstrip(b"\n").decode().split("\t")[9:]
                    n_samples = len(ids)
                    require(len(set(ids)) == n_samples, "duplicate sample ids in VCF")
                    position_of = {s: i for i, s in enumerate(ids)}
                    for pop in populations:
                        require(all(s in position_of for s in samples[pop]), f"{pop} samples absent from the VCF")
                        idx = np.array([position_of[s] for s in samples[pop]], dtype=np.int64)
                        index[pop] = np.empty(2 * len(idx), dtype=np.int64)
                        index[pop][0::2] = 2 * idx
                        index[pop][1::2] = 2 * idx + 1
                    order = ids
                continue
            require(order is not None, "VCF body before #CHROM header")
            field = line.split(b"\t", 9)
            if len(field) < 10 or field[6] != b"PASS":
                continue
            ref, alt = field[3].decode(), field[4].decode()
            if not is_snv(ref, alt) or field[8].split(b":")[0] != b"GT":
                continue
            position = int(field[1])
            hap = _parse_gt_block(field[9].rstrip(b"\r\n"), n_samples)
            if hap is None:
                continue
            sub = {p: hap[index[p]] for p in populations}
            freq = {p: float(sub[p].mean()) for p in populations}
            count = {p: int(min(sub[p].sum(), len(sub[p]) - sub[p].sum())) for p in populations}
            if not (COMMON_AF_LO <= freq["EUR"] <= COMMON_AF_HI or position in candidates):
                continue
            key = (position, ref, alt)
            if key in seen:
                continue
            seen.add(key)
            pos_list.append(position)
            ref_list.append(ref)
            alt_list.append(alt)
            for pop in populations:
                packed[pop].append(np.packbits(sub[pop]))
                af[pop].append(freq[pop])
                mac[pop].append(count[pop])
        _close(stream, proc, f"chr{chrom}")
        pos = np.asarray(pos_list, dtype=np.int64)
        order_idx = np.argsort(pos, kind="stable") if not (np.diff(pos) >= 0).all() else np.arange(len(pos))
        payload = {"chrom": np.array(chrom), "pos": pos[order_idx],
                   "ref": np.array(ref_list, dtype="S1")[order_idx], "alt": np.array(alt_list, dtype="S1")[order_idx]}
        for pop in populations:
            block = np.vstack(packed[pop]) if packed[pop] else np.zeros((0, 1), np.uint8)
            payload[f"packed_{pop}"] = block[order_idx]
            payload[f"n_hap_{pop}"] = np.array(2 * len(samples[pop]))
            payload[f"af_{pop}"] = np.asarray(af[pop], dtype=np.float64)[order_idx]
            payload[f"mac_{pop}"] = np.asarray(mac[pop], dtype=np.int32)[order_idx]
        with open(tmp, "wb") as f:
            np.savez(f, **payload)
    return _done(work("hap", f"hap_chr{chrom}.npz"), write)


def r2_against(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """r^2 of every row of `matrix` against `vector` (complete 0/1 haplotypes); NaN without variance."""
    matrix = np.asarray(matrix, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64).ravel()
    n = vector.size
    require(matrix.shape[1] == n, "haplotype counts differ")
    cov = (matrix @ vector) / n - matrix.mean(axis=1) * vector.mean()
    denom = matrix.var(axis=1) * vector.var()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(denom > 0, cov ** 2 / denom, np.nan)
    return np.clip(out, 0.0, 1.0)


def r2_standard_error(r2: float, n_hap: int) -> float:
    """Fisher-z delta-method SE of r^2."""
    if not np.isfinite(r2) or n_hap <= 4:
        return float("nan")
    r = math.sqrt(max(min(r2, 1.0), 0.0))
    return abs(2.0 * r * (1.0 - r * r)) / math.sqrt(n_hap - 3)


# ------------------------------------------------------------------------------------------------- clumping
def harmonise(frame: pd.DataFrame, block: HaplotypeBlock):
    """(panel row or -1, ref/alt swapped, reason) per discovery variant: exact or swapped allele pair only."""
    key = {(int(p), r.decode(), a.decode()): i for i, (p, r, a) in enumerate(zip(block.pos, block.ref, block.alt))}
    by_position = defaultdict(list)
    for (p, r, a), i in key.items():
        by_position[p].append((r, a, i))
    rows = np.full(len(frame), -1, dtype=np.int64)
    flip = np.zeros(len(frame), dtype=bool)
    reason = np.array(["matched"] * len(frame), dtype=object)
    for n, (p, r, a) in enumerate(zip(frame["pos"], frame["ref"], frame["alt"])):
        p = int(p)
        if (p, r, a) in key:
            rows[n] = key[(p, r, a)]
        elif (p, a, r) in key:
            rows[n] = key[(p, a, r)]
            flip[n] = True
        elif p in by_position:
            reason[n] = "reference_panel_allele_mismatch"
        else:
            reason[n] = "absent_from_reference_panel"
    return rows, flip, reason


def leads(code: str) -> Path:
    """Deterministic discovery-only clumping of one trait, chromosome by chromosome."""
    def write(tmp: Path):
        frame = load_significant(code).reset_index(drop=True)
        reason = np.array(["pass"] * len(frame), dtype=object)
        reason[~frame["chr"].isin(GRCH37_LEN).to_numpy()] = "non_autosome"
        snv = np.array([is_snv(r, a) for r, a in zip(frame["ref"], frame["alt"])])
        reason[(reason == "pass") & ~snv] = "not_biallelic_snv"
        lowconf = frame[f"low_confidence_{DISCOVERY}"].astype(str).str.lower().ne("false").to_numpy()
        reason[(reason == "pass") & lowconf] = "discovery_low_confidence"
        numeric = [f"beta_{DISCOVERY}", f"se_{DISCOVERY}", f"af_{DISCOVERY}", f"neglog10_pval_{DISCOVERY}"]
        finite = np.isfinite(frame[numeric].to_numpy(dtype=float)).all(axis=1)
        positive_se = frame[f"se_{DISCOVERY}"].to_numpy(dtype=float) > 0
        reason[(reason == "pass") & ~(finite & positive_se)] = "discovery_nonfinite_or_zero_se"
        keep = reason == "pass"
        frame["quality_pass"] = keep
        frame["panel_row"] = -1
        frame["panel_flip"] = False
        frame["status"] = ["pending" if k else f"quality_excluded_{w}" for k, w in zip(keep, reason)]
        frame["lead_variant"] = ""
        frame["clump_r2"] = np.nan
        for chrom in sorted(set(frame.loc[keep, "chr"]), key=int):
            path = haplotype_cache(chrom)
            block = HaplotypeBlock(path)
            sel = np.flatnonzero(keep & (frame["chr"].to_numpy() == chrom))
            rows, flip, why = harmonise(frame.iloc[sel], block)
            frame.loc[frame.index[sel], "panel_row"] = rows
            frame.loc[frame.index[sel], "panel_flip"] = flip
            unmatched = rows < 0
            for i, w in zip(sel[unmatched], why[unmatched]):
                frame.at[frame.index[i], "status"] = f"rejected_{w}"
            matched = ~unmatched
            mac = np.zeros(len(sel), dtype=np.int64)
            mac[matched] = np.load(path)[f"mac_{DISCOVERY}"][rows[matched]]
            weak = matched & (mac < MIN_MINOR_HAPLOTYPES)
            for i in sel[weak]:
                frame.at[frame.index[i], "status"] = "rejected_ld_unreliable_low_count"
            usable = sel[matched & ~weak]
            if len(usable) == 0:
                continue
            # Position order makes every 1 Mb window a contiguous slice.
            usable = usable[np.argsort(frame["pos"].to_numpy()[usable], kind="stable")]
            pos = frame["pos"].to_numpy()[usable]
            reference = frame["ref"].to_numpy()[usable]
            alternate = frame["alt"].to_numpy()[usable]
            significance = frame[f"neglog10_pval_{DISCOVERY}"].to_numpy(float)[usable]
            # smallest discovery P first; ties by (chr, pos, ref, alt), the chromosome being fixed here
            priority = np.lexsort((alternate, reference, pos, -significance))
            hap = block.haplotypes(frame["panel_row"].to_numpy()[usable], DISCOVERY).astype(np.float64)
            alive = np.ones(len(usable), dtype=bool)
            status = np.array(["pending"] * len(usable), dtype=object)
            lead_of = np.array([""] * len(usable), dtype=object)
            clump_r2 = np.full(len(usable), np.nan)
            for j in priority:
                if not alive[j]:
                    continue
                alive[j] = False
                lead_id = variant_id(chrom, int(pos[j]), reference[j], alternate[j])
                status[j] = "lead"
                lead_of[j] = lead_id
                lo = int(np.searchsorted(pos, pos[j] - CLUMP_WINDOW_BP, "left"))
                hi = int(np.searchsorted(pos, pos[j] + CLUMP_WINDOW_BP, "right"))
                r2 = r2_against(hap[lo:hi], hap[j])
                local = alive[lo:hi]
                for k in np.flatnonzero(local & (r2 >= CLUMP_R2)):
                    alive[lo + k] = False
                    status[lo + k] = "clumped_r2_ge_threshold"
                    lead_of[lo + k] = lead_id
                    clump_r2[lo + k] = float(r2[k])
                for k in np.flatnonzero(local & ~np.isfinite(r2)):      # LD cannot be evaluated: rejected
                    alive[lo + k] = False
                    status[lo + k] = "rejected_unknown_ld_within_window"
                    lead_of[lo + k] = lead_id
            frame.loc[frame.index[usable], "status"] = status
            frame.loc[frame.index[usable], "lead_variant"] = lead_of
            frame.loc[frame.index[usable], "clump_r2"] = clump_r2
            del block, hap
        out = frame[frame["status"].eq("lead").to_numpy()].copy()
        out["variant"] = [variant_id(c, p, r, a) for c, p, r, a in zip(out["chr"], out["pos"], out["ref"], out["alt"])]
        out.to_csv(tmp, sep="\t", index=False, compression="gzip")
    return _done(work("leads", f"leads_{code}.tsv.gz"), write)


def load_leads(code: str) -> pd.DataFrame:
    return read_csv(leads(code), sep="\t", dtype={"chr": str, "ref": str, "alt": str}, na_values=["NA", ""],
                    keep_default_na=False, compression="gzip")


# --------------------------------------------------------------------------------------------- task rows
def pan_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Replication labels; m is the size of the complete eligible set of each (trait, target)."""
    keys = ["trait", "target", "variant"]
    require(not frame.duplicated(keys).any(), "duplicate eligible lead")
    f = frame.copy()
    numeric = ["beta_discovery", "beta_target", "neglog10_pval_discovery", "neglog10_pval_target"]
    finite = np.isfinite(f[numeric]).all(axis=1)
    eligible = (f.target_valid & finite & (f.neglog10_pval_discovery > -math.log10(5e-8))
                & (f.neglog10_pval_target >= 0))
    f["label"] = pd.Series(pd.NA, index=f.index, dtype="Int64")
    f["m"] = pd.Series(pd.NA, index=f.index, dtype="Int64")
    for _, g in f[eligible].groupby(["trait", "target"], sort=True):
        m = len(g)
        f.loc[g.index, "m"] = m
        f.loc[g.index, "label"] = ((g.beta_discovery * g.beta_target > 0)
                                   & (g.neglog10_pval_target > math.log10(m / .05))).astype(int)
    return f


def gen04_rows() -> Path:
    """Leads x targets: labels, features and unknown reasons."""
    def write(tmp: Path):
        traits = pan_traits()
        rows = []
        for code in sorted(PAN_TRAITS):
            lead_frame = load_leads(code)
            sig = load_significant(code)
            sig_pos = {c: np.sort(g["pos"].to_numpy()) for c, g in sig.groupby("chr")}
            lead_pos = {c: np.sort(g["pos"].to_numpy()) for c, g in lead_frame.groupby("chr")}
            for chrom, group in lead_frame.groupby("chr"):
                block = HaplotypeBlock(haplotype_cache(chrom))
                common = np.flatnonzero((block.af["EUR"] >= COMMON_AF_LO) & (block.af["EUR"] <= COMMON_AF_HI))
                common_pos = block.pos[common]
                for _, lead in group.iterrows():
                    panel_row = int(lead["panel_row"])
                    lo = np.searchsorted(common_pos, lead["pos"] - TAG_WINDOW_BP, "left")
                    hi = np.searchsorted(common_pos, lead["pos"] + TAG_WINDOW_BP, "right")
                    neighbours = common[lo:hi]
                    if len(neighbours):
                        window = block.haplotypes(neighbours, "EUR").astype(np.float64)
                        lead_hap = block.haplotypes(np.array([panel_row]), "EUR")[0].astype(np.float64)
                        r2 = r2_against(window, lead_hap)
                        good = np.isfinite(r2)
                        tag_count = int((r2[good] >= TAG_SOURCE_R2).sum())
                        score = float(r2[good][r2[good] >= CLUMP_R2].sum())
                        del window
                    else:
                        tag_count, score = 0, 0.0
                    p = sig_pos[chrom]
                    n_sig = int(np.searchsorted(p, lead["pos"] + CLUMP_WINDOW_BP, "right")
                                - np.searchsorted(p, lead["pos"] - CLUMP_WINDOW_BP, "left"))
                    # drop exactly one zero distance (this lead), so a second lead at the same position counts
                    distances = np.sort(np.abs(lead_pos[chrom] - lead["pos"]))[1:]
                    nearest = float(distances[0]) if len(distances) else np.nan
                    base = {"trait": code, "variant": variant_id(chrom, int(lead["pos"]), lead["ref"], lead["alt"]),
                            "chr": chrom, "pos": int(lead["pos"]), "ref": lead["ref"], "alt": lead["alt"],
                            "beta_discovery": float(lead[f"beta_{DISCOVERY}"]),
                            "se_discovery": float(lead[f"se_{DISCOVERY}"]),
                            "af_discovery": float(lead[f"af_{DISCOVERY}"]),
                            "neglog10_pval_discovery": float(lead[f"neglog10_pval_{DISCOVERY}"]),
                            "ld_tag_count_r2_80": tag_count, "ld_score_sum_r2": score,
                            "n_significant_within_1mb": n_sig, "distance_nearest_lead": nearest}
                    for target in PAN_TRAITS[code]["targets"]:
                        record = dict(base)
                        record["target"] = target
                        for field in ("beta", "se", "af", "neglog10_pval"):
                            value = lead.get(f"{field}_{target}")
                            record[f"{field}_target"] = float(value) if pd.notna(value) else np.nan
                        flag = str(lead.get(f"low_confidence_{target}", "NA")).lower()
                        record["low_confidence_target"] = flag
                        qc = traits[code]["targets"][target]
                        record["n_target"] = qc["n"]
                        record["n_discovery"] = traits[code]["n_discovery_EUR"]
                        record["target_role"] = qc["role"]
                        valid = (flag == "false" and qc["pass_qc"] and
                                 np.isfinite([record["beta_target"], record["se_target"], record["af_target"],
                                              record["neglog10_pval_target"]]).all() and record["se_target"] > 0)
                        record["target_valid"] = bool(valid)
                        record["unknown_reason"] = ("" if valid else "target_low_confidence" if flag == "true"
                                                    else "target_absent" if flag == "na"
                                                    else "target_nonfinite_or_zero_se")
                        rows.append(record)
                del block
        frame = pd.DataFrame(rows)
        labelled = pan_labels(frame[["trait", "target", "variant", "beta_discovery", "beta_target",
                                     "neglog10_pval_discovery", "neglog10_pval_target", "target_valid"]])
        frame["label"] = labelled["label"].to_numpy()
        frame["m"] = labelled["m"].to_numpy()
        frame["z_discovery"] = frame["beta_discovery"] / frame["se_discovery"]
        frame["abs_beta_discovery"] = frame["beta_discovery"].abs()
        frame["abs_z_discovery"] = frame["z_discovery"].abs()
        frame["maf_discovery"] = np.minimum(frame["af_discovery"], 1 - frame["af_discovery"])
        frame["af_target_marginal"] = frame["af_target"]
        frame["maf_target_marginal"] = np.minimum(frame["af_target_marginal"], 1 - frame["af_target_marginal"])
        frame["abs_af_difference"] = (frame["af_discovery"] - frame["af_target_marginal"]).abs()
        frame["log_effective_n_ratio"] = np.log(frame["n_target"].astype(float) / frame["n_discovery"].astype(float))
        frame["log10_n_target"] = np.log10(frame["n_target"].astype(float))
        frame["log1p_distance_nearest_lead"] = np.log1p(frame["distance_nearest_lead"])
        frame["is_transition"] = [float((r, a) in TRANSITIONS) for r, a in zip(frame["ref"], frame["alt"])]
        frame["unit_id"] = [f"{t}|{g}|{v}" for t, g, v in zip(frame["trait"], frame["target"], frame["variant"])]
        require(frame["unit_id"].is_unique, "duplicate GEN-04 unit id")
        frame.to_csv(tmp, sep="\t", index=False, compression="gzip")
    return _done(work("gen04_rows.tsv.gz"), write)


def gen05_rows(source: str = "EUR", target: str = "AFR", chunk: int = 4000) -> Path:
    """Index/tag pairs from the leads of all four traits, EUR -> AFR."""
    def write(tmp: Path):
        index_rows = []
        for code in sorted(PAN_TRAITS):
            for _, lead in load_leads(code).iterrows():
                index_rows.append({"chr": lead["chr"], "pos": int(lead["pos"]), "ref": lead["ref"],
                                   "alt": lead["alt"], "panel_row": int(lead["panel_row"]), "trait": code})
        index_frame = pd.DataFrame(index_rows)
        index_frame["variant"] = [variant_id(c, p, r, a) for c, p, r, a in
                                  zip(index_frame["chr"], index_frame["pos"], index_frame["ref"], index_frame["alt"])]
        traits_per_index = index_frame.groupby("variant")["trait"].apply(lambda s: ",".join(sorted(set(s))))
        index_frame = index_frame.drop_duplicates("variant").set_index("variant")
        pairs = {}
        for chrom, group in index_frame.groupby("chr"):
            path = haplotype_cache(chrom)
            block = HaplotypeBlock(path)
            z = np.load(path)
            mac_source, mac_target = z[f"mac_{source}"], z[f"mac_{target}"]
            common = np.flatnonzero((block.af[source] >= COMMON_AF_LO) & (block.af[source] <= COMMON_AF_HI)
                                    & (mac_source >= MIN_MINOR_HAPLOTYPES))
            common_pos = block.pos[common]
            n_hap_target = block.n_hap[target]
            for variant, index in group.sort_values("pos").iterrows():
                panel_row = int(index["panel_row"])
                af_index = float(block.af[source][panel_row])
                if not (COMMON_AF_LO <= af_index <= COMMON_AF_HI):
                    continue
                lo = np.searchsorted(common_pos, index["pos"] - TAG_WINDOW_BP, "left")
                hi = np.searchsorted(common_pos, index["pos"] + TAG_WINDOW_BP, "right")
                neighbours = common[lo:hi]
                neighbours = neighbours[neighbours != panel_row]
                if not len(neighbours):
                    continue
                hap_index_source = block.haplotypes(np.array([panel_row]), source)[0].astype(np.float64)
                hap_index_target = block.haplotypes(np.array([panel_row]), target)[0].astype(np.float64)
                for start in range(0, len(neighbours), chunk):
                    part = neighbours[start:start + chunk]
                    r2 = r2_against(block.haplotypes(part, source).astype(np.float64), hap_index_source)
                    chosen = np.isfinite(r2) & (r2 >= TAG_SOURCE_R2)
                    selected = part[chosen]
                    if not len(selected):
                        continue
                    values = r2[chosen]
                    target_r2 = r2_against(block.haplotypes(selected, target).astype(np.float64), hap_index_target)
                    for k, row in enumerate(selected):
                        tag = variant_id(chrom, int(block.pos[row]), block.ref[row].decode(), block.alt[row].decode())
                        key = tuple(sorted((variant, tag)))
                        if key in pairs:
                            continue
                        af_t_index = float(block.af[target][panel_row])
                        af_t_tag = float(block.af[target][row])
                        reason = ""
                        if int(mac_target[panel_row]) < MIN_MINOR_HAPLOTYPES:
                            reason = "target_index_low_allele_count"
                        elif int(mac_target[row]) < MIN_MINOR_HAPLOTYPES:
                            reason = "target_tag_low_allele_count"
                        elif not (COMMON_AF_LO <= af_t_index <= COMMON_AF_HI):
                            reason = "target_index_not_common"
                        elif not (COMMON_AF_LO <= af_t_tag <= COMMON_AF_HI):
                            reason = "target_tag_not_common"
                        elif not np.isfinite(target_r2[k]):
                            reason = "target_r2_undefined"
                        se = r2_standard_error(float(target_r2[k]), n_hap_target)
                        pairs[key] = {
                            "index_variant": variant, "tag_variant": tag, "chr": chrom,
                            "index_pos": int(index["pos"]), "tag_pos": int(block.pos[row]),
                            "index_ref": index["ref"], "index_alt": index["alt"],
                            "tag_ref": block.ref[row].decode(), "tag_alt": block.alt[row].decode(),
                            "index_traits": traits_per_index[variant],
                            "source_r2": float(values[k]),
                            "af_source_index": af_index, "af_source_tag": float(block.af[source][row]),
                            "af_target_index": af_t_index, "af_target_tag": af_t_tag,
                            "distance_bp": int(abs(int(block.pos[row]) - int(index["pos"]))),
                            "target_r2": float(target_r2[k]) if np.isfinite(target_r2[k]) else np.nan,
                            "target_r2_se": se,
                            "label": None if reason else int(float(target_r2[k]) >= TARGET_LABEL_R2),
                            "unknown_reason": reason,
                            "threshold_near": bool(np.isfinite(se) and np.isfinite(target_r2[k]) and
                                                   abs(float(target_r2[k]) - TARGET_LABEL_R2) <= 2 * se)}
            del block, z
        frame = pd.DataFrame(list(pairs.values()))
        frame["maf_source_index"] = np.minimum(frame["af_source_index"], 1 - frame["af_source_index"])
        frame["maf_source_tag"] = np.minimum(frame["af_source_tag"], 1 - frame["af_source_tag"])
        frame["maf_target_index"] = np.minimum(frame["af_target_index"], 1 - frame["af_target_index"])
        frame["maf_target_tag"] = np.minimum(frame["af_target_tag"], 1 - frame["af_target_tag"])
        frame["abs_af_difference_source"] = (frame["af_source_index"] - frame["af_source_tag"]).abs()
        frame["abs_af_difference_target"] = (frame["af_target_index"] - frame["af_target_tag"]).abs()
        frame["abs_af_shift_index"] = (frame["af_source_index"] - frame["af_target_index"]).abs()
        frame["abs_af_shift_tag"] = (frame["af_source_tag"] - frame["af_target_tag"]).abs()
        frame["log1p_distance_bp"] = np.log1p(frame["distance_bp"])
        frame["is_transition_index"] = [float((r, a) in TRANSITIONS) for r, a in
                                        zip(frame["index_ref"], frame["index_alt"])]
        frame["is_transition_tag"] = [float((r, a) in TRANSITIONS) for r, a in zip(frame["tag_ref"], frame["tag_alt"])]
        frame["unit_id"] = frame["index_variant"] + "__" + frame["tag_variant"]
        require(frame["unit_id"].is_unique, "duplicate GEN-05 unit id")
        frame.to_csv(tmp, sep="\t", index=False, compression="gzip")
    return _done(work("gen05_rows.tsv.gz"), write)


# ---------------------------------------------------------------------------------------- groups and splits
class Union:
    """Union-find over variant ids; the lexicographically smaller root wins."""

    def __init__(self):
        self.parent = {}

    def add(self, x):
        self.parent.setdefault(x, x)
        return x

    def find(self, x):
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def merge(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        lo, hi = (ra, rb) if ra <= rb else (rb, ra)
        self.parent[hi] = lo
        return lo


def shared_components(gen04: pd.DataFrame, gen05: pd.DataFrame) -> dict:
    """{variant: component root} over both tasks: GEN-05 pair edges, and loci whose +-500 kb windows overlap."""
    union = Union()
    for v in gen04["variant"]:
        union.add(v)
    for a, b in zip(gen05["index_variant"], gen05["tag_variant"]):
        union.merge(a, b)
    anchors = defaultdict(list)
    for v in set(gen04["variant"]) | set(gen05["index_variant"]):
        anchors[v.split(":")[0]].append((int(v.split(":")[1]), v))
    for items in anchors.values():
        items.sort()
        for (p1, v1), (p2, v2) in zip(items, items[1:]):
            if p2 - p1 <= 2 * TAG_WINDOW_BP:
                union.merge(v1, v2)
    return {v: union.find(v) for v in union.parent}


def split_components(components, fractions=(0.60, 0.20, 0.20)) -> dict:
    """Exact 60/20/20 of whole components by hash rank."""
    rank = sorted(sorted(set(map(str, components))),
                  key=lambda g: hashlib.sha256(f"{SPLIT_SALT}|{NAMESPACE}|{g}".encode()).hexdigest())
    n_test, n_dev = round(len(rank) * fractions[2]), round(len(rank) * fractions[1])
    return {key: "test" if i < n_test else "dev" if i < n_test + n_dev else "train" for i, key in enumerate(rank)}


def fit_transform(matrix: np.ndarray, split: np.ndarray, names: list[str]):
    """Median impute and z-score fitted on training rows; indicators for columns with a missing training value."""
    data = np.array(matrix, dtype=float, copy=True)
    train = split == "train"
    keep = np.isfinite(data[train]).any(axis=0)
    require(keep.all(), f"all-train-missing features: {[n for n, k in zip(names, keep) if not k]}")
    median = np.nanmedian(data[train], axis=0)
    missing = ~np.isfinite(data)
    indicator_columns = [i for i in range(data.shape[1]) if missing[train, i].any()]
    data = np.where(missing, median, data)
    mean = data[train].mean(axis=0)
    sd = data[train].std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    out = (data - mean) / sd
    final_names = list(names)
    if indicator_columns:
        out = np.hstack([out, missing[:, indicator_columns].astype(float)])
        final_names += [f"{names[i]}_missing" for i in indicator_columns]
    require(np.isfinite(out).all(), "non-finite transformed features")
    return out, final_names


def task_parts(frame: pd.DataFrame, features: list[str]) -> tuple[dict, list[str]]:
    """The labelled rows of a task, encoded and cut into the three splits."""
    used = frame[frame["label"].notna().to_numpy()].reset_index(drop=True)
    split = used["split"].to_numpy()
    X, names = fit_transform(used[features].to_numpy(dtype=float), split, features)
    y = used["label"].to_numpy().astype(np.int64)
    items, group = used["unit_id"].to_numpy().astype(str), used["group"].to_numpy().astype(str)
    return {s: {"X": X[split == s].astype(np.float32), "y": y[split == s], "items": items[split == s],
                "groups": group[split == s]} for s in ("train", "dev", "test")}, names


def assemble() -> dict:
    """{task: (parts, feature names)} for GEN-04 (the CSA target) and GEN-05, on one shared split."""
    gen04 = read_csv(gen04_rows(), sep="\t", compression="gzip",
                     dtype={"chr": str, "ref": str, "alt": str, "trait": str}, keep_default_na=True)
    gen05 = read_csv(gen05_rows(), sep="\t", compression="gzip", dtype={"chr": str}, keep_default_na=True)
    gen05["unknown_reason"] = gen05["unknown_reason"].fillna("")
    gen04["unknown_reason"] = gen04["unknown_reason"].fillna("")
    component = shared_components(gen04, gen05)
    assignment = split_components(set(component.values()))
    gen04["group"] = [component[v] for v in gen04["variant"]]
    gen04["split"] = [assignment[g] for g in gen04["group"]]
    gen05["group"] = [component[v] for v in gen05["index_variant"]]
    gen05["split"] = [assignment[g] for g in gen05["group"]]
    require(all(component[a] == component[b] for a, b in zip(gen05["index_variant"], gen05["tag_variant"])),
            "GEN-05 pair split across components")
    primary = gen04[gen04["target"] == PRIMARY_TARGET].reset_index(drop=True)
    return {"GEN-04": task_parts(primary, GEN04_FEATURES), "GEN-05": task_parts(gen05, GEN05_FEATURES)}


def prepare_gen04(out: Path) -> dict:
    parts, names = assemble()["GEN-04"]
    return {"unit": "GRCh37 locus component; an item is one (trait, lead variant)"} | write_splits(
        out, parts, names, classes=["not_replicated", "replicated"])


def prepare_gen05(out: Path) -> dict:
    parts, names = assemble()["GEN-05"]
    return {"unit": "GRCh37 locus component; an item is one index-tag pair"} | write_splits(
        out, parts, names, classes=["ld_not_retained", "ld_retained"])


PREPARE = {"GEN-04": prepare_gen04, "GEN-05": prepare_gen05}
