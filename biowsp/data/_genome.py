"""Reference genome and annotation files used by the eCLIP (RNA-03) and methylation-atlas (EPI-03) preparations."""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

from . import fetch, raw

GRCH38 = "GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta"
GRCH38_URL = f"https://www.encodeproject.org/files/GRCh38_no_alt_analysis_set_GCA_000001405.15/@@download/{GRCH38}.gz"
GRCH38_SHA256 = "fb4243ebb014caf27111f24dd62b7ce42160f28581da6f8fcd6cba5977778d02"
GENCODE = "genomes/gencode_v44/gencode.v44.basic.annotation.gtf.gz"
GENCODE_URL = ("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/"
               "gencode.v44.basic.annotation.gtf.gz")
GENCODE_SHA256 = "3e52f82c63f8fd860bf632ccde10441c05751f4c342ad08c0a98e9e2700171a5"
UCSC_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{}.fa.gz"
UCSC_SHA256 = {
    "chr5": "a29cb40486d4fcfcae187594809846df4cd4f10169045965bec987395ad714a2",
    "chr14": "7c41d84d3f9e6f718d2c5201b781716293c1cbaefbf09dcfe9b33d957fe3f23b",
    "chr19": "e56423c5fb8d06fd34f6c9ddd7b7cb40aa97cd73c8f3e5b6a3a41ea4556cd4e8",
    "chr21": "c979ca1e5065c2521a50773473e0d0cc018fd6f3e9bb3aa90493fe7b45d57d1b",
    "chr22": "05f9d97d6fbfd08a44ca45b50837ca2ae9c471f35ba79dffec04d2cb5eaaf695",
    "chrY": "a51b0a5b35dc81cd251e39463800bc988419be62ccc5d8d91b980a4f8685512a",
}


def grch38_fasta() -> Path:
    """ENCODE's GRCh38 no-alt analysis set (the reference ENCODE aligned to), uncompressed and indexed (.fai)."""
    gz = fetch(GRCH38_URL, raw("genomes", "encode_grch38_no_alt", GRCH38 + ".gz"), GRCH38_SHA256)
    fa = gz.with_name(GRCH38)
    if not fa.exists():
        part = fa.with_name(GRCH38 + ".part")
        with gzip.open(gz, "rb") as src, open(part, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 24)
        part.rename(fa)
    if not fa.with_name(GRCH38 + ".fai").exists():
        import pyfaidx

        pyfaidx.Faidx(str(fa))
    return fa


def gencode_gtf() -> Path:
    """GENCODE release 44, basic annotation (GRCh38)."""
    return fetch(GENCODE_URL, raw(GENCODE), GENCODE_SHA256)


def ucsc_chromosome(chrom: str) -> Path:
    """One chromosome of UCSC hg38, unmasked (gzipped FASTA)."""
    return fetch(UCSC_URL.format(chrom), raw("genomes", "ucsc_hg38_chromosomes", f"{chrom}.fa.gz"), UCSC_SHA256[chrom])
