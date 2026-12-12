import numpy as np

# Hand-set log-abundance weights for CRC vs control (stool shotgun metagenomics).
# Each weight multiplies (x + 5) = log10(abundance + 1e-5) + 5, i.e. 0 when the species is absent
# and ~1-4 when present. Positive -> CRC, negative -> control.
# Sources of the prior knowledge: cross-cohort meta-analyses of CRC metagenomes
# (Wirbel et al. 2019, Thomas et al. 2019, Dai et al. 2018, Yachida et al. 2019, Zeller 2014, Feng 2015, Yu 2017).

CRC_UP = {
    # Core oral-pathobiont CRC signature (most consistent across cohorts)
    "Fusobacterium_nucleatum": 1.0,
    "Parvimonas_micra": 1.0,
    "Peptostreptococcus_stomatis": 0.8,
    "Gemella_morbillorum": 0.8,
    "Porphyromonas_asaccharolytica": 0.8,
    "Peptostreptococcus_anaerobius": 0.5,
    "Dialister_pneumosintes": 0.6,
    "Prevotella_intermedia": 0.6,
    "Solobacterium_moorei": 0.5,
    "Porphyromonas_uenonis": 0.5,
    "Porphyromonas_somerae": 0.4,
    "Porphyromonas_endodontalis": 0.3,
    "Parvimonas_sp_KA00067": 0.4,
    "Parvimonas_sp_oral_taxon_110": 0.4,
    "Parvimonas_sp_oral_taxon_393": 0.4,
    "Peptostreptococcus_sp_MV1": 0.3,
    "Fusobacterium_hwasookii": 0.4,
    "Fusobacterium_periodonticum": 0.3,
    "Fusobacterium_sp_oral_taxon_370": 0.3,
    "Fusobacterium_necrophorum": 0.2,
    "Fusobacterium_gonidiaformans": 0.2,
    "Fusobacterium_ulcerans": 0.1,
    "Fusobacterium_varium": 0.1,
    "Filifactor_alocis": 0.3,
    "Peptoanaerobacter_stomatis": 0.3,
    "Eubacterium_yurii": 0.2,
    "Anaerococcus_vaginalis": 0.3,
    "Anaerococcus_tetradius": 0.2,
    "Anaerococcus_obesiensis": 0.2,
    "Campylobacter_rectus": 0.3,
    "Campylobacter_showae": 0.3,
    "Campylobacter_concisus": 0.2,
    "Campylobacter_gracilis": 0.2,
    "Campylobacter_ureolyticus": 0.2,
    "Alloprevotella_tannerae": 0.2,
    "Eikenella_corrodens": 0.2,
    "Selenomonas_sputigena": 0.2,
    "Streptococcus_anginosus_group": 0.2,
    "Slackia_exigua": 0.2,
    "Atopobium_parvulum": 0.15,
    "Actinomyces_odontolyticus": 0.1,
    "Gemella_haemolysans": 0.1,
    "Gemella_sanguinis": 0.1,
    "Leptotrichia_buccalis": 0.1,
    "Mogibacterium_timidum": 0.1,
    # Gut-resident taxa enriched in CRC
    "Clostridium_symbiosum": 0.6,
    "Hungatella_hathewayi": 0.4,
    "Bacteroides_fragilis": 0.3,
    "Escherichia_coli": 0.15,
    "Clostridium_bolteae": 0.1,
    "Clostridium_clostridioforme": 0.1,
    "Clostridium_hylemonae": 0.1,
    "Bilophila_wadsworthia": 0.15,
    "Ruminococcus_torques": 0.1,
    "Akkermansia_muciniphila": 0.1,
    "Methanobrevibacter_smithii": 0.1,
    "Enterococcus_faecalis": 0.1,
    "Eggerthella_lenta": 0.1,
    "Alistipes_finegoldii": 0.05,
    "Desulfovibrio_desulfuricans": 0.05,
}

CONTROL_UP = {
    "Streptococcus_thermophilus": 0.3,
    "Gordonibacter_pamelaeae": 0.2,
    "Clostridium_butyricum": 0.2,
    "Bifidobacterium_catenulatum": 0.15,
    "Eubacterium_eligens": 0.15,
    "Eubacterium_ventriosum": 0.15,
    "Lachnospira_pectinoschiza": 0.15,
    "Roseburia_intestinalis": 0.1,
    "Roseburia_inulinivorans": 0.1,
    "Roseburia_hominis": 0.05,
    "Faecalibacterium_prausnitzii": 0.1,
    "Eubacterium_rectale": 0.1,
    "Coprococcus_catus": 0.1,
    "Coprococcus_comes": 0.1,
    "Coprococcus_eutactus": 0.1,
    "Butyrivibrio_crossotus": 0.1,
    "Anaerostipes_hadrus": 0.05,
}

# Offset so that score > 0 roughly splits a balanced case/control set (hand estimate, see FINAL.md).
THRESHOLD = 0.6


def build(features, classes):
    nF = len(features)
    idx = {f.split("|")[-1].replace("s__", ""): i for i, f in enumerate(features)}
    w = np.zeros(nF, dtype=np.float64)
    for name, v in CRC_UP.items():
        if name in idx:
            w[idx[name]] += v
    for name, v in CONTROL_UP.items():
        if name in idx:
            w[idx[name]] -= v
    # score = sum_i w_i * (x_i + 5) - THRESHOLD
    c = 5.0 * w.sum() - THRESHOLD
    ci, ki = classes.index("CRC"), classes.index("control")
    W0 = np.zeros((2, nF))
    b = np.zeros(2)
    W0[ci] = w / 2.0
    W0[ki] = -w / 2.0
    b[ci] = c / 2.0
    b[ki] = -c / 2.0
    return {"W0": W0, "b": b}
