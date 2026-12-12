import numpy as np

# Hand-set linear model on log10 relative abundances (x = log10(a + 1e-5), -5 = absent).
# Each species contributes w * (x - ref): for rare markers ref = -5 (absent contributes 0),
# for common commensals ref is a rough typical log10 abundance in a healthy gut.
# Weights come from the consistent CRC signatures of the multi-cohort shotgun meta-analyses
# (Wirbel et al. 2019, Thomas et al. 2019, Yachida et al. 2019, Zeller 2014, Feng 2015, Yu 2017).

# CRC-enriched species (mostly oral-type anaerobes forming a co-occurring "oral pathobiont" cluster)
POS = {
    # core, replicated in nearly every cohort
    "Parvimonas_micra": 1.0,
    "Fusobacterium_nucleatum": 1.0,
    "Peptostreptococcus_stomatis": 1.0,
    "Gemella_morbillorum": 0.8,
    "Porphyromonas_asaccharolytica": 0.8,
    "Dialister_pneumosintes": 0.6,
    "Prevotella_intermedia": 0.6,
    "Solobacterium_moorei": 0.5,
    "Peptostreptococcus_anaerobius": 0.5,
    "Porphyromonas_somerae": 0.5,
    "Porphyromonas_uenonis": 0.4,
    "Clostridium_symbiosum": 0.5,
    "Fusobacterium_hwasookii": 0.4,
    "Parvimonas_sp_KA00067": 0.3,
    "Parvimonas_sp_oral_taxon_110": 0.3,
    "Parvimonas_sp_oral_taxon_393": 0.3,
    "Hungatella_hathewayi": 0.3,
    "Bacteroides_fragilis": 0.3,
    "Porphyromonas_endodontalis": 0.3,
    "Porphyromonas_gingivalis": 0.2,
    "Filifactor_alocis": 0.3,
    "Atopobium_parvulum": 0.3,
    "Streptococcus_anginosus_group": 0.25,
    "Gemella_haemolysans": 0.15,
    "Gemella_sanguinis": 0.1,
    "Prevotella_nigrescens": 0.2,
    "Eikenella_corrodens": 0.2,
    "Campylobacter_showae": 0.2,
    "Campylobacter_rectus": 0.2,
    "Campylobacter_concisus": 0.1,
    "Campylobacter_gracilis": 0.1,
    "Campylobacter_ureolyticus": 0.15,
    "Actinomyces_odontolyticus": 0.15,
    "Mogibacterium_timidum": 0.15,
    "Pyramidobacter_piscolens": 0.15,
    "Slackia_exigua": 0.15,
    "Peptostreptococcus_sp_MV1": 0.2,
    # Fusobacterium others (weaker, often gut-resident)
    "Fusobacterium_periodonticum": 0.15,
    "Fusobacterium_necrophorum": 0.2,
    "Fusobacterium_gonidiaformans": 0.15,
    "Fusobacterium_ulcerans": 0.1,
    "Fusobacterium_varium": 0.1,
    "Fusobacterium_sp_oral_taxon_370": 0.15,
    # Peptoniphilaceae
    "Anaerococcus_vaginalis": 0.2,
    "Anaerococcus_hydrogenalis": 0.1,
    "Peptoniphilus_harei": 0.15,
    "Peptoniphilus_asaccharolyticus": 0.15,
    "Peptoniphilus_coxii": 0.1,
    "Peptoniphilus_duerdenii": 0.1,
    "Peptoniphilus_lacrimalis": 0.1,
    "Peptoniphilus_grossensis": 0.1,
    # weaker gut-resident shifts
    "Clostridium_bolteae": 0.08,
    "Clostridium_clostridioforme": 0.05,
    "Clostridium_citroniae": 0.05,
    "Alistipes_finegoldii": 0.05,
    "Alistipes_indistinctus": 0.05,
    "Methanobrevibacter_smithii": 0.05,
    "Escherichia_coli": 0.08,
    "Bilophila_wadsworthia": 0.08,
    "Desulfovibrio_fairfieldensis": 0.05,
    "Akkermansia_muciniphila": 0.03,
    "Enterococcus_faecalis": 0.05,
    "Lactococcus_lactis": 0.0,
}

# CRC-depleted species: (weight, reference log10 abundance)
NEG = {
    "Gordonibacter_pamelaeae": (-0.2, -5.0),
    "Bifidobacterium_catenulatum": (-0.15, -5.0),
    "Streptococcus_thermophilus": (-0.2, -5.0),
    "Clostridium_butyricum": (-0.15, -5.0),
    "Eubacterium_ventriosum": (-0.12, -5.0),
    "Lachnospira_pectinoschiza": (-0.08, -5.0),
    "Butyrivibrio_crossotus": (-0.06, -5.0),
    "Eubacterium_eligens": (-0.08, -2.5),
    "Roseburia_intestinalis": (-0.06, -2.5),
    "Roseburia_inulinivorans": (-0.06, -3.0),
    "Roseburia_hominis": (-0.04, -3.0),
    "Faecalibacterium_prausnitzii": (-0.06, -1.5),
    "Anaerostipes_hadrus": (-0.04, -2.5),
    "Coprococcus_comes": (-0.04, -3.0),
    "Coprococcus_eutactus": (-0.04, -3.5),
    "Coprococcus_catus": (-0.03, -3.5),
    "Ruminococcus_lactaris": (-0.03, -4.0),
    "Clostridium_sp_CAG_253": (-0.03, -5.0),
}


def build(features, classes):
    nf = len(features)
    idx = {f.split("|")[-1].replace("s__", ""): i for i, f in enumerate(features)}
    w = np.zeros(nf)
    offset = 0.0
    for name, wt in POS.items():
        if name in idx:
            w[idx[name]] += wt
            offset -= wt * (-5.0)
    for name, (wt, ref) in NEG.items():
        if name in idx:
            w[idx[name]] += wt
            offset -= wt * ref
    # threshold: need roughly one core marker well above ~1e-4 (or several weaker) to be called CRC
    bias = offset - 1.5
    ci = classes.index("CRC")
    W0 = np.zeros((2, nf))
    W0[ci] = w
    b = np.zeros(2)
    b[ci] = bias
    return {"W0": W0, "b": b}
