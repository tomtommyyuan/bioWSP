import numpy as np

# Hand-set log-abundance weights (positive = CRC, negative = control), based on published
# cross-cohort CRC metagenomic signatures (Wirbel 2019, Thomas 2019, Zeller 2014, Yu 2017, ...).
CRC_UP = {
    # core oral-pathobiont CRC cluster
    "Fusobacterium_nucleatum": 1.0,
    "Parvimonas_micra": 1.0,
    "Parvimonas_sp_KA00067": 0.5,
    "Parvimonas_sp_oral_taxon_110": 0.3,
    "Parvimonas_sp_oral_taxon_393": 0.3,
    "Peptostreptococcus_stomatis": 0.8,
    "Peptostreptococcus_anaerobius": 0.6,
    "Gemella_morbillorum": 0.7,
    "Porphyromonas_asaccharolytica": 0.8,
    "Porphyromonas_somerae": 0.4,
    "Porphyromonas_uenonis": 0.4,
    "Porphyromonas_endodontalis": 0.3,
    "Prevotella_intermedia": 0.6,
    "Prevotella_nigrescens": 0.3,
    "Dialister_pneumosintes": 0.6,
    "Solobacterium_moorei": 0.5,
    "Filifactor_alocis": 0.3,
    "Fusobacterium_hwasookii": 0.3,
    "Fusobacterium_periodonticum": 0.15,
    "Fusobacterium_gonidiaformans": 0.3,
    "Fusobacterium_necrophorum": 0.2,
    "Fusobacterium_sp_oral_taxon_370": 0.3,
    "Campylobacter_showae": 0.2,
    "Campylobacter_rectus": 0.2,
    "Eikenella_corrodens": 0.15,
    "Streptococcus_anginosus_group": 0.25,
    "Selenomonas_sputigena": 0.15,
    "Anaerococcus_vaginalis": 0.3,
    "Anaerococcus_tetradius": 0.15,
    "Peptoniphilus_harei": 0.2,
    "Peptoniphilus_asaccharolyticus": 0.2,
    "Peptoniphilus_lacrimalis": 0.1,
    "Lachnoanaerobaculum_umeaense": 0.1,
    # gut-resident CRC-associated
    "Clostridium_symbiosum": 0.6,
    "Hungatella_hathewayi": 0.3,
    "Bacteroides_fragilis": 0.3,
    "Alistipes_finegoldii": 0.2,
    "Escherichia_coli": 0.15,
    "Bilophila_wadsworthia": 0.15,
    "Desulfovibrio_desulfuricans": 0.1,
    "Clostridium_clostridioforme": 0.1,
    "Clostridium_bolteae": 0.1,
    "Ruminococcus_torques": 0.1,
    "Akkermansia_muciniphila": 0.1,
    "Eisenbergiella_tayi": 0.1,
    "Methanobrevibacter_smithii": 0.08,
}

CTRL_UP = {
    "Streptococcus_thermophilus": 0.4,
    "Gordonibacter_pamelaeae": 0.3,
    "Bifidobacterium_catenulatum": 0.2,
    "Bifidobacterium_longum": 0.15,
    "Bifidobacterium_adolescentis": 0.1,
    "Faecalibacterium_prausnitzii": 0.2,
    "Eubacterium_rectale": 0.2,
    "Roseburia_intestinalis": 0.15,
    "Roseburia_hominis": 0.1,
    "Roseburia_inulinivorans": 0.1,
    "Eubacterium_eligens": 0.2,
    "Eubacterium_ventriosum": 0.15,
    "Lachnospira_pectinoschiza": 0.15,
    "Coprococcus_comes": 0.1,
    "Coprococcus_catus": 0.1,
    "Coprococcus_eutactus": 0.1,
    "Butyrivibrio_crossotus": 0.1,
    "Anaerostipes_hadrus": 0.1,
    "Ruminococcus_lactaris": 0.1,
    "Fusicatenibacter_saccharivorans": 0.1,
    "Dorea_longicatena": 0.05,
}


def build(features, classes):
    idx = {f.split("|")[-1].replace("s__", "", 1): i for i, f in enumerate(features)}
    d = len(features)
    w = np.zeros(d)
    for name, v in CRC_UP.items():
        if name in idx:
            w[idx[name]] += v
    for name, v in CTRL_UP.items():
        if name in idx:
            w[idx[name]] -= v
    W0 = np.zeros((2, d))
    W0[1] = w / 2
    W0[0] = -w / 2
    # Threshold: score of a hand-built "typical control" profile (commensals at typical
    # log-abundances, oral pathobionts absent), plus a margin.
    typical = {
        "Faecalibacterium_prausnitzii": -1.2, "Eubacterium_rectale": -1.5, "Roseburia_intestinalis": -2.3,
        "Roseburia_hominis": -2.5, "Roseburia_inulinivorans": -2.6, "Eubacterium_eligens": -2.0,
        "Eubacterium_ventriosum": -2.8, "Lachnospira_pectinoschiza": -2.8, "Coprococcus_comes": -2.6,
        "Coprococcus_catus": -2.8, "Coprococcus_eutactus": -2.8, "Butyrivibrio_crossotus": -3.5,
        "Anaerostipes_hadrus": -2.3, "Ruminococcus_lactaris": -3.0, "Fusicatenibacter_saccharivorans": -2.3,
        "Dorea_longicatena": -2.2, "Bifidobacterium_longum": -2.0, "Bifidobacterium_adolescentis": -2.0,
        "Bifidobacterium_catenulatum": -3.5, "Streptococcus_thermophilus": -3.5, "Gordonibacter_pamelaeae": -4.0,
        "Bacteroides_fragilis": -2.8, "Escherichia_coli": -2.8, "Bilophila_wadsworthia": -3.0,
        "Alistipes_finegoldii": -2.8, "Akkermansia_muciniphila": -3.5, "Methanobrevibacter_smithii": -3.5,
        "Ruminococcus_torques": -2.5, "Clostridium_bolteae": -3.5, "Clostridium_clostridioforme": -4.0,
        "Hungatella_hathewayi": -4.0, "Eisenbergiella_tayi": -4.0, "Clostridium_symbiosum": -4.0,
    }
    x_ref = np.full(d, -5.0)
    for name, v in typical.items():
        if name in idx:
            x_ref[idx[name]] = v
    s_ref = float(w @ x_ref) + 1.0
    b = np.array([s_ref / 2, -s_ref / 2])

    # Hidden layer: saturating presence indicators for the core oral CRC cluster,
    # p = relu(x+5) - relu(x+4) = clip(x+5, 0, 1) (1 once abundance >= ~1e-4).
    # Detection of these species at all, even at low abundance, is the key CRC signal.
    core = {"Fusobacterium_nucleatum": 0.5, "Parvimonas_micra": 0.5, "Peptostreptococcus_stomatis": 0.4,
            "Gemella_morbillorum": 0.4, "Porphyromonas_asaccharolytica": 0.4, "Dialister_pneumosintes": 0.3,
            "Prevotella_intermedia": 0.3, "Solobacterium_moorei": 0.3}
    core = {k: v for k, v in core.items() if k in idx}
    H = 2 * len(core)
    W1 = np.zeros((H, d)); b1 = np.zeros(H); W2 = np.zeros((2, H))
    for j, (name, v) in enumerate(core.items()):
        i = idx[name]
        W1[2 * j, i] = 1.0; b1[2 * j] = 5.0
        W1[2 * j + 1, i] = 1.0; b1[2 * j + 1] = 4.0
        W2[1, 2 * j] = v / 2; W2[0, 2 * j] = -v / 2
        W2[1, 2 * j + 1] = -v / 2; W2[0, 2 * j + 1] = v / 2
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
