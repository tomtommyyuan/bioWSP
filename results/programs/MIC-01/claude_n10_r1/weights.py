import numpy as np

# Per-species weights on log10 relative abundance (positive = CRC-enriched).
# Based on published cross-cohort CRC meta-analyses (Wirbel et al. 2019, Thomas et al. 2019,
# Yachida et al. 2019, Zeller 2014, Feng 2015, Yu 2017): an oral-pathobiont consortium is the
# most reproducible CRC signal; butyrate producers and some dairy/commensal taxa are depleted.
ENRICHED = {
    # core consortium
    "Fusobacterium_nucleatum": 1.0,
    "Parvimonas_micra": 1.0,
    "Peptostreptococcus_stomatis": 1.0,
    "Gemella_morbillorum": 0.9,
    "Porphyromonas_asaccharolytica": 0.9,
    "Solobacterium_moorei": 0.8,
    "Dialister_pneumosintes": 0.7,
    "Peptostreptococcus_anaerobius": 0.6,
    "Parvimonas_sp_KA00067": 0.5,
    "Parvimonas_sp_oral_taxon_110": 0.4,
    "Parvimonas_sp_oral_taxon_393": 0.4,
    "Porphyromonas_somerae": 0.5,
    "Porphyromonas_uenonis": 0.4,
    "Porphyromonas_endodontalis": 0.3,
    "Prevotella_intermedia": 0.6,
    "Prevotella_nigrescens": 0.3,
    "Fusobacterium_hwasookii": 0.4,
    "Fusobacterium_periodonticum": 0.2,
    "Fusobacterium_sp_oral_taxon_370": 0.3,
    "Fusobacterium_necrophorum": 0.2,
    "Filifactor_alocis": 0.5,
    "Eubacterium_nodatum": 0.3,
    "Eubacterium_sulci": 0.2,
    "Eubacterium_brachy": 0.2,
    "Eubacterium_infirmum": 0.2,
    "Mogibacterium_diversum": 0.2,
    "Mogibacterium_timidum": 0.2,
    "Gemella_haemolysans": 0.15,
    "Gemella_sanguinis": 0.15,
    "Gemella_asaccharolytica": 0.2,
    "Anaerococcus_vaginalis": 0.4,
    "Anaerococcus_tetradius": 0.2,
    "Anaerococcus_prevotii": 0.2,
    "Peptoniphilus_harei": 0.25,
    "Peptoniphilus_asaccharolyticus": 0.2,
    "Peptoniphilus_coxii": 0.2,
    "Peptoniphilus_duerdenii": 0.2,
    "Selenomonas_sputigena": 0.25,
    "Campylobacter_rectus": 0.3,
    "Campylobacter_showae": 0.3,
    "Campylobacter_concisus": 0.2,
    "Campylobacter_ureolyticus": 0.2,
    "Treponema_denticola": 0.2,
    "Eikenella_corrodens": 0.2,
    "Streptococcus_anginosus_group": 0.3,
    "Atopobium_parvulum": 0.3,
    "Actinomyces_odontolyticus": 0.15,
    "Slackia_exigua": 0.2,
    # gut taxa enriched in CRC across cohorts
    "Clostridium_symbiosum": 0.5,
    "Hungatella_hathewayi": 0.3,
    "Bacteroides_fragilis": 0.3,
    "Alistipes_finegoldii": 0.2,
    "Clostridium_clostridioforme": 0.15,
    "Clostridium_bolteae": 0.1,
    "Flavonifractor_plautii": 0.15,
    "Escherichia_coli": 0.1,
    "Bilophila_wadsworthia": 0.1,
    "Ruminococcus_torques": 0.05,
    "Akkermansia_muciniphila": 0.05,
    "Fusobacterium_varium": 0.1,
    "Fusobacterium_ulcerans": 0.1,
}

DEPLETED = {
    "Gordonibacter_pamelaeae": 0.3,
    "Streptococcus_thermophilus": 0.3,
    "Clostridium_butyricum": 0.2,
    "Bifidobacterium_catenulatum": 0.2,
    "Eubacterium_ventriosum": 0.2,
    "Roseburia_intestinalis": 0.15,
    "Faecalibacterium_prausnitzii": 0.15,
    "Eubacterium_eligens": 0.15,
    "Lachnospira_pectinoschiza": 0.15,
    "Coprococcus_eutactus": 0.1,
    "Coprococcus_catus": 0.1,
    "Anaerostipes_hadrus": 0.1,
    "Butyrivibrio_crossotus": 0.1,
    "Ruminococcus_bromii": 0.1,
    "Eubacterium_rectale": 0.1,
    "Roseburia_inulinivorans": 0.1,
    "Bifidobacterium_longum": 0.05,
    "Eubacterium_hallii": 0.05,
}

DEPLETED_SCALE = 1.0
OFFSET = 1.0  # shifts the decision threshold only

# Presence bonus (detected at all vs. not) for the core oral consortium: these species are
# usually absent from control stool, so mere detection carries information beyond log-abundance.
PRESENCE = {
    "Fusobacterium_nucleatum": 0.5,
    "Parvimonas_micra": 0.5,
    "Peptostreptococcus_stomatis": 0.5,
    "Gemella_morbillorum": 0.5,
    "Porphyromonas_asaccharolytica": 0.4,
    "Solobacterium_moorei": 0.3,
    "Dialister_pneumosintes": 0.4,
    "Peptostreptococcus_anaerobius": 0.3,
    "Prevotella_intermedia": 0.3,
    "Porphyromonas_somerae": 0.3,
    "Filifactor_alocis": 0.3,
    "Clostridium_symbiosum": 0.2,
}
RAMP = 0.03  # presence = clip((x + 5) / RAMP, 0, 1), built from two ReLUs


def weight_map():
    w = dict(ENRICHED)
    for k, v in DEPLETED.items():
        w[k] = -v * DEPLETED_SCALE
    return w


def build(features, classes):
    idx = {f.split("|")[-1].replace("s__", "", 1): i for i, f in enumerate(features)}
    D = len(features)
    v = np.zeros(D)
    for name, wt in weight_map().items():
        if name in idx:
            v[idx[name]] = wt
    # score = sum w * (x + 5) + c ; absent species contribute 0
    c = float(np.sum(v * 5.0)) - OFFSET
    ci = classes.index("CRC")
    W0 = np.zeros((2, D))
    W0[ci] = v
    b = np.zeros(2)
    b[ci] = c
    out = {"W0": W0, "b": b}
    pres = [(idx[k], w) for k, w in PRESENCE.items() if k in idx]
    if pres:
        H = 2 * len(pres)
        W1 = np.zeros((H, D))
        b1 = np.zeros(H)
        W2 = np.zeros((2, H))
        for j, (i, w) in enumerate(pres):
            # relu(x+5) - relu(x+5-RAMP), scaled by 1/RAMP -> 0 if absent, 1 if detected
            W1[2 * j, i] = 1.0
            b1[2 * j] = 5.0
            W1[2 * j + 1, i] = 1.0
            b1[2 * j + 1] = 5.0 - RAMP
            W2[ci, 2 * j] = w / RAMP
            W2[ci, 2 * j + 1] = -w / RAMP
        out.update({"W1": W1, "b1": b1, "W2": W2})
    return out
