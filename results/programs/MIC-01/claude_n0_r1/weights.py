import numpy as np

# Weights per log10 unit of relative abundance (x = log10(a + 1e-5); absent = -5).
# The score is  sum_i w_i * (x_i + 5) + OFFSET, so an undetected species contributes 0
# and a detected one contributes w_i times its log10 height above the detection floor.

# CRC-enriched species reproducibly found across shotgun meta-analyses
# (Wirbel et al. 2019, Thomas et al. 2019, Zeller 2014, Feng 2015, Yu 2017, Yachida 2019):
# mostly oral-type anaerobic pathobionts forming the "CRC core" consortium.
POS = {
    # core consortium (strongest, most reproducible)
    "Fusobacterium_nucleatum": 1.0,
    "Parvimonas_micra": 1.0,
    "Peptostreptococcus_stomatis": 0.9,
    "Gemella_morbillorum": 0.8,
    "Porphyromonas_asaccharolytica": 0.8,
    "Dialister_pneumosintes": 0.7,
    "Solobacterium_moorei": 0.6,
    "Prevotella_intermedia": 0.6,
    "Peptostreptococcus_anaerobius": 0.6,
    "Clostridium_symbiosum": 0.6,
    "Porphyromonas_uenonis": 0.5,
    "Hungatella_hathewayi": 0.5,
    "Fusobacterium_hwasookii": 0.4,
    "Fusobacterium_periodonticum": 0.3,
    "Parvimonas_sp_KA00067": 0.4,
    "Parvimonas_sp_oral_taxon_110": 0.3,
    "Parvimonas_sp_oral_taxon_393": 0.3,
    "Porphyromonas_somerae": 0.4,
    "Porphyromonas_endodontalis": 0.4,
    "Porphyromonas_gingivalis": 0.3,
    "Anaerococcus_vaginalis": 0.3,
    "Peptoniphilus_harei": 0.2,
    "Peptoniphilus_lacrimalis": 0.2,
    "Peptoniphilus_asaccharolyticus": 0.2,
    "Eikenella_corrodens": 0.3,
    "Prevotella_nigrescens": 0.3,
    "Filifactor_alocis": 0.3,
    "Campylobacter_showae": 0.3,
    "Campylobacter_rectus": 0.3,
    "Campylobacter_concisus": 0.15,
    "Campylobacter_gracilis": 0.2,
    "Campylobacter_ureolyticus": 0.2,
    "Treponema_denticola": 0.2,
    "Selenomonas_sputigena": 0.15,
    "Gemella_haemolysans": 0.15,
    "Gemella_sanguinis": 0.15,
    "Gemella_bergeri": 0.15,
    "Streptococcus_anginosus_group": 0.3,
    "Streptococcus_gallolyticus": 0.15,
    "Fusobacterium_gonidiaformans": 0.2,
    "Fusobacterium_necrophorum": 0.2,
    "Fusobacterium_ulcerans": 0.1,
    "Fusobacterium_varium": 0.1,
    "Bacteroides_fragilis": 0.3,
    "Alloprevotella_tannerae": 0.15,
    "Mogibacterium_timidum": 0.15,
    "Olsenella_uli": 0.1,
    "Slackia_exigua": 0.15,
    "Pyramidobacter_piscolens": 0.15,
    "Actinomyces_odontolyticus": 0.1,
    # weaker, gut-resident signals (bile-acid / sulfide / mucin-associated)
    "Clostridium_clostridioforme": 0.15,
    "Clostridium_bolteae": 0.1,
    "Bilophila_wadsworthia": 0.15,
    "Escherichia_coli": 0.1,
    "Akkermansia_muciniphila": 0.08,
    "Methanobrevibacter_smithii": 0.08,
    "Alistipes_finegoldii": 0.08,
    "Eisenbergiella_tayi": 0.08,
    "Ruminococcus_torques": 0.05,
    "Clostridium_scindens": 0.05,
}

# Control-enriched (depleted in CRC): dairy/probiotic-type lactic bacteria and
# fibre-fermenting butyrate producers.
NEG = {
    "Streptococcus_thermophilus": -0.35,
    "Gordonibacter_pamelaeae": -0.3,
    "Bifidobacterium_catenulatum": -0.25,
    "Clostridium_butyricum": -0.25,
    "Bifidobacterium_longum": -0.08,
    "Bifidobacterium_adolescentis": -0.08,
    "Eubacterium_eligens": -0.12,
    "Eubacterium_ventriosum": -0.15,
    "Eubacterium_rectale": -0.12,
    "Roseburia_intestinalis": -0.08,
    "Roseburia_inulinivorans": -0.1,
    "Faecalibacterium_prausnitzii": -0.08,
    "Coprococcus_catus": -0.08,
    "Coprococcus_comes": -0.08,
    "Lachnospira_pectinoschiza": -0.08,
    "Butyrivibrio_crossotus": -0.08,
    "Anaerostipes_hadrus": -0.05,
    "Lactobacillus_delbrueckii": -0.1,
    "Lactococcus_lactis": -0.08,
}

OFFSET = -1.0


def weight_table():
    t = dict(POS)
    t.update(NEG)
    return t


def build(features, classes):
    nf = len(features)
    idx = {f.split("|")[-1].replace("s__", ""): i for i, f in enumerate(features)}
    w = np.zeros(nf)
    const = OFFSET
    for name, wt in weight_table().items():
        i = idx.get(name)
        if i is None:
            continue
        w[i] += wt
        const += 5.0 * wt  # shift so absent species (x=-5) contribute 0
    W0 = np.zeros((2, nf))
    W0[1] = w / 2.0
    W0[0] = -w / 2.0
    b = np.array([-const / 2.0, const / 2.0])
    pos_c = classes.index("CRC")
    if pos_c != 1:
        W0 = W0[::-1].copy()
        b = b[::-1].copy()
    return {"W0": W0, "b": b}
