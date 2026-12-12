import numpy as np

# Hand-set linear model on log10 relative abundances (absent = -5).
# Weights come from published CRC stool-metagenome meta-analyses (Wirbel et al. 2019,
# Thomas et al. 2019, Zeller 2014, Feng 2015, Yu 2017, Yachida 2019): a core of
# oral/anaerobic pathobionts is consistently enriched in CRC; some butyrate producers and
# dairy/probiotic-associated species are mildly depleted.

ENRICHED = {
    # core, most reproducible markers
    "Fusobacterium_nucleatum": 1.0,
    "Parvimonas_micra": 1.0,
    "Peptostreptococcus_stomatis": 1.0,
    "Gemella_morbillorum": 0.8,
    "Porphyromonas_asaccharolytica": 0.8,
    "Dialister_pneumosintes": 0.7,
    "Solobacterium_moorei": 0.6,
    "Peptostreptococcus_anaerobius": 0.6,
    "Prevotella_intermedia": 0.6,
    "Porphyromonas_uenonis": 0.5,
    "Porphyromonas_somerae": 0.4,
    "Clostridium_symbiosum": 0.5,
    "Hungatella_hathewayi": 0.3,
    "Bacteroides_fragilis": 0.3,
    "Anaerococcus_vaginalis": 0.4,
    "Anaerococcus_obesiensis": 0.4,
    "Peptoniphilus_harei": 0.3,
    "Peptoniphilus_sp_HMSC062D09": 0.3,
    "Parvimonas_sp_KA00067": 0.4,
    "Parvimonas_sp_oral_taxon_110": 0.4,
    "Parvimonas_sp_oral_taxon_393": 0.4,
    "Fusobacterium_hwasookii": 0.4,
    "Fusobacterium_periodonticum": 0.2,
    "Fusobacterium_sp_oral_taxon_370": 0.3,
    "Prevotella_nigrescens": 0.3,
    "Filifactor_alocis": 0.4,
    "Streptococcus_anginosus_group": 0.3,
    "Campylobacter_ureolyticus": 0.2,
    "Campylobacter_rectus": 0.2,
    "Campylobacter_showae": 0.2,
    "Mogibacterium_timidum": 0.2,
    "Atopobium_parvulum": 0.2,
    "Actinomyces_odontolyticus": 0.1,
    "Eubacterium_nodatum": 0.2,
    "Eubacterium_infirmum": 0.2,
    "Alistipes_finegoldii": 0.25,
    "Alistipes_indistinctus": 0.1,
    "Eisenbergiella_tayi": 0.25,
    "Pyramidobacter_piscolens": 0.3,
    "Clostridium_clostridioforme": 0.15,
    "Clostridium_bolteae": 0.1,
    "Escherichia_coli": 0.15,
    "Akkermansia_muciniphila": 0.1,
    "Methanobrevibacter_smithii": 0.1,
    "Bilophila_wadsworthia": 0.15,
    "Desulfovibrio_desulfuricans": 0.1,
    "Odoribacter_splanchnicus": 0.05,
    "Bacteroides_massiliensis": 0.05,
    "Ruminococcus_torques": 0.05,
    "Gemella_haemolysans": 0.1,
}

DEPLETED = {
    "Clostridium_butyricum": 0.4,
    "Streptococcus_thermophilus": 0.4,
    "Gordonibacter_pamelaeae": 0.3,
    "Bifidobacterium_catenulatum": 0.15,
    "Bifidobacterium_longum": 0.1,
    "Roseburia_intestinalis": 0.15,
    "Roseburia_inulinivorans": 0.1,
    "Roseburia_hominis": 0.1,
    "Roseburia_faecis": 0.1,
    "Eubacterium_rectale": 0.15,
    "Eubacterium_ventriosum": 0.2,
    "Eubacterium_eligens": 0.1,
    "Faecalibacterium_prausnitzii": 0.1,
    "Lachnospira_pectinoschiza": 0.15,
    "Coprococcus_comes": 0.05,
    "Coprococcus_catus": 0.1,
    "Butyrivibrio_crossotus": 0.1,
    "Lactococcus_lactis": 0.1,
    "Streptococcus_salivarius": 0.05,
}

# genera of oral / anaerobic pathobionts: small default weight for any other species in them
ORAL_GENERA = {
    "g__Fusobacterium": 0.1, "g__Parvimonas": 0.2, "g__Peptostreptococcus": 0.2,
    "g__Porphyromonas": 0.1, "g__Gemella": 0.1, "g__Peptoniphilus": 0.1,
    "g__Anaerococcus": 0.1, "g__Campylobacter": 0.05,
}


DEPLETED_SCALE = 1.0


def build(features, classes):
    n = len(features)
    w = np.zeros(n)
    sp = [f.split("|")[-1].replace("s__", "") for f in features]
    for i, f in enumerate(features):
        for g, v in ORAL_GENERA.items():
            if ("|" + g + "|") in f:
                w[i] = v
    idx = {s: i for i, s in enumerate(sp)}
    for s, v in ENRICHED.items():
        if s in idx:
            w[idx[s]] = v
    for s, v in DEPLETED.items():
        if s in idx:
            w[idx[s]] = -v * DEPLETED_SCALE
    # score = sum w_i (x_i + 5) + c0 = w.x + c, with c = 5*sum(w) + c0.
    # A typical control (common depleted commensals present, few oral markers) scores
    # roughly -1 on sum w_i (x_i + 5); c0 = 0 puts the threshold just above that.
    c0 = 0.0
    c = 5.0 * float(np.sum(w)) + c0
    W0 = np.zeros((len(classes), n))
    W0[1] = w / 2
    W0[0] = -w / 2
    b = np.array([-c / 2, c / 2])
    return {"W0": W0, "b": b}
