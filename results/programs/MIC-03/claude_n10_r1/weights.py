"""Hand-written body-site classifier (stool / oral / skin / vagina / nasal).

Every class logit is a weighted sum of p_s = x_s + 5 (0 when a species is absent, up to 5 when it is the whole
sample) over hand-picked marker species of that body site, plus a hand-set bias.  w * (x + 5) = w * x + 5 w, so the
"+5" is folded into the bias.  No weight is fitted to data.
"""
import numpy as np

CLASSES = ["stool", "oralcavity", "skin", "vagina", "nasalcavity"]

# ---------------------------------------------------------------------------------------------------------------
# Marker species per body site: name -> weight (per unit of log10 abundance above the detection floor).
# ---------------------------------------------------------------------------------------------------------------

# Adult gut anaerobes: essentially absent from the other four sites.
GUT_CORE = """
Bacteroides_vulgatus Bacteroides_uniformis Bacteroides_stercoris Bacteroides_ovatus Bacteroides_thetaiotaomicron
Bacteroides_caccae Bacteroides_massiliensis Bacteroides_dorei Bacteroides_fragilis Bacteroides_cellulosilyticus
Bacteroides_eggerthii Bacteroides_xylanisolvens Bacteroides_finegoldii Bacteroides_intestinalis Bacteroides_plebeius
Bacteroides_coprocola Bacteroides_faecis Bacteroides_clarus Bacteroides_salyersiae
Parabacteroides_distasonis Parabacteroides_merdae Parabacteroides_johnsonii
Alistipes_putredinis Alistipes_onderdonkii Alistipes_shahii Alistipes_finegoldii Alistipes_indistinctus
Odoribacter_splanchnicus Barnesiella_intestinihominis Prevotella_copri Prevotella_stercorea
Faecalibacterium_prausnitzii Eubacterium_rectale Roseburia_intestinalis Roseburia_inulinivorans Roseburia_faecis
Roseburia_hominis Ruminococcus_bromii Ruminococcus_torques Ruminococcus_lactaris Ruminococcus_gnavus
Ruminococcus_bicirculans Ruminococcus_callidus Ruminococcus_obeum_CAG_39
Blautia_obeum Blautia_wexlerae Dorea_longicatena Dorea_formicigenerans Coprococcus_comes Coprococcus_eutactus
Coprococcus_catus Anaerostipes_hadrus Fusicatenibacter_saccharivorans Subdoligranulum_variabile Gemmiger_formicilis
Eubacterium_eligens Eubacterium_siraeum Eubacterium_hallii Eubacterium_ventriosum Eubacterium_ramulus
Agathobaculum_butyriciproducens Butyrivibrio_crossotus Oscillibacter_sp_57_20 Flavonifractor_plautii
Intestinibacter_bartlettii Romboutsia_ilealis Holdemanella_biformis Phascolarctobacterium_faecium
Dialister_invisus Akkermansia_muciniphila Methanobrevibacter_smithii Collinsella_aerofaciens
Bifidobacterium_adolescentis Bifidobacterium_pseudocatenulatum Bifidobacterium_catenulatum Bifidobacterium_angulatum
Bilophila_wadsworthia Parasutterella_excrementihominis Clostridium_bolteae Clostridium_symbiosum
Clostridium_clostridioforme Clostridium_innocuum Erysipelatoclostridium_ramosum Eggerthella_lenta
Lachnospiraceae_bacterium_2_1_46FAA Firmicutes_bacterium_CAG_83 Firmicutes_bacterium_CAG_94
""".split()

# Typical of infant / hospital stool and rectal swabs (few anaerobes, many facultative gut bacteria).
GUT_INFANT = {
    "Bifidobacterium_longum": 0.8, "Bifidobacterium_breve": 0.6, "Bifidobacterium_bifidum": 0.7,
    "Escherichia_coli": 0.45, "Klebsiella_pneumoniae": 0.4, "Klebsiella_oxytoca": 0.4, "Klebsiella_michiganensis": 0.4,
    "Klebsiella_variicola": 0.35, "Klebsiella_quasipneumoniae": 0.35, "Klebsiella_aerogenes": 0.35,
    "Klebsiella_grimontii": 0.35, "Enterobacter_cloacae_complex": 0.35, "Citrobacter_freundii": 0.3,
    "Citrobacter_koseri": 0.3, "Enterococcus_faecalis": 0.45, "Enterococcus_faecium": 0.45, "Enterococcus_avium": 0.4,
    "Enterococcus_gallinarum": 0.3, "Enterococcus_casseliflavus": 0.3,
    "Clostridium_perfringens": 0.6, "Clostridium_neonatale": 0.6, "Clostridium_paraputrificum": 0.6,
    "Lactobacillus_rhamnosus": 0.5, "Lactobacillus_reuteri": 0.3, "Lactobacillus_plantarum": 0.4,
    "Lactobacillus_acidophilus": 0.3, "Lactobacillus_ruminis": 0.5, "Lactobacillus_salivarius": 0.3,
    "Lactobacillus_delbrueckii": 0.3, "Lactococcus_lactis": 0.4, "Streptococcus_thermophilus": 0.4,
    "Proteus_mirabilis": 0.4, "Morganella_morganii": 0.4, "Hafnia_alvei": 0.5,
    "Clostridioides_difficile": 0.6, "Clostridium_butyricum": 0.5, "Clostridium_sporogenes": 0.4,
    "Hungatella_hathewayi": 0.4, "Tyzzerella_nexilis": 0.4, "Sellimonas_intestinalis": 0.4,
    "Eisenbergiella_tayi": 0.4, "Veillonella_infantium": 0.3, "Veillonella_seminalis": 0.0,
}
GUT_INFANT_SCALE = 1.3

ORAL = {}
for s in """Streptococcus_mitis Streptococcus_oralis Streptococcus_sanguinis Streptococcus_infantis Streptococcus_australis
Streptococcus_gordonii Streptococcus_cristatus Streptococcus_sp_oral_taxon_056 Streptococcus_sp_oral_taxon_058
Streptococcus_peroris Streptococcus_sp_A12 Streptococcus_sp_F0442
Haemophilus_parainfluenzae Haemophilus_haemolyticus Haemophilus_sputorum Haemophilus_pittmaniae
Haemophilus_paraphrohaemolyticus Haemophilus_parahaemolyticus Haemophilus_sp_HMSC71H05
Neisseria_flavescens Neisseria_subflava Neisseria_mucosa Neisseria_sicca Neisseria_elongata Neisseria_perflava
Neisseria_sp_oral_taxon_014 Neisseria_cinerea Neisseria_bacilliformis Neisseria_macacae
Rothia_mucilaginosa Rothia_dentocariosa Rothia_aeria
Veillonella_denticariosi Veillonella_rogosae Veillonella_tobetsuensis Veillonella_sp_T11011_6
Prevotella_melaninogenica Prevotella_histicola Prevotella_pallens Prevotella_jejuni Prevotella_nanceiensis
Prevotella_oris Prevotella_intermedia Prevotella_denticola Prevotella_salivae Prevotella_veroralis Prevotella_oulorum
Prevotella_shahii Prevotella_nigrescens Prevotella_loescheii Prevotella_maculosa Prevotella_multiformis
Prevotella_buccae Prevotella_enoeca Prevotella_fusca Prevotella_scopos Prevotella_micans Prevotella_dentalis
Prevotella_sp_oral_taxon_299 Prevotella_sp_oral_taxon_306 Prevotella_sp_oral_taxon_473 Prevotella_sp_oral_taxon_820
Prevotella_sp_oral_taxon_376 Prevotella_sp_F0091 Prevotella_oralis Prevotella_baroniae Prevotella_pleuritidis
Alloprevotella_tannerae Alloprevotella_rava
Porphyromonas_gingivalis Porphyromonas_endodontalis Porphyromonas_catoniae Porphyromonas_sp_oral_taxon_278
Tannerella_forsythia Tannerella_sp_oral_taxon_808
Fusobacterium_nucleatum Fusobacterium_periodonticum Fusobacterium_hwasookii Fusobacterium_sp_oral_taxon_370
Leptotrichia_buccalis Leptotrichia_goodfellowii Leptotrichia_hofstadii Leptotrichia_sp_oral_taxon_212
Leptotrichia_sp_oral_taxon_215 Leptotrichia_sp_oral_taxon_225 Leptotrichia_sp_oral_taxon_498
Leptotrichia_sp_oral_taxon_847 Leptotrichia_sp_oral_taxon_879 Leptotrichia_wadei
Capnocytophaga_gingivalis Capnocytophaga_granulosa Capnocytophaga_leadbetteri Capnocytophaga_ochracea
Capnocytophaga_sputigena Capnocytophaga_haemolytica Capnocytophaga_sp_oral_taxon_332 Capnocytophaga_sp_oral_taxon_338
Capnocytophaga_sp_oral_taxon_863 Capnocytophaga_sp_oral_taxon_878
Granulicatella_adiacens Granulicatella_elegans Gemella_haemolysans Gemella_sanguinis Gemella_morbillorum
Actinomyces_odontolyticus Actinomyces_naeslundii Actinomyces_oris Actinomyces_viscosus Actinomyces_massiliensis
Actinomyces_graevenitzii Actinomyces_johnsonii Actinomyces_sp_oral_taxon_170 Actinomyces_sp_oral_taxon_180
Actinomyces_sp_oral_taxon_181 Actinomyces_sp_oral_taxon_414 Actinomyces_sp_oral_taxon_448
Actinomyces_sp_oral_taxon_897 Actinomyces_sp_ICM47 Actinomyces_sp_HPA0247 Actinomyces_georgiae Actinomyces_meyeri
Actinomyces_denticolens
Corynebacterium_matruchotii Corynebacterium_durum
Aggregatibacter_aphrophilus Aggregatibacter_segnis Aggregatibacter_sp_oral_taxon_458
Aggregatibacter_actinomycetemcomitans
Campylobacter_concisus Campylobacter_showae Campylobacter_gracilis Campylobacter_rectus Campylobacter_curvus
Treponema_denticola Treponema_socranskii Treponema_vincentii Treponema_medium Treponema_maltophilum
Treponema_lecithinolyticum Treponema_putidum
Eikenella_corrodens Kingella_oralis Kingella_denitrificans Lautropia_mirabilis
Cardiobacterium_hominis Cardiobacterium_valvarum Simonsiella_muelleri Ottowia_sp_oral_taxon_894
Oribacterium_sinus Oribacterium_parvum Oribacterium_asaccharolyticum Oribacterium_sp_oral_taxon_078
Solobacterium_moorei Atopobium_parvulum Atopobium_rimae Lachnoanaerobaculum_saburreum Lachnoanaerobaculum_umeaense
Lachnospiraceae_bacterium_oral_taxon_096 Stomatobaculum_longum Johnsonella_ignava Catonella_morbi
Selenomonas_sputigena Selenomonas_noxia Selenomonas_artemidis Selenomonas_flueggei Selenomonas_infelix
Selenomonas_sp_oral_taxon_126 Selenomonas_sp_oral_taxon_138 Selenomonas_sp_oral_taxon_892
Selenomonas_sp_oral_taxon_920 Selenomonas_sp_F0473 Selenomonas_sp_FOBRC6 Centipeda_periodontii
Megasphaera_micronuciformis Mogibacterium_diversum Mogibacterium_timidum Mogibacterium_pumilum
Eubacterium_sulci Eubacterium_yurii Eubacterium_brachy Eubacterium_infirmum Eubacterium_saphenum
Eubacterium_nodatum Peptostreptococcus_stomatis Filifactor_alocis Parvimonas_sp_oral_taxon_110
Parvimonas_sp_oral_taxon_393 Abiotrophia_defectiva Scardovia_wiggsiae Propionibacterium_acidifaciens
Propionibacterium_sp_oral_taxon_192 Pseudopropionibacterium_propionicum Mycoplasma_salivarium Mycoplasma_orale
Bergeyella_sp_AF14 Tannerella_sp_oral_taxon_HOT_286 Actinobaculum_sp_oral_taxon_183""".split():
    ORAL[s] = 0.4
# Oral species that are also common (at low level) in stool: small weight only.
for s, w in {"Streptococcus_salivarius": 0.1, "Streptococcus_parasanguinis": 0.15, "Streptococcus_vestibularis": 0.1,
             "Veillonella_atypica": 0.1, "Veillonella_dispar": 0.15, "Veillonella_parvula": 0.05,
             "Parvimonas_micra": 0.1, "Bifidobacterium_dentium": 0.0}.items():
    ORAL[s] = w
for s, w in {"Bacteroidetes_oral_taxon_274": 0.4, "Bacteroidetes_bacterium_oral_taxon_272": 0.4,
             "Anaerolineaceae_bacterium_oral_taxon_439": 0.4, "Peptostreptococcaceae_bacterium_oral_taxon_113": 0.4,
             "Mitsuokella_sp_oral_taxon_131": 0.3, "Anaeroglobus_geminatus": 0.3, "Morococcus_cerebrosus": 0.3,
             "Rothia_sp": 0.3, "Gemella_bergeri": 0.2, "Streptococcus_mutans": 0.3, "Streptococcus_sobrinus": 0.3,
             "Streptococcus_anginosus_group": 0.15, "Kingella_kingae": 0.3, "Kingella_potus": 0.3,
             "Eikenella_sp_NML02_A_017": 0.3, "Eikenella_sp_NML130454": 0.3, "Prevotella_marshii": 0.3,
             "Prevotella_multisaccharivorax": 0.3, "Prevotella_saccharolytica": 0.2, "Lactobacillus_oris": 0.1,
             "Neisseria_lactamica": 0.2, "Haemophilus_quentini": 0.2}.items():
    ORAL[s] = w
# Infant-gut facultatives argue against an oral sample: infant stool shares the oral streptococci, Veillonella,
# Rothia and Haemophilus but also carries these, which the mouth rarely does.
for s, w in {"Escherichia_coli": -0.3, "Klebsiella_pneumoniae": -0.2, "Klebsiella_oxytoca": -0.2,
             "Klebsiella_michiganensis": -0.2, "Enterobacter_cloacae_complex": -0.2, "Enterococcus_faecalis": -0.3,
             "Enterococcus_faecium": -0.3, "Bifidobacterium_longum": -0.3, "Bifidobacterium_breve": -0.3,
             "Bifidobacterium_bifidum": -0.3, "Clostridium_perfringens": -0.3, "Clostridium_neonatale": -0.3,
             "Clostridium_paraputrificum": -0.3, "Bacteroides_fragilis": -0.2, "Bacteroides_vulgatus": -0.2,
             "Bacteroides_dorei": -0.2}.items():
    ORAL[s] = w

SKIN = {
    "Staphylococcus_aureus": 0.3,
    "Acinetobacter_ursingii": 0.3, "Acinetobacter_schindleri": 0.3, "Acinetobacter_haemolyticus": 0.3,
    "Acinetobacter_parvus": 0.3, "Acinetobacter_towneri": 0.2, "Acinetobacter_pittii": 0.2,
    "Corynebacterium_urealyticum": 0.3, "Corynebacterium_pseudogenitalium": 0.4, "Corynebacterium_coyleae": 0.3,
    "Corynebacterium_imitans": 0.3, "Corynebacterium_riegelii": 0.3, "Corynebacterium_falsenii": 0.3,
    "Corynebacterium_xerosis": 0.3, "Corynebacterium_otitidis": 0.3,
    "Cutibacterium_acnes": 1.0, "Cutibacterium_granulosum": 0.8, "Cutibacterium_avidum": 0.5,
    "Propionibacterium_humerusii": 0.8, "Propionibacterium_namnetense": 0.6,
    "Malassezia_globosa": 1.3, "Malassezia_restricta": 1.3, "Malassezia_sympodialis": 1.0,
    "Malassezia_pachydermatis": 0.5,
    "Staphylococcus_epidermidis": 0.5, "Staphylococcus_capitis": 1.0, "Staphylococcus_hominis": 0.9,
    "Staphylococcus_haemolyticus": 0.6, "Staphylococcus_warneri": 0.6, "Staphylococcus_lugdunensis": 0.5,
    "Staphylococcus_pettenkoferi": 0.5, "Staphylococcus_caprae": 0.6, "Staphylococcus_auricularis": 0.6,
    "Staphylococcus_saprophyticus": 0.3, "Staphylococcus_cohnii": 0.4,
    "Micrococcus_luteus": 1.0, "Micrococcus_lylae": 0.8, "Micrococcus_aloeverae": 0.8,
    "Kocuria_rhizophila": 0.6, "Kocuria_kristinae": 0.6, "Kocuria_palustris": 0.5, "Kocuria_rosea": 0.5,
    "Kocuria_marina": 0.4, "Kocuria_varians": 0.4,
    "Corynebacterium_kroppenstedtii": 0.5, "Corynebacterium_amycolatum": 0.5, "Corynebacterium_jeikeium": 0.6,
    "Corynebacterium_aurimucosum": 0.5, "Corynebacterium_simulans": 0.5, "Corynebacterium_striatum": 0.4,
    "Corynebacterium_resistens": 0.5, "Corynebacterium_afermentans": 0.5, "Corynebacterium_singulare": 0.5,
    "Corynebacterium_ureicelerivorans": 0.4, "Corynebacterium_minutissimum": 0.5,
    "Corynebacterium_tuberculostearicum": 0.5, "Corynebacterium_kefirresidentii": 0.5,
    "Lawsonella_clevelandensis": 0.6, "Moraxella_osloensis": 0.6, "Enhydrobacter_aerosaccus": 0.6,
    "Acinetobacter_johnsonii": 0.4, "Acinetobacter_lwoffii": 0.4, "Acinetobacter_junii": 0.4,
    "Acinetobacter_radioresistens": 0.4,
    "Dermacoccus_nishinomiyaensis": 0.6, "Dermacoccus_sp_PE3": 0.5, "Dermabacter_hominis": 0.6,
    "Brevibacterium_casei": 0.5, "Brevibacterium_paucivorans": 0.5, "Brevibacterium_ravenspurgense": 0.5,
    "Brevibacterium_mcbrellneri": 0.5,
    "Anaerococcus_octavius": 0.2, "Finegoldia_magna": 0.2, "Peptoniphilus_harei": 0.2,
    "Paracoccus_yeei": 0.3, "Paracoccus_sanguinis": 0.3,
}

NASAL = {
    "Cutibacterium_acnes": 0.9, "Cutibacterium_granulosum": 0.4, "Cutibacterium_avidum": 0.4,
    "Propionibacterium_humerusii": 0.6, "Propionibacterium_namnetense": 0.5,
    "Staphylococcus_epidermidis": 0.5, "Staphylococcus_aureus": 1.0, "Staphylococcus_argenteus": 0.5,
    "Staphylococcus_lugdunensis": 0.5, "Staphylococcus_capitis": 0.4, "Staphylococcus_hominis": 0.3,
    "Corynebacterium_accolens": 1.5, "Corynebacterium_propinquum": 1.5, "Corynebacterium_pseudodiphtheriticum": 1.5,
    "Corynebacterium_tuberculostearicum": 0.8, "Corynebacterium_kroppenstedtii": 0.4,
    "Corynebacterium_macginleyi": 1.0, "Corynebacterium_segmentosum": 1.0, "Corynebacterium_sp_HMSC04H06": 0.5,
    "Corynebacterium_sp_HMSC058E07": 0.5, "Corynebacterium_sp_HMSC078H07": 0.5, "Corynebacterium_sp_HMSC08A12": 0.5,
    "Corynebacterium_sp_HMSC29G08": 0.5, "Corynebacterium_afermentans": 0.4,
    "Dolosigranulum_pigrum": 1.5, "Moraxella_catarrhalis": 1.2, "Moraxella_nonliquefaciens": 1.2,
    "Moraxella_lincolnii": 0.8, "Moraxella_osloensis": 0.3,
    "Haemophilus_influenzae": 0.6, "Haemophilus_aegyptius": 0.5, "Streptococcus_pneumoniae": 0.6,
    "Streptococcus_pseudopneumoniae": 0.4, "Lawsonella_clevelandensis": 0.5,
    "Anaerococcus_octavius": 0.3, "Finegoldia_magna": 0.2, "Peptoniphilus_harei": 0.2,
    "Malassezia_restricta": 0.2, "Malassezia_globosa": 0.2,
}

VAGINA = {
    "Lactobacillus_crispatus": 1.5, "Lactobacillus_iners": 1.5, "Lactobacillus_jensenii": 1.2,
    "Lactobacillus_gasseri": 0.8, "Lactobacillus_paragasseri": 0.5, "Lactobacillus_vaginalis": 0.3,
    "Gardnerella_vaginalis": 1.5, "Atopobium_vaginae": 1.2, "Sneathia_amnii": 1.0,
    "Megasphaera_sp_BV3C16_1": 1.0, "Mobiluncus_curtisii": 1.0, "Mobiluncus_mulieris": 1.0,
    "Prevotella_bivia": 0.6, "Prevotella_amnii": 1.0, "Prevotella_timonensis": 0.5, "Prevotella_disiens": 0.3,
    "Prevotella_buccalis": 0.3, "Prevotella_corporis": 0.2, "Prevotella_colorans": 0.2,
    "Dialister_micraerophilus": 0.3, "Aerococcus_christensenii": 1.0, "Mycoplasma_hominis": 1.0,
    "Ureaplasma_parvum": 0.6, "Ureaplasma_urealyticum": 0.6, "Porphyromonas_uenonis": 0.3,
    "Peptoniphilus_lacrimalis": 0.1, "Peptoniphilus_sp_BV3C26": 0.3, "Anaerococcus_tetradius": 0.1,
    "Anaerococcus_vaginalis": 0.1, "Streptococcus_agalactiae": 0.2, "Candida_albicans": 0.1,
    "Corynebacterium_genitalium": 0.2, "Dermabacter_vaginalis": 0.2,
}

# Dominance units: relu(x_s - log10(0.1)) = relu(x_s + 1) is > 0 only when species s makes up more than 10% of the
# sample (max 1 when it is 100%).  A vaginal Lactobacillus or Cutibacterium acnes dominating a sample is typical of
# that site and rare in stool, where these species occur at most at low abundance.
DOMINANCE_THRESHOLD = -1.0
DOMINANCE = [
    ("Lactobacillus_crispatus", {"vagina": 5.0}),
    ("Lactobacillus_iners", {"vagina": 5.0}),
    ("Lactobacillus_jensenii", {"vagina": 5.0}),
    ("Lactobacillus_gasseri", {"vagina": 3.0}),
    ("Gardnerella_vaginalis", {"vagina": 5.0}),
    ("Atopobium_vaginae", {"vagina": 3.0}),
    ("Streptococcus_mitis", {"oralcavity": 3.0}),
    ("Streptococcus_oralis", {"oralcavity": 3.0}),
    ("Streptococcus_sanguinis", {"oralcavity": 3.0}),
    ("Streptococcus_infantis", {"oralcavity": 2.0}),
    ("Haemophilus_parainfluenzae", {"oralcavity": 3.0}),
    ("Neisseria_flavescens", {"oralcavity": 3.0}),
    ("Neisseria_subflava", {"oralcavity": 3.0}),
    ("Prevotella_melaninogenica", {"oralcavity": 3.0}),
    ("Cutibacterium_acnes", {"skin": 3.0, "nasalcavity": 3.0}),
    ("Malassezia_restricta", {"skin": 3.0}),
    ("Malassezia_globosa", {"skin": 3.0}),
    ("Corynebacterium_accolens", {"nasalcavity": 2.0}),
    ("Corynebacterium_pseudodiphtheriticum", {"nasalcavity": 2.0}),
    ("Dolosigranulum_pigrum", {"nasalcavity": 2.0}),
    ("Moraxella_catarrhalis", {"nasalcavity": 2.0}),
    ("Moraxella_nonliquefaciens", {"nasalcavity": 2.0}),
]

GUT_CORE_W = 0.3
BIAS = {"stool": 6.0, "oralcavity": 0.0, "skin": 1.0, "vagina": -1.5, "nasalcavity": -1.5}


def class_weights():
    stool = {s: GUT_CORE_W for s in GUT_CORE}
    for s, w in GUT_INFANT.items():
        stool[s] = max(stool.get(s, 0.0), w * GUT_INFANT_SCALE)
    return {"stool": stool, "oralcavity": ORAL, "skin": SKIN, "vagina": VAGINA, "nasalcavity": NASAL}


def build(features, classes):
    idx = {f.split("|")[-1][3:]: i for i, f in enumerate(features)}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    cw = class_weights()
    for c, name in enumerate(classes):
        for s, w in cw[name].items():
            i = idx.get(s)
            if i is None:
                continue
            W0[c, i] += w
            b[c] += 5.0 * w  # w * (x + 5)
        b[c] += BIAS[name]
    units = [(s, d) for s, d in DOMINANCE if s in idx]
    H = len(units)
    W1 = np.zeros((H, len(features)))
    b1 = np.full(H, -DOMINANCE_THRESHOLD)
    W2 = np.zeros((len(classes), H))
    for h, (s, d) in enumerate(units):
        W1[h, idx[s]] = 1.0
        for name, w in d.items():
            W2[classes.index(name), h] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
