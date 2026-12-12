"""Hand-set marker-species model for body site (stool / oral / skin / vagina / nasal).

Each class logit is a weighted sum of z = x + 5 (0 when a species is undetected, up to 5 when it is the whole
sample) over that class's marker species, plus a class bias.  Since W0 acts on x, the +5 shift is folded into b.
"""
import numpy as np

CLASSES = ["stool", "oralcavity", "skin", "vagina", "nasalcavity"]

# ---------------------------------------------------------------- stool (gut) markers
STOOL = {}
for s, w in {
    # core adult gut anaerobes
    "Bacteroides_vulgatus": 1.2, "Bacteroides_uniformis": 1.2, "Bacteroides_ovatus": 1.0,
    "Bacteroides_thetaiotaomicron": 1.0, "Bacteroides_fragilis": 1.0, "Bacteroides_dorei": 1.0,
    "Bacteroides_caccae": 1.0, "Bacteroides_xylanisolvens": 1.0, "Bacteroides_stercoris": 1.0,
    "Bacteroides_cellulosilyticus": 1.0, "Bacteroides_massiliensis": 1.0, "Bacteroides_eggerthii": 1.0,
    "Bacteroides_finegoldii": 1.0, "Bacteroides_intestinalis": 1.0, "Bacteroides_plebeius": 1.0,
    "Bacteroides_coprocola": 1.0, "Bacteroides_faecis": 1.0, "Bacteroides_clarus": 1.0,
    "Bacteroides_salyersiae": 0.8, "Bacteroides_nordii": 0.8,
    "Parabacteroides_distasonis": 1.0, "Parabacteroides_merdae": 1.0, "Parabacteroides_johnsonii": 0.8,
    "Barnesiella_intestinihominis": 1.0, "Odoribacter_splanchnicus": 1.0, "Butyricimonas_virosa": 0.8,
    "Butyricimonas_synergistica": 0.8, "Coprobacter_fastidiosus": 0.8,
    "Alistipes_putredinis": 1.2, "Alistipes_shahii": 1.0, "Alistipes_onderdonkii": 1.0,
    "Alistipes_finegoldii": 1.0, "Alistipes_indistinctus": 0.8, "Alistipes_inops": 0.8,
    "Paraprevotella_clara": 0.8, "Paraprevotella_xylaniphila": 0.8,
    "Prevotella_copri": 1.0, "Prevotella_stercorea": 0.8,
    "Faecalibacterium_prausnitzii": 1.5, "Eubacterium_rectale": 1.5, "Roseburia_intestinalis": 1.0,
    "Roseburia_inulinivorans": 1.0, "Roseburia_hominis": 1.0, "Roseburia_faecis": 1.0,
    "Ruminococcus_bromii": 1.0, "Ruminococcus_lactaris": 1.0, "Ruminococcus_torques": 1.0,
    "Ruminococcus_gnavus": 1.0, "Ruminococcus_callidus": 0.8, "Ruminococcus_bicirculans": 0.8,
    "Blautia_obeum": 1.0, "Blautia_wexlerae": 1.0, "Blautia_hansenii": 0.6, "Blautia_producta": 0.6,
    "Dorea_longicatena": 1.0, "Dorea_formicigenerans": 1.0, "Coprococcus_comes": 1.0,
    "Coprococcus_catus": 1.0, "Coprococcus_eutactus": 1.0, "Anaerostipes_hadrus": 1.0,
    "Anaerostipes_caccae": 0.6, "Fusicatenibacter_saccharivorans": 1.0, "Eubacterium_hallii": 1.0,
    "Eubacterium_eligens": 1.0, "Eubacterium_ventriosum": 1.0, "Eubacterium_siraeum": 1.0,
    "Eubacterium_ramulus": 0.8, "Lachnospira_pectinoschiza": 1.0, "Subdoligranulum_variabile": 1.0,
    "Gemmiger_formicilis": 1.0, "Oscillibacter_sp_57_20": 0.8, "Flavonifractor_plautii": 0.8,
    "Intestinimonas_butyriciproducens": 0.8, "Agathobaculum_butyriciproducens": 0.8,
    "Ruminococcaceae_bacterium_D16": 0.8, "Clostridium_leptum": 0.8, "Anaerotruncus_colihominis": 0.6,
    "Bacteroides_pectinophilus": 0.8, "Butyrivibrio_crossotus": 0.8, "Lachnospiraceae_bacterium_2_1_46FAA": 0.6,
    "Clostridium_bolteae": 0.6, "Clostridium_clostridioforme": 0.6, "Clostridium_symbiosum": 0.6,
    "Clostridium_innocuum": 0.6, "Erysipelatoclostridium_ramosum": 0.6, "Hungatella_hathewayi": 0.6,
    "Holdemanella_biformis": 0.8, "Catenibacterium_mitsuokai": 0.8, "Coprobacillus_cateniformis": 0.6,
    "Intestinibacter_bartlettii": 1.0, "Romboutsia_ilealis": 0.8, "Turicibacter_sanguinis": 0.6,
    "Phascolarctobacterium_faecium": 1.0, "Phascolarctobacterium_succinatutens": 0.8,
    "Dialister_invisus": 0.8, "Megamonas_funiformis": 0.8, "Acidaminococcus_intestini": 0.6,
    "Collinsella_aerofaciens": 1.0, "Eggerthella_lenta": 0.6, "Adlercreutzia_equolifaciens": 0.8,
    "Gordonibacter_pamelaeae": 0.6, "Akkermansia_muciniphila": 1.0, "Methanobrevibacter_smithii": 1.0,
    "Bilophila_wadsworthia": 1.0, "Desulfovibrio_piger": 0.8, "Parasutterella_excrementihominis": 0.8,
    "Sutterella_parvirubra": 0.4, "Victivallis_vadensis": 0.6, "Firmicutes_bacterium_CAG_83": 0.6,
    "Firmicutes_bacterium_CAG_94": 0.6, "Firmicutes_bacterium_CAG_110": 0.6, "Eubacterium_sp_CAG_180": 0.6,
    "Clostridium_sp_CAG_58": 0.6, "Eubacterium_sp_CAG_38": 0.6, "Treponema_succinifaciens": 0.6,
    # infant / dysbiotic gut
    "Bifidobacterium_longum": 1.5, "Bifidobacterium_breve": 1.5, "Bifidobacterium_adolescentis": 1.2,
    "Bifidobacterium_bifidum": 1.2, "Bifidobacterium_pseudocatenulatum": 1.2, "Bifidobacterium_catenulatum": 1.0,
    "Bifidobacterium_animalis": 0.8, "Escherichia_coli": 1.5, "Klebsiella_pneumoniae": 1.0,
    "Klebsiella_oxytoca": 1.0, "Klebsiella_michiganensis": 0.8, "Klebsiella_variicola": 0.8,
    "Klebsiella_quasipneumoniae": 0.8, "Enterobacter_cloacae_complex": 0.8, "Citrobacter_freundii": 0.8,
    "Citrobacter_koseri": 0.8, "Enterococcus_faecalis": 1.2, "Enterococcus_faecium": 1.0,
    "Enterococcus_avium": 0.6, "Clostridium_perfringens": 1.0, "Clostridium_neonatale": 0.8,
    "Clostridium_paraputrificum": 0.8, "Clostridioides_difficile": 0.8, "Clostridium_butyricum": 0.6,
    "Proteus_mirabilis": 0.4, "Morganella_morganii": 0.6, "Lactobacillus_rhamnosus": 0.5,
    "Lactobacillus_ruminis": 0.6, "Streptococcus_thermophilus": 0.3,
    "Bacteroides_caecimuris": 0.6, "Enterobacter_bugandensis": 0.6, "Citrobacter_youngae": 0.6,
    "Klebsiella_aerogenes": 0.6, "Klebsiella_grimontii": 0.6, "Clostridium_sp_7_2_43FAA": 0.6,
    "Clostridium_tertium": 0.6, "Clostridium_sporogenes": 0.6, "Clostridium_baratii": 0.6,
    "Hafnia_alvei": 0.6, "Enterococcus_gallinarum": 0.6, "Enterococcus_casseliflavus": 0.6,
    "Enterococcus_durans": 0.6, "Enterococcus_hirae": 0.6, "Lactobacillus_reuteri": 0.4,
    "Lactobacillus_fermentum": 0.4, "Lactobacillus_paracasei": 0.4, "Lactobacillus_plantarum": 0.4,
    "Lactococcus_lactis": 0.4, "Erysipelatoclostridium_ramosum": 0.8, "Eggerthella_lenta": 0.8,
    "Veillonella_parvula": 0.2, "Veillonella_dispar": 0.1, "Streptococcus_salivarius": 0.2,
    "Bacteroides_fragilis": 1.3,
    # perianal / rectal-swab anaerobes (also found in vaginal BV and on skin: small weight only)
    "Finegoldia_magna": 0.3, "Peptoniphilus_harei": 0.3, "Peptoniphilus_asaccharolyticus": 0.3,
    "Anaerococcus_vaginalis": 0.2, "Anaerococcus_hydrogenalis": 0.3, "Anaerococcus_prevotii": 0.3,
    "Porphyromonas_asaccharolytica": 0.4, "Porphyromonas_somerae": 0.4, "Campylobacter_ureolyticus": 0.3,
    "Ezakiella_peruensis": 0.3, "Murdochiella_asaccharolytica": 0.3,
}.items():
    STOOL[s] = w

# ---------------------------------------------------------------- oral markers
ORAL = {}
ORAL_GENERA = {  # genus -> default weight (exceptions below)
    "Neisseria": 1.0, "Leptotrichia": 1.2, "Capnocytophaga": 1.0, "Aggregatibacter": 1.0,
    "Actinomyces": 0.8, "Tannerella": 1.2, "Kingella": 1.0, "Eikenella": 1.0, "Cardiobacterium": 1.0,
    "Gemella": 0.8, "Granulicatella": 0.8, "Abiotrophia": 0.6, "Selenomonas": 1.0, "Centipeda": 1.0,
    "Lautropia": 1.2, "Lachnoanaerobaculum": 1.0, "Oribacterium": 1.0, "Stomatobaculum": 1.0,
    "Johnsonella": 1.0, "Catonella": 1.0, "Shuttleworthia": 0.8, "Mogibacterium": 0.6,
    "Fretibacterium": 1.0, "Scardovia": 0.8, "Parascardovia": 0.8, "Simonsiella": 1.0,
    "Alloprevotella": 1.0, "Clostridiales_Family_XIII_Incertae_Sedis_unclassified": 0.8,
    "Peptoanaerobacter": 0.8, "Desulfobulbus": 0.8, "Rothia": 0.7,
}
ORAL_EXCLUDE = {
    "Actinomyces_europaeus", "Actinomyces_neuii", "Actinomyces_radingae", "Actinomyces_turicensis",
    "Actinomyces_urogenitalis", "Actinomyces_hordeovulneris", "Actinomyces_hongkongensis",
    "Neisseria_gonorrhoeae", "Neisseria_animaloris", "Neisseria_zoodegmatis", "Neisseria_canis",
    "Neisseria_dumasiana", "Neisseria_weaveri", "Neisseria_macacae",
    "Capnocytophaga_canimorsus", "Capnocytophaga_canis", "Capnocytophaga_cynodegmi",
    "Leptotrichia_goodfellowii",
}
for s, w in {
    "Rothia_mucilaginosa": 0.6, "Rothia_dentocariosa": 1.0, "Rothia_aeria": 1.0,
    "Porphyromonas_gingivalis": 1.0, "Porphyromonas_endodontalis": 1.2, "Porphyromonas_catoniae": 1.0,
    "Porphyromonas_sp_oral_taxon_278": 1.0, "Porphyromonas_pasteri": 1.0,
    "Prevotella_melaninogenica": 1.0, "Prevotella_histicola": 1.0, "Prevotella_pallens": 1.0,
    "Prevotella_salivae": 1.0, "Prevotella_oris": 1.0, "Prevotella_oralis": 1.0, "Prevotella_nigrescens": 1.0,
    "Prevotella_intermedia": 1.0, "Prevotella_denticola": 1.0, "Prevotella_veroralis": 1.0,
    "Prevotella_jejuni": 1.0, "Prevotella_scopos": 1.0, "Prevotella_shahii": 1.0, "Prevotella_multiformis": 1.0,
    "Prevotella_maculosa": 1.0, "Prevotella_enoeca": 1.0, "Prevotella_buccae": 0.8, "Prevotella_loescheii": 1.0,
    "Prevotella_pleuritidis": 1.0, "Prevotella_fusca": 1.0, "Prevotella_dentalis": 1.0,
    "Prevotella_baroniae": 1.0, "Prevotella_oulorum": 1.0, "Prevotella_micans": 1.0, "Prevotella_marshii": 1.0,
    "Prevotella_saccharolytica": 1.0, "Prevotella_multisaccharivorax": 1.0, "Prevotella_buccalis": 0.6,
    "Prevotella_sp_oral_taxon_299": 1.0, "Prevotella_sp_oral_taxon_306": 1.0,
    "Prevotella_sp_oral_taxon_376": 1.0, "Prevotella_sp_oral_taxon_820": 1.0,
    "Prevotella_sp_oral_taxon_473": 1.0,
    "Fusobacterium_periodonticum": 1.2, "Fusobacterium_nucleatum": 0.7, "Fusobacterium_hwasookii": 1.0,
    "Treponema_denticola": 1.0, "Treponema_vincentii": 1.0, "Treponema_medium": 1.0,
    "Treponema_socranskii": 1.0, "Treponema_maltophilum": 1.0, "Treponema_lecithinolyticum": 1.0,
    "Treponema_putidum": 1.0,
    "Campylobacter_concisus": 0.8, "Campylobacter_showae": 1.0, "Campylobacter_gracilis": 1.0,
    "Campylobacter_rectus": 1.0, "Campylobacter_curvus": 0.6,
    "Corynebacterium_matruchotii": 1.2, "Corynebacterium_durum": 1.0,
    "Streptococcus_sanguinis": 1.0, "Streptococcus_oralis": 0.8, "Streptococcus_mitis": 0.7,
    "Streptococcus_gordonii": 1.0, "Streptococcus_cristatus": 1.0, "Streptococcus_australis": 0.8,
    "Streptococcus_infantis": 0.8, "Streptococcus_peroris": 0.8, "Streptococcus_sinensis": 0.8,
    "Streptococcus_sp_oral_taxon_056": 1.0, "Streptococcus_sp_oral_taxon_058": 1.0,
    "Streptococcus_sp_F0442": 0.8, "Streptococcus_sp_A12": 0.6, "Streptococcus_sp_M334": 0.6,
    "Streptococcus_sp_SK643": 0.6, "Streptococcus_sp_HPH0090": 0.6, "Streptococcus_mutans": 0.5,
    "Streptococcus_sobrinus": 0.5, "Streptococcus_pseudopneumoniae": 0.4, "Streptococcus_parasanguinis": 0.3,
    "Streptococcus_salivarius": 0.2, "Streptococcus_anginosus_group": 0.3,
    "Haemophilus_parainfluenzae": 0.5, "Haemophilus_haemolyticus": 0.7, "Haemophilus_parahaemolyticus": 0.7,
    "Haemophilus_paraphrohaemolyticus": 0.7, "Haemophilus_pittmaniae": 0.8, "Haemophilus_sputorum": 0.8,
    "Veillonella_atypica": 0.4, "Veillonella_dispar": 0.4, "Veillonella_parvula": 0.3,
    "Veillonella_denticariosi": 0.6, "Veillonella_rogosae": 0.6, "Veillonella_tobetsuensis": 0.6,
    "Megasphaera_micronuciformis": 0.4, "Solobacterium_moorei": 0.4, "Parvimonas_micra": 0.4,
    "Peptostreptococcus_stomatis": 0.6, "Filifactor_alocis": 1.0, "Dialister_pneumosintes": 0.6,
    "Atopobium_parvulum": 0.6, "Atopobium_rimae": 0.8, "Olsenella_uli": 0.6, "Slackia_exigua": 0.8,
    "Mitsuokella_sp_oral_taxon_131": 0.8, "Bacteroidetes_oral_taxon_274": 0.8,
    "Bacteroidetes_bacterium_oral_taxon_272": 0.8, "Anaerolineaceae_bacterium_oral_taxon_439": 0.8,
    "Peptostreptococcaceae_bacterium_oral_taxon_113": 0.8, "Lachnospiraceae_bacterium_oral_taxon_096": 0.8,
    "Actinobaculum_sp_oral_taxon_183": 0.8, "Propionibacterium_sp_oral_taxon_192": 0.8,
    "Pseudopropionibacterium_propionicum": 0.8, "Ottowia_sp_oral_taxon_894": 0.8,
    "Methanobrevibacter_oralis": 0.5, "Bergeyella_zoohelcum": 0.3, "Bifidobacterium_dentium": 0.3,
    "Lactobacillus_oris": 0.3, "Candida_albicans": 0.0,
}.items():
    ORAL[s] = w

# ---------------------------------------------------------------- skin and nasal markers
SKIN = {
    "Cutibacterium_acnes": 1.2, "Cutibacterium_granulosum": 1.5, "Cutibacterium_avidum": 1.0,
    "Propionibacterium_humerusii": 1.2, "Propionibacterium_namnetense": 1.0,
    "Malassezia_globosa": 2.0, "Malassezia_restricta": 2.0, "Malassezia_sympodialis": 1.5,
    "Staphylococcus_epidermidis": 1.0, "Staphylococcus_capitis": 1.2, "Staphylococcus_hominis": 1.2,
    "Staphylococcus_haemolyticus": 0.8, "Staphylococcus_warneri": 0.8, "Staphylococcus_lugdunensis": 0.5,
    "Staphylococcus_pettenkoferi": 0.8, "Staphylococcus_saprophyticus": 0.4, "Staphylococcus_aureus": 0.6,
    "Staphylococcus_auricularis": 1.0, "Staphylococcus_caprae": 0.6,
    "Micrococcus_luteus": 1.5, "Micrococcus_lylae": 1.0, "Kocuria_rhizophila": 1.0, "Kocuria_kristinae": 1.0,
    "Kocuria_palustris": 0.8, "Kocuria_rosea": 0.6, "Kocuria_varians": 0.6,
    "Corynebacterium_tuberculostearicum": 1.0, "Corynebacterium_kroppenstedtii": 0.7,
    "Corynebacterium_amycolatum": 0.8, "Corynebacterium_aurimucosum": 0.8, "Corynebacterium_jeikeium": 1.0,
    "Corynebacterium_afermentans": 0.8, "Corynebacterium_simulans": 0.6, "Corynebacterium_striatum": 0.5,
    "Corynebacterium_resistens": 0.8, "Corynebacterium_ureicelerivorans": 0.6, "Corynebacterium_singulare": 0.6,
    "Corynebacterium_minutissimum": 0.6, "Corynebacterium_xerosis": 0.5, "Corynebacterium_mucifaciens": 0.6,
    "Corynebacterium_sp_HMSC04H06": 0.6, "Corynebacterium_sp_HMSC078H07": 0.6, "Corynebacterium_sp_HMSC08A12": 0.6,
    "Corynebacterium_sp_HMSC29G08": 0.6, "Corynebacterium_sp_HMSC058E07": 0.6, "Corynebacterium_lipophiloflavum": 0.6,
    "Lawsonella_clevelandensis": 1.2, "Dermacoccus_nishinomiyaensis": 1.0, "Dermacoccus_sp_PE3": 0.8,
    "Kytococcus_sedentarius": 1.0, "Kytococcus_schroeteri": 0.6, "Brevibacterium_casei": 0.6,
    "Brevibacterium_paucivorans": 0.6, "Brevibacterium_ravenspurgense": 0.6, "Dermabacter_hominis": 0.8,
    "Brachybacterium_muris": 0.4, "Janibacter_hoylei": 0.4, "Janibacter_indicus": 0.4,
    "Enhydrobacter_aerosaccus": 1.2, "Moraxella_osloensis": 1.0, "Acinetobacter_johnsonii": 0.6,
    "Acinetobacter_lwoffii": 0.6, "Acinetobacter_radioresistens": 0.6, "Acinetobacter_schindleri": 0.4,
    "Paracoccus_yeei": 0.8, "Paracoccus_sanguinis": 0.8, "Roseomonas_mucosa": 0.8,
    "Methylobacterium_radiotolerans": 0.4, "Methylorubrum_extorquens": 0.4, "Deinococcus_radiodurans": 0.3,
    "Pseudomonas_putida_group": 0.2, "Sphingomonas_paucimobilis": 0.3, "Gordonia_bronchialis": 0.4,
    "Rothia_sp": 0.2, "Corynebacterium_glucuronolyticum": 0.4, "Finegoldia_magna": 0.4,
    "Anaerococcus_octavius": 0.3, "Peptoniphilus_lacrimalis": 0.3,
}
NASAL = {
    "Dolosigranulum_pigrum": 3.0, "Corynebacterium_accolens": 2.0, "Corynebacterium_propinquum": 2.0,
    "Corynebacterium_pseudodiphtheriticum": 2.0, "Corynebacterium_macginleyi": 1.5,
    "Moraxella_catarrhalis": 1.5, "Moraxella_nonliquefaciens": 1.8, "Moraxella_lincolnii": 1.5,
    "Moraxella_atlantae": 0.5, "Staphylococcus_aureus": 1.5, "Anaerococcus_octavius": 1.2,
    "Cutibacterium_acnes": 1.0, "Staphylococcus_epidermidis": 1.0, "Corynebacterium_tuberculostearicum": 1.0,
    "Corynebacterium_kroppenstedtii": 0.7, "Lawsonella_clevelandensis": 0.6, "Staphylococcus_capitis": 0.5,
    "Staphylococcus_lugdunensis": 0.4, "Haemophilus_influenzae": 0.8, "Streptococcus_pneumoniae": 0.6,
    "Corynebacterium_sp_HMSC04H06": 0.4, "Corynebacterium_sp_HMSC078H07": 0.4, "Peptoniphilus_lacrimalis": 0.4,
    "Finegoldia_magna": 0.3, "Neisseria_meningitidis": 0.3, "Alloiococcus_otitis": 0.8,
    "Corynebacterium_segmentosum": 1.5, "Corynebacterium_afermentans": 0.4,
}

# ---------------------------------------------------------------- vaginal markers
VAGINA = {
    "Lactobacillus_crispatus": 3.0, "Lactobacillus_iners": 3.5, "Lactobacillus_jensenii": 3.0,
    "Lactobacillus_gasseri": 1.5, "Lactobacillus_paragasseri": 1.0, "Lactobacillus_vaginalis": 1.0,
    "Lactobacillus_coleohominis": 0.6, "Gardnerella_vaginalis": 3.0, "Atopobium_vaginae": 3.0,
    "Sneathia_amnii": 2.0, "Prevotella_bivia": 1.2, "Prevotella_amnii": 2.0, "Prevotella_timonensis": 1.0,
    "Prevotella_disiens": 0.5, "Mobiluncus_mulieris": 2.0, "Mobiluncus_curtisii": 1.5,
    "Aerococcus_christensenii": 2.0, "Ureaplasma_parvum": 1.0, "Ureaplasma_urealyticum": 1.0,
    "Mycoplasma_hominis": 1.5, "Dialister_micraerophilus": 0.6, "Mageeibacillus_indolicus": 2.0,
    "Streptococcus_agalactiae": 0.6, "Anaerococcus_vaginalis": 0.4, "Peptoniphilus_harei": 0.2,
    "Megasphaera_stantonii": 0.0, "Bifidobacterium_scardovii": 0.3, "Alloscardovia_omnicolens": 0.4,
    "Fusobacterium_gonidiaformans": 0.4, "Porphyromonas_uenonis": 0.3, "Candida_albicans": 0.5,
    "Corynebacterium_genitalium": 0.3, "Veillonellaceae_bacterium_DNF00626": 1.0,
    "Bacteroidales_bacterium_KA00251": 1.0, "Bacteroidales_bacterium_KA00344": 1.0,
    "Tissierellia_bacterium_KA00581": 0.6, "Varibaculum_cambriense": 0.4, "Lactobacillus_kitasatonis": 0.0,
}

SKIN.update({
    # staphylococci also colonise neonatal / infant guts and perianal skin -> keep them weak
    "Staphylococcus_epidermidis": 0.4, "Staphylococcus_haemolyticus": 0.3, "Staphylococcus_aureus": 0.3,
    "Staphylococcus_hominis": 0.8, "Staphylococcus_capitis": 0.9, "Staphylococcus_warneri": 0.5,
    "Staphylococcus_lugdunensis": 0.2, "Finegoldia_magna": 0.0, "Peptoniphilus_lacrimalis": 0.2,
    "Corynebacterium_amycolatum": 0.5, "Corynebacterium_striatum": 0.3,
})
ORAL.update({
    # oral taxa that also colonise infant / dysbiotic guts -> weak
    "Rothia_mucilaginosa": 0.4, "Streptococcus_mitis": 0.5, "Streptococcus_oralis": 0.6,
    "Haemophilus_parainfluenzae": 0.4, "Veillonella_atypica": 0.3, "Veillonella_dispar": 0.3,
    "Veillonella_parvula": 0.15, "Gemella_haemolysans": 0.6, "Gemella_sanguinis": 0.6,
    "Gemella_morbillorum": 0.3, "Actinomyces_odontolyticus": 0.5, "Granulicatella_adiacens": 0.6,
    # oral pathobionts enriched in colorectal-cancer / dysbiotic stool -> weak
    "Parvimonas_micra": 0.15, "Peptostreptococcus_stomatis": 0.3, "Fusobacterium_nucleatum": 0.4,
    "Porphyromonas_endodontalis": 0.8, "Prevotella_intermedia": 0.6, "Dialister_pneumosintes": 0.3,
    "Atopobium_parvulum": 0.3, "Campylobacter_concisus": 0.4, "Campylobacter_showae": 0.6,
    "Slackia_exigua": 0.5, "Solobacterium_moorei": 0.25, "Actinomyces_sp_ICM47": 0.3,
    "Actinomyces_sp_HPA0247": 0.4, "Rothia_mucilaginosa": 0.3, "Streptococcus_anginosus_group": 0.15,
    "Streptococcus_salivarius": 0.4,
    # strictly oral taxa -> stronger
    "Fusobacterium_periodonticum": 1.5, "Corynebacterium_matruchotii": 1.5, "Lautropia_mirabilis": 1.5,
    "Prevotella_melaninogenica": 1.2, "Prevotella_histicola": 1.2, "Prevotella_pallens": 1.2,
    "Rothia_dentocariosa": 1.2, "Rothia_aeria": 1.2, "Haemophilus_haemolyticus": 1.0,
})
ORAL_GENERA["Neisseria"] = 1.2
STOOL["Streptococcus_salivarius"] = 0.0

# environmental / skin-surface genera, rarely detected in stool: weak skin evidence
SKIN_GENERA = {g: 0.25 for g in [
    "Acinetobacter", "Pseudomonas", "Sphingomonas", "Methylobacterium", "Methylorubrum", "Brevundimonas",
    "Rhizobium", "Deinococcus", "Microbacterium", "Kocuria", "Dietzia", "Gordonia", "Rhodococcus",
    "Brachybacterium", "Janibacter", "Dermacoccus", "Kytococcus", "Micrococcus", "Brevibacterium",
    "Paracoccus", "Roseomonas", "Massilia", "Variovorax", "Ralstonia", "Delftia", "Cupriavidus",
    "Bradyrhizobium", "Mycolicibacterium", "Nocardioides", "Arthrobacter", "Pseudarthrobacter",
    "Curtobacterium", "Frigoribacterium", "Sphingobium", "Novosphingobium", "Chryseobacterium",
    "Pedobacter", "Flavobacterium", "Enhydrobacter", "Psychrobacter", "Staphylococcus", "Corynebacterium",
    "Cutibacterium", "Malassezia", "Exiguobacterium", "Bacillus", "Lysinibacillus", "Glutamicibacter",
    "Citricoccus", "Knoellia", "Ornithinimicrobium", "Tetrasphaera", "Agrococcus", "Leucobacter",
    "Williamsia", "Tsukamurella", "Blastococcus", "Geodermatophilus", "Modestobacter", "Belnapia",
    "Skermanella", "Hymenobacter", "Aureimonas", "Bosea", "Caulobacter", "Achromobacter", "Stenotrophomonas",
]}
SKIN_EXCLUDE = {"Corynebacterium_accolens", "Corynebacterium_pseudodiphtheriticum", "Corynebacterium_matruchotii",
                "Corynebacterium_durum", "Staphylococcus_aureus", "Pseudomonas_aeruginosa_group",
                "Corynebacterium_glutamicum", "Corynebacterium_stationis", "Corynebacterium_casei",
                "Corynebacterium_variabile", "Bacillus_cereus_group", "Bacillus_coagulans", "Bacillus_clausii"}
NASAL.update({"Staphylococcus_aureus": 1.0, "Staphylococcus_epidermidis": 0.6, "Finegoldia_magna": 0.0})
VAGINA.update({"Lactobacillus_gasseri": 1.0, "Lactobacillus_paragasseri": 0.6})

STOOL_SCALE = 1.2
BIAS = {"stool": 4.0, "oralcavity": -10.0, "skin": 0.0, "vagina": -2.0, "nasalcavity": -1.0}

# gut species are (almost) never in vaginal samples: penalise the vagina logit by them.  Perianal / BV
# anaerobes listed in STOOL are excluded from this penalty.
VAGINA_GUT_PENALTY = 0.6
BV_SHARED = {"Finegoldia_magna", "Peptoniphilus_harei", "Peptoniphilus_asaccharolyticus", "Anaerococcus_vaginalis",
             "Anaerococcus_hydrogenalis", "Anaerococcus_prevotii", "Porphyromonas_asaccharolytica",
             "Porphyromonas_somerae", "Campylobacter_ureolyticus", "Ezakiella_peruensis",
             "Murdochiella_asaccharolytica", "Lactobacillus_rhamnosus", "Lactobacillus_reuteri",
             "Lactobacillus_fermentum", "Lactobacillus_paracasei", "Lactobacillus_plantarum",
             "Streptococcus_thermophilus", "Lactococcus_lactis", "Bifidobacterium_breve",
             "Bifidobacterium_longum", "Bifidobacterium_bifidum", "Escherichia_coli", "Enterococcus_faecalis",
             "Veillonella_parvula", "Veillonella_dispar", "Streptococcus_salivarius"}
# adult-gut anaerobes are also (almost) never in oral / skin / nasal samples; facultative infant-gut taxa
# (Enterobacteriaceae, enterococci, bifidobacteria, lactobacilli, streptococci, veillonellae) can be, so they
# are left out of this penalty.
GUT_PENALTY = {"skin": 0.15, "nasalcavity": 0.15}
FACULTATIVE = {s for s in STOOL if s.split("_")[0] in {
    "Escherichia", "Klebsiella", "Enterobacter", "Citrobacter", "Enterococcus", "Bifidobacterium",
    "Lactobacillus", "Lactococcus", "Streptococcus", "Veillonella", "Hafnia", "Proteus", "Morganella",
    "Clostridium", "Clostridioides"}}
# richness prior: skin, nasal and vaginal samples hold far fewer species than adult stool (or oral) samples
RICHNESS_W = {"stool": 0.0, "oralcavity": 0.0, "skin": -0.03, "vagina": -0.05, "nasalcavity": -0.03}


# ---------------------------------------------------------------- dominance units (hidden layer)
# unit = relu(x_s + DOM_T): positive only when species s makes up more than ~10**-DOM_T of the sample.
# Votes go to the class(es) where that species dominates.
DOM_T = 2.0
DOMINANT = {
    # oral
    "Streptococcus_mitis": {"oralcavity": 2.0}, "Streptococcus_oralis": {"oralcavity": 2.0},
    "Streptococcus_sanguinis": {"oralcavity": 2.0}, "Streptococcus_parasanguinis": {"oralcavity": 1.0},
    "Rothia_mucilaginosa": {"oralcavity": 2.0}, "Neisseria_subflava": {"oralcavity": 3.0},
    "Neisseria_flavescens": {"oralcavity": 3.0}, "Haemophilus_parainfluenzae": {"oralcavity": 1.5},
    "Prevotella_melaninogenica": {"oralcavity": 3.0}, "Veillonella_atypica": {"oralcavity": 1.0},
    "Gemella_haemolysans": {"oralcavity": 2.0}, "Gemella_sanguinis": {"oralcavity": 2.0},
    "Granulicatella_adiacens": {"oralcavity": 2.0}, "Fusobacterium_periodonticum": {"oralcavity": 3.0},
    "Actinomyces_graevenitzii": {"oralcavity": 2.0}, "Corynebacterium_matruchotii": {"oralcavity": 3.0},
    # skin
    "Cutibacterium_acnes": {"skin": 4.0, "nasalcavity": 2.5}, "Malassezia_restricta": {"skin": 4.0},
    "Malassezia_globosa": {"skin": 4.0}, "Staphylococcus_epidermidis": {"skin": 0.5, "nasalcavity": 0.5},
    "Staphylococcus_capitis": {"skin": 1.5}, "Staphylococcus_hominis": {"skin": 1.5},
    "Corynebacterium_tuberculostearicum": {"skin": 2.0, "nasalcavity": 2.0}, "Micrococcus_luteus": {"skin": 4.0},
    "Moraxella_osloensis": {"skin": 2.0}, "Lawsonella_clevelandensis": {"skin": 2.0},
    "Enhydrobacter_aerosaccus": {"skin": 2.0},
    # nasal
    "Dolosigranulum_pigrum": {"nasalcavity": 3.0}, "Corynebacterium_accolens": {"nasalcavity": 3.0},
    "Corynebacterium_pseudodiphtheriticum": {"nasalcavity": 3.0}, "Moraxella_catarrhalis": {"nasalcavity": 2.0},
    "Moraxella_nonliquefaciens": {"nasalcavity": 3.0}, "Staphylococcus_aureus": {"nasalcavity": 2.0, "skin": 0.5},
    # vagina
    "Lactobacillus_crispatus": {"vagina": 2.0}, "Lactobacillus_iners": {"vagina": 2.0},
    "Lactobacillus_jensenii": {"vagina": 2.0}, "Gardnerella_vaginalis": {"vagina": 2.0},
    # stool
    "Bacteroides_vulgatus": {"stool": 2.0}, "Bacteroides_fragilis": {"stool": 2.0},
    "Bacteroides_dorei": {"stool": 2.0}, "Bacteroides_uniformis": {"stool": 2.0},
    "Faecalibacterium_prausnitzii": {"stool": 2.0}, "Eubacterium_rectale": {"stool": 2.0},
    "Prevotella_copri": {"stool": 2.0}, "Bifidobacterium_longum": {"stool": 2.0},
    "Bifidobacterium_breve": {"stool": 2.0}, "Bifidobacterium_bifidum": {"stool": 1.5},
    "Escherichia_coli": {"stool": 2.0}, "Klebsiella_pneumoniae": {"stool": 1.5},
    "Enterococcus_faecalis": {"stool": 2.0}, "Enterococcus_faecium": {"stool": 1.5},
    "Akkermansia_muciniphila": {"stool": 2.0}, "Alistipes_putredinis": {"stool": 2.0},
    "Clostridium_perfringens": {"stool": 1.5}, "Enterobacter_cloacae_complex": {"stool": 1.5},
    "Klebsiella_oxytoca": {"stool": 1.5}, "Bacteroides_thetaiotaomicron": {"stool": 1.5},
}


def _species_tables(features):
    sp_idx = {}
    genus_of = {}
    for i, f in enumerate(features):
        parts = f.split("|")
        if len(parts) < 7:
            continue
        s = parts[6][3:]
        sp_idx[s] = i
        genus_of[s] = parts[5][3:]
    return sp_idx, genus_of


def class_markers(features):
    sp_idx, genus_of = _species_tables(features)
    oral = {}
    for s, g in genus_of.items():
        if g in ORAL_GENERA and s not in ORAL_EXCLUDE:
            oral[s] = ORAL_GENERA[g]
    oral.update(ORAL)
    skin = {}
    for s, g in genus_of.items():
        if g in SKIN_GENERA and s not in SKIN_EXCLUDE:
            skin[s] = SKIN_GENERA[g]
    for s, w in SKIN.items():
        skin[s] = w
    stool ={s: w * STOOL_SCALE for s, w in STOOL.items()}
    tables = {"stool": stool,"oralcavity": oral, "skin": skin, "vagina": VAGINA, "nasalcavity": NASAL}
    return tables, sp_idx


def build(features, classes):
    tables, sp_idx = class_markers(features)
    n = len(features)
    W0 = np.zeros((len(classes), n))
    b = np.zeros(len(classes))
    for c, name in enumerate(classes):
        tab = dict(tables[name])
        if name == "vagina":
            for s, w in tables["stool"].items():
                if s not in BV_SHARED:
                    tab[s] = tab.get(s, 0.0) - VAGINA_GUT_PENALTY * w
        if name in GUT_PENALTY:
            for s, w in tables["stool"].items():
                if s not in BV_SHARED and s not in FACULTATIVE:
                    tab[s] = tab.get(s, 0.0) - GUT_PENALTY[name] * w
        for s, w in tab.items():
            if s in sp_idx and w != 0:
                W0[c, sp_idx[s]] += w
        # z = x + 5  ->  W0 @ z = W0 @ x + 5 * sum(W0)
        b[c] = 5.0 * W0[c].sum() + BIAS[name]
    obs = features.index("observed_species")
    for c, name in enumerate(classes):
        W0[c, obs] += RICHNESS_W[name]
    units = [s for s in DOMINANT if s in sp_idx]
    H = len(units)
    assert 1 <= H <= 64
    W1 = np.zeros((H, n))
    b1 = np.full(H, DOM_T)
    W2 = np.zeros((len(classes), H))
    cpos = {name: c for c, name in enumerate(classes)}
    for h, s in enumerate(units):
        W1[h, sp_idx[s]] = 1.0
        for name, w in DOMINANT[s].items():
            W2[cpos[name], h] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
