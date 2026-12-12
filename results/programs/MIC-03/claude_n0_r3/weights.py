"""Hand-written body-site classifier (stool / oral cavity / skin / vagina / nasal cavity).

Every species gets a hand-assigned "habitat affinity" per body site, from published knowledge of the
human microbiome (HMP 2012, Tett 2017 skin, Ravel 2011 / CST vaginal types, HOMD oral taxa, ...).
The logit of a site is  sum_species affinity * (x + 5)  (x + 5 = 0 for an undetected species,
~1 at 0.01 % abundance, ~4 at 10 %, 5 at 100 %), so both presence and abundance count.
Gut taxa additionally count against every non-stool site.
"""
import numpy as np

STOOL, ORAL, SKIN, VAGINA, NASAL = range(5)

# ---------------------------------------------------------------------------------------------
# Gut (stool) genera: affinity stool +1 and a penalty for all other sites.
GUT_GENERA = set("""
Methanobrevibacter Methanosphaera Methanobacterium Candidatus_Methanomethylophilus Methanomassiliicoccus
Methanomassiliicoccales_unclassified
Bacteroides Mediterranea Barnesiella Coprobacter Butyricimonas Odoribacter Alistipes Rikenella Parabacteroides
Paraprevotella Muribaculaceae_unclassified Muribaculum Dysgonomonas Porphyromonadaceae_unclassified
Akkermansia Faecalibacterium Roseburia Ruminococcus Ruminococcaceae_unclassified Blautia Dorea Coprococcus
Anaerostipes Fusicatenibacter Lachnospira Lachnoclostridium Hungatella Oscillibacter Flavonifractor
Pseudoflavonifractor Gemmiger Subdoligranulum Agathobaculum Butyricicoccus Intestinimonas Lawsonibacter
Monoglobus Anaeromassilibacillus Anaerotruncus Ruthenibacterium Firmicutes_unclassified Clostridiales_unclassified
Collinsella Enorma Adlercreutzia Asaccharobacter Eggerthella Gordonibacter Enterorhabdus Denitrobacterium
Holdemanella Holdemania Erysipelatoclostridium Coprobacillus Catenibacterium Turicibacter Dielma Faecalitalea
Faecalicoccus Absiella Candidatus_Stoquefichus Massiliomicrobiota Faecalibaculum Ileibacterium Sharpea
Phascolarctobacterium Megamonas Mitsuokella Acidaminococcus Allisonella
Sutterella Parasutterella Turicimonas Bilophila Desulfovibrio Desulfovibrionaceae_unclassified Oxalobacter
Victivallis Intestinibacter Romboutsia Terrisporobacter Clostridioides Paraclostridium Paeniclostridium
Christensenella Catabacter Marvinbryantia Eisenbergiella Faecalicatena Tyzzerella Sellimonas Butyrivibrio
Lactonifactor Anaerofustis Anaerotignum Harryflintia Acetatifactor Anaerofilum Hydrogenoanaerobacterium
Robinsoniella Murimonas Cellulosilyticum Anaerosporobacter Anaerocolumna Eubacteriaceae_unclassified
Escherichia Klebsiella Enterobacter Citrobacter Raoultella Kluyvera Proteus Morganella Hafnia Providencia
Salmonella Cronobacter Pluralibacter Atlantibacter Leclercia Yokenella Kosakonia Lelliottia Cedecea
Enterococcus Clostridium Cloacibacillus Pyramidobacter Synergistes Mucispirillum Elusimicrobium
Candidatus_Gastranaerophilales_unclassified Succinatimonas Anaerobiospirillum Lactococcus Leuconostoc Weissella
Pediococcus Blastocystis Entamoeba Giardia Cryptosporidium Brachyspira Coprothermobacter Mogibacterium_NOT
""".split())
GUT_GENERA.discard("Mogibacterium_NOT")

# Genera with strong affinity for one or more sites (genus-level defaults)
GENUS = {
    # ---- oral cavity
    "Actinomyces": {ORAL: 1.0}, "Rothia": {ORAL: 1.2}, "Scardovia": {ORAL: 1.2}, "Parascardovia": {ORAL: 1.0},
    "Olsenella": {ORAL: 0.8}, "Porphyromonas": {ORAL: 1.2}, "Alloprevotella": {ORAL: 1.2},
    "Tannerella": {ORAL: 1.3}, "Bergeyella": {ORAL: 1.2}, "Capnocytophaga": {ORAL: 1.3},
    "Gemella": {ORAL: 1.2}, "Granulicatella": {ORAL: 1.3}, "Abiotrophia": {ORAL: 1.2},
    "Streptococcus": {ORAL: 1.0}, "Fusobacterium": {ORAL: 0.8}, "Leptotrichia": {ORAL: 1.4},
    "Selenomonas": {ORAL: 1.3}, "Centipeda": {ORAL: 1.2}, "Veillonella": {ORAL: 0.8, STOOL: 0.3},
    "Oribacterium": {ORAL: 1.3}, "Stomatobaculum": {ORAL: 1.3}, "Lachnoanaerobaculum": {ORAL: 1.3},
    "Catonella": {ORAL: 1.3}, "Johnsonella": {ORAL: 1.3}, "Shuttleworthia": {ORAL: 1.2},
    "Clostridiales_Family_XIII_Incertae_Sedis_unclassified": {ORAL: 1.2}, "Mogibacterium": {ORAL: 1.0},
    "Filifactor": {ORAL: 1.3}, "Peptostreptococcus": {ORAL: 0.8}, "Solobacterium": {ORAL: 0.9},
    "Bulleidia": {ORAL: 0.8}, "Neisseria": {ORAL: 1.3}, "Kingella": {ORAL: 1.3}, "Eikenella": {ORAL: 1.3},
    "Simonsiella": {ORAL: 1.2}, "Morococcus": {ORAL: 1.2}, "Lautropia": {ORAL: 1.4}, "Cardiobacterium": {ORAL: 1.3},
    "Haemophilus": {ORAL: 1.2}, "Aggregatibacter": {ORAL: 1.3}, "Campylobacter": {ORAL: 0.9},
    "Treponema": {ORAL: 1.2}, "Bacteroidetes_unclassified": {ORAL: 1.2}, "Pseudopropionibacterium": {ORAL: 1.2},
    "Anaeroglobus": {ORAL: 1.0}, "Desulfobulbus": {ORAL: 1.0}, "Fretibacterium": {ORAL: 1.2},
    "Jonquetella": {ORAL: 0.8}, "Prevotella": {ORAL: 0.8}, "Megasphaera": {STOOL: 0.5},
    "Dialister": {STOOL: 0.6}, "Parvimonas": {ORAL: 0.7, VAGINA: 0.4}, "Eubacterium": {STOOL: 1.0},
    # ---- vagina
    "Gardnerella": {VAGINA: 2.5}, "Sneathia": {VAGINA: 2.5}, "Mobiluncus": {VAGINA: 2.2},
    "Mageeibacillus": {VAGINA: 2.5}, "Ureaplasma": {VAGINA: 2.0}, "Alloscardovia": {VAGINA: 1.0},
    "Varibaculum": {VAGINA: 1.0}, "Actinotignum": {VAGINA: 0.5, SKIN: 0.3}, "Aerococcus": {VAGINA: 0.6},
    "Facklamia": {VAGINA: 0.5, SKIN: 0.4}, "Veillonellaceae_unclassified": {VAGINA: 2.0},
    "Bacteroidales_unclassified": {VAGINA: 2.0}, "Tissierellia_unclassified": {VAGINA: 1.5},
    "Anaerococcus": {VAGINA: 0.5, SKIN: 0.5}, "Peptoniphilus": {VAGINA: 0.5, SKIN: 0.5},
    "Finegoldia": {VAGINA: 0.5, SKIN: 0.6},
    # ---- skin / nose
    "Cutibacterium": {SKIN: 1.2, NASAL: 1.0}, "Propionibacteriaceae_unclassified": {SKIN: 0.6},
    "Malassezia": {SKIN: 2.2, NASAL: 0.3}, "Staphylococcus": {SKIN: 0.9, NASAL: 0.4},
    "Corynebacterium": {SKIN: 1.0, NASAL: 0.7}, "Micrococcus": {SKIN: 1.4, NASAL: 0.3},
    "Kocuria": {SKIN: 1.2}, "Kytococcus": {SKIN: 1.2}, "Dermacoccus": {SKIN: 1.4}, "Brevibacterium": {SKIN: 1.1},
    "Brachybacterium": {SKIN: 1.0}, "Dermabacter": {SKIN: 1.1}, "Janibacter": {SKIN: 0.8},
    "Lawsonella": {SKIN: 1.4, NASAL: 0.8}, "Enhydrobacter": {SKIN: 1.5}, "Acinetobacter": {SKIN: 0.9},
    "Psychrobacter": {SKIN: 0.9}, "Paracoccus": {SKIN: 1.0}, "Moraxella": {SKIN: 0.6, NASAL: 1.0},
    "Dolosigranulum": {NASAL: 3.0, SKIN: 0.3}, "Alloiococcus": {SKIN: 2.0, NASAL: 0.5},
    "Pseudomonas": {SKIN: 0.6}, "Stenotrophomonas": {SKIN: 0.5}, "Pantoea": {SKIN: 0.5},
    "Dietzia": {SKIN: 0.7}, "Gordonia": {SKIN: 0.6}, "Rhodococcus": {SKIN: 0.6}, "Williamsia": {SKIN: 0.7},
    "Tsukamurella": {SKIN: 0.6}, "Arthrobacter": {SKIN: 0.6}, "Microbacterium": {SKIN: 0.6},
    "Methylobacterium": {SKIN: 0.8}, "Methylorubrum": {SKIN: 0.8}, "Sphingomonas": {SKIN: 0.7},
    "Roseomonas": {SKIN: 0.8}, "Deinococcus": {SKIN: 0.7}, "Brevundimonas": {SKIN: 0.6},
    "Kurthia": {SKIN: 0.5}, "Exiguobacterium": {SKIN: 0.5}, "Macrococcus": {SKIN: 0.5},
    "Jeotgalicoccus": {SKIN: 0.5}, "Salinicoccus": {SKIN: 0.5},
}

SPECIES = {
    # ---- oral / gut shared or reassigned
    "Actinomyces_europaeus": {VAGINA: 0.5, SKIN: 0.3}, "Actinomyces_neuii": {VAGINA: 0.6, SKIN: 0.5},
    "Actinomyces_radingae": {SKIN: 0.5}, "Actinomyces_turicensis": {VAGINA: 0.6, SKIN: 0.3},
    "Actinomyces_urogenitalis": {VAGINA: 1.0}, "Actinomyces_hongkongensis": {VAGINA: 0.5},
    "Actinomyces_odontolyticus": {ORAL: 1.2, STOOL: 0.1},
    "Rothia_mucilaginosa": {ORAL: 1.2, NASAL: 0.3, STOOL: 0.2},
    "Rothia_aeria": {ORAL: 1.0, NASAL: 0.3},
    "Bifidobacterium_dentium": {ORAL: 0.6, STOOL: 0.6},
    "Atopobium_parvulum": {ORAL: 1.3}, "Atopobium_rimae": {ORAL: 1.3},
    "Atopobium_vaginae": {VAGINA: 2.5}, "Atopobium_deltae": {VAGINA: 0.8}, "Atopobium_minutum": {VAGINA: 0.5},
    "Olsenella_scatoligenes": {STOOL: 0.8},
    "Porphyromonas_asaccharolytica": {VAGINA: 0.9, SKIN: 0.3}, "Porphyromonas_uenonis": {VAGINA: 1.2},
    "Porphyromonas_somerae": {VAGINA: 0.6, SKIN: 0.6}, "Porphyromonas_bennonis": {SKIN: 0.6},
    "Porphyromonas_cangingivalis": {ORAL: 0.3}, "Porphyromonas_canoris": {ORAL: 0.3},
    "Porphyromonas_crevioricanis": {ORAL: 0.3}, "Porphyromonas_gingivicanis": {ORAL: 0.3},
    "Porphyromonas_gulae": {ORAL: 0.5}, "Porphyromonas_macacae": {ORAL: 0.3},
    "Capnocytophaga_canimorsus": {ORAL: 0.3}, "Capnocytophaga_canis": {ORAL: 0.3},
    "Capnocytophaga_cynodegmi": {ORAL: 0.3},
    # Streptococcus: gut / dairy / vaginal / nasal ones
    "Streptococcus_salivarius": {ORAL: 0.9, STOOL: 0.5}, "Streptococcus_salivarius_CAG_79": {STOOL: 0.8},
    "Streptococcus_vestibularis": {ORAL: 1.0, STOOL: 0.2}, "Streptococcus_thermophilus": {STOOL: 1.0},
    "Streptococcus_parasanguinis": {ORAL: 1.0, STOOL: 0.2},
    "Streptococcus_anginosus_group": {ORAL: 0.6, STOOL: 0.3, VAGINA: 0.2},
    "Streptococcus_milleri": {ORAL: 0.6, STOOL: 0.2},
    "Streptococcus_gallolyticus": {STOOL: 1.0}, "Streptococcus_infantarius": {STOOL: 0.8},
    "Streptococcus_lutetiensis": {STOOL: 1.0}, "Streptococcus_pasteurianus": {STOOL: 1.0},
    "Streptococcus_equinus": {STOOL: 1.0}, "Streptococcus_macedonicus": {STOOL: 0.7},
    "Streptococcus_agalactiae": {VAGINA: 1.2, STOOL: 0.4}, "Streptococcus_urinalis": {VAGINA: 0.5},
    "Streptococcus_pneumoniae": {ORAL: 0.6, NASAL: 1.0}, "Streptococcus_pyogenes": {ORAL: 0.5, SKIN: 0.4},
    "Streptococcus_canis": {SKIN: 0.3}, "Streptococcus_suis": {ORAL: 0.2}, "Streptococcus_uberis": {STOOL: 0.2},
    "Streptococcus_parauberis": {}, "Streptococcus_criceti": {},
    "Streptococcus_sp_NLAE_zl_C503": {STOOL: 0.5},
    # Fusobacterium
    "Fusobacterium_nucleatum": {ORAL: 1.2}, "Fusobacterium_periodonticum": {ORAL: 1.4},
    "Fusobacterium_hwasookii": {ORAL: 1.3}, "Fusobacterium_sp_oral_taxon_370": {ORAL: 1.3},
    "Fusobacterium_mortiferum": {STOOL: 1.0}, "Fusobacterium_varium": {STOOL: 1.0},
    "Fusobacterium_ulcerans": {STOOL: 1.0}, "Fusobacterium_sp_CAG_439": {STOOL: 1.0},
    "Fusobacterium_necrophorum": {ORAL: 0.4}, "Fusobacterium_gonidiaformans": {VAGINA: 0.5},
    "Fusobacterium_equinum": {ORAL: 0.3}, "Fusobacterium_naviforme": {ORAL: 0.5},
    "Fusobacterium_necrogenes": {STOOL: 0.5},
    # Veillonella / Megasphaera / Dialister
    "Veillonella_rogosae": {ORAL: 1.0}, "Veillonella_denticariosi": {ORAL: 1.0},
    "Veillonella_tobetsuensis": {ORAL: 1.0}, "Veillonella_infantium": {ORAL: 0.8, STOOL: 0.3},
    "Veillonella_sp_CAG_933": {STOOL: 0.8}, "Veillonella_montpellierensis": {VAGINA: 0.6},
    "Veillonella_criceti": {}, "Veillonella_rodentium": {ORAL: 0.3}, "Veillonella_seminalis": {VAGINA: 0.4},
    "Megasphaera_micronuciformis": {ORAL: 1.2}, "Megasphaera_sp_BV3C16_1": {VAGINA: 2.2},
    "Megasphaera_sp_MJR8396C": {VAGINA: 0.8}, "Megasphaera_sp_DISK_18": {STOOL: 0.3},
    "Dialister_pneumosintes": {ORAL: 1.2}, "Dialister_micraerophilus": {VAGINA: 1.5},
    "Dialister_invisus": {STOOL: 0.8, ORAL: 0.3},
    # Prevotella
    "Prevotella_copri": {STOOL: 1.2}, "Prevotella_stercorea": {STOOL: 1.0},
    "Prevotella_bivia": {VAGINA: 2.0}, "Prevotella_amnii": {VAGINA: 2.2}, "Prevotella_timonensis": {VAGINA: 2.0},
    "Prevotella_disiens": {VAGINA: 1.5}, "Prevotella_colorans": {VAGINA: 1.5}, "Prevotella_corporis": {VAGINA: 1.0},
    "Prevotella_buccalis": {VAGINA: 1.2, ORAL: 0.3}, "Prevotella_bergensis": {VAGINA: 0.6, SKIN: 0.4},
    "Prevotella_sp_S7_1_8": {VAGINA: 0.5},
    "Prevotella_melaninogenica": {ORAL: 1.4}, "Prevotella_histicola": {ORAL: 1.3}, "Prevotella_pallens": {ORAL: 1.3},
    "Prevotella_salivae": {ORAL: 1.3}, "Prevotella_jejuni": {ORAL: 1.3}, "Prevotella_nigrescens": {ORAL: 1.2},
    "Prevotella_veroralis": {ORAL: 1.3}, "Prevotella_oris": {ORAL: 1.2}, "Prevotella_denticola": {ORAL: 1.2},
    "Prevotella_oulorum": {ORAL: 1.2}, "Prevotella_intermedia": {ORAL: 1.2}, "Prevotella_loescheii": {ORAL: 1.2},
    "Prevotella_shahii": {ORAL: 1.2}, "Prevotella_oralis": {ORAL: 1.2}, "Prevotella_maculosa": {ORAL: 1.2},
    "Prevotella_multiformis": {ORAL: 1.2}, "Prevotella_enoeca": {ORAL: 1.2}, "Prevotella_dentalis": {ORAL: 1.2},
    "Prevotella_buccae": {ORAL: 1.2}, "Prevotella_baroniae": {ORAL: 1.2}, "Prevotella_micans": {ORAL: 1.2},
    "Prevotella_marshii": {ORAL: 1.2}, "Prevotella_saccharolytica": {ORAL: 1.2}, "Prevotella_scopos": {ORAL: 1.2},
    "Prevotella_fusca": {ORAL: 1.2}, "Prevotella_multisaccharivorax": {ORAL: 1.2},
    "Prevotella_pleuritidis": {ORAL: 1.0}, "Prevotella_sp_F0091": {ORAL: 1.0},
    # Prevotella "CAG"/unnamed gut bins
    "Prevotella_sp_AM42_24": {STOOL: 1.0}, "Prevotella_sp_885": {STOOL: 0.7}, "Prevotella_sp_MGM2": {STOOL: 0.5},
    "Prevotella_sp_P3_122": {STOOL: 0.5},
    # Campylobacter
    "Campylobacter_concisus": {ORAL: 1.2, STOOL: 0.2}, "Campylobacter_showae": {ORAL: 1.3},
    "Campylobacter_gracilis": {ORAL: 1.3}, "Campylobacter_rectus": {ORAL: 1.3}, "Campylobacter_curvus": {ORAL: 0.8},
    "Campylobacter_ureolyticus": {VAGINA: 0.6, SKIN: 0.4}, "Campylobacter_hominis": {STOOL: 1.0},
    "Campylobacter_jejuni": {STOOL: 1.0}, "Campylobacter_coli": {STOOL: 1.0}, "Campylobacter_upsaliensis": {STOOL: 0.8},
    "Campylobacter_fetus": {STOOL: 0.5}, "Campylobacter_hyointestinalis": {STOOL: 0.5},
    "Campylobacter_mucosalis": {STOOL: 0.3},
    # Treponema (gut ones of non-industrialised people)
    "Treponema_succinifaciens": {STOOL: 1.2}, "Treponema_berlinense": {STOOL: 1.2}, "Treponema_porcinum": {STOOL: 1.0},
    "Treponema_saccharophilum": {STOOL: 0.8},
    # Haemophilus / Neisseria
    "Haemophilus_parainfluenzae": {ORAL: 1.2, STOOL: 0.3, NASAL: 0.2},
    "Haemophilus_influenzae": {ORAL: 0.7, NASAL: 1.0}, "Haemophilus_aegyptius": {ORAL: 0.5, NASAL: 0.5},
    "Haemophilus_haemoglobinophilus": {ORAL: 0.3},
    "Neisseria_animaloris": {ORAL: 0.3}, "Neisseria_canis": {ORAL: 0.3}, "Neisseria_dumasiana": {ORAL: 0.3},
    "Neisseria_zoodegmatis": {ORAL: 0.3}, "Neisseria_weaveri": {ORAL: 0.3}, "Neisseria_shayeganii": {ORAL: 0.5},
    "Neisseria_gonorrhoeae": {VAGINA: 0.5, ORAL: 0.5}, "Neisseria_meningitidis": {ORAL: 0.8, NASAL: 0.6},
    "Neisseria_lactamica": {ORAL: 0.8, NASAL: 0.5},
    "Kingella_kingae": {ORAL: 1.0, NASAL: 0.3}, "Kingella_potus": {ORAL: 0.5},
    # Clostridiales oral
    "Peptostreptococcus_stomatis": {ORAL: 1.3}, "Peptostreptococcus_anaerobius": {ORAL: 0.4, VAGINA: 0.4, STOOL: 0.3},
    "Peptostreptococcus_sp_MV1": {VAGINA: 0.4},
    "Parvimonas_micra": {ORAL: 0.8, VAGINA: 0.4, STOOL: 0.2}, "Parvimonas_sp_KA00067": {VAGINA: 1.2},
    "Parvimonas_sp_oral_taxon_110": {ORAL: 1.2}, "Parvimonas_sp_oral_taxon_393": {ORAL: 1.2},
    "Lachnospiraceae_bacterium_oral_taxon_096": {ORAL: 1.2},
    "Eubacterium_rectale": {STOOL: 1.3},
    "Bacteroides_pectinophilus": {STOOL: 1.0},
    "Eubacterium_limosum": {STOOL: 0.8}, "Eubacterium_callanderi": {STOOL: 0.8},
    "Eubacterium_maltosivorans": {STOOL: 0.6}, "Eubacterium_pyruvativorans": {STOOL: 0.5},
    "Solobacterium_moorei": {ORAL: 1.2},
    "Bulleidia_extructa": {ORAL: 1.0},
    "Gemella_asaccharolytica": {VAGINA: 0.8}, "Gemella_bergeri": {ORAL: 1.0},
    "Propionibacterium_acidifaciens": {ORAL: 1.3}, "Propionibacterium_sp_oral_taxon_192": {ORAL: 1.3},
    "Propionibacterium_freudenreichii": {STOOL: 0.6},
    "Actinobaculum_sp_oral_taxon_183": {ORAL: 1.2}, "Actinobaculum_massiliense": {VAGINA: 0.4, SKIN: 0.3},
    "Mycoplasma_hominis": {VAGINA: 2.0},
    "Candida_albicans": {STOOL: 0.3, ORAL: 0.3, VAGINA: 0.3}, "Candida_dubliniensis": {ORAL: 0.3},
    "Candida_parapsilosis": {SKIN: 0.3, STOOL: 0.3}, "Saccharomyces_cerevisiae": {STOOL: 0.6},
    # ---- vagina
    "Lactobacillus_crispatus": {VAGINA: 2.2, STOOL: 0.1}, "Lactobacillus_iners": {VAGINA: 2.6},
    "Lactobacillus_jensenii": {VAGINA: 2.3}, "Lactobacillus_gasseri": {VAGINA: 1.5, STOOL: 0.4},
    "Lactobacillus_paragasseri": {VAGINA: 1.0, STOOL: 0.4}, "Lactobacillus_vaginalis": {VAGINA: 1.2, STOOL: 0.3},
    "Lactobacillus_coleohominis": {VAGINA: 1.2}, "Lactobacillus_johnsonii": {STOOL: 0.6, VAGINA: 0.3},
    "Lactobacillus_mucosae": {STOOL: 0.6, VAGINA: 0.3},
    "Aerococcus_christensenii": {VAGINA: 2.0}, "Aerococcus_urinae": {VAGINA: 0.5, SKIN: 0.3},
    "Aerococcus_viridans": {SKIN: 0.5}, "Aerococcus_urinaeequi": {SKIN: 0.3}, "Aerococcus_sanguinicola": {VAGINA: 0.4},
    "Tissierellia_bacterium_KA00581": {VAGINA: 1.5}, "Bacteroides_coagulans": {VAGINA: 0.5, STOOL: 0.3},
    "Peptoniphilus_sp_BV3C26": {VAGINA: 1.4}, "Peptoniphilus_sp_DNF00840": {VAGINA: 1.4},
    "Peptoniphilus_lacrimalis": {VAGINA: 0.6, SKIN: 0.6, NASAL: 0.3},
    "Peptoniphilus_sp_HMSC062D09": {SKIN: 0.8}, "Peptoniphilus_sp_oral_taxon_386": {ORAL: 1.0},
    "Anaerococcus_vaginalis": {VAGINA: 0.8, SKIN: 0.6}, "Anaerococcus_tetradius": {VAGINA: 0.9, SKIN: 0.4},
    "Anaerococcus_octavius": {SKIN: 0.9, NASAL: 0.4, VAGINA: 0.2},
    "Anaerococcus_hydrogenalis": {VAGINA: 0.6, STOOL: 0.3},
    "Corynebacterium_glucuronolyticum": {VAGINA: 0.6, SKIN: 0.4},
    "Corynebacterium_genitalium": {SKIN: 0.8, VAGINA: 0.4}, "Corynebacterium_pseudogenitalium": {SKIN: 1.0},
    "Bifidobacterium_breve": {STOOL: 1.3, VAGINA: 0.3}, "Bifidobacterium_scardovii": {VAGINA: 0.5},
    # ---- nasal / skin specifics
    "Corynebacterium_accolens": {NASAL: 2.2, SKIN: 0.4}, "Corynebacterium_propinquum": {NASAL: 2.2, SKIN: 0.3},
    "Corynebacterium_pseudodiphtheriticum": {NASAL: 2.2, SKIN: 0.3},
    "Corynebacterium_kroppenstedtii": {NASAL: 1.2, SKIN: 0.6}, "Corynebacterium_tuberculostearicum": {SKIN: 1.0, NASAL: 1.0},
    "Corynebacterium_macginleyi": {NASAL: 1.0}, "Corynebacterium_otitidis": {SKIN: 1.4},
    "Corynebacterium_auriscanis": {SKIN: 0.6}, "Corynebacterium_mastitidis": {SKIN: 0.6},
    "Corynebacterium_simulans": {SKIN: 1.0, NASAL: 0.6}, "Corynebacterium_striatum": {SKIN: 1.0, NASAL: 0.6},
    "Corynebacterium_jeikeium": {SKIN: 1.2}, "Corynebacterium_amycolatum": {SKIN: 1.0},
    "Corynebacterium_matruchotii": {ORAL: 1.5}, "Corynebacterium_durum": {ORAL: 1.4},
    "Corynebacterium_diphtheriae": {NASAL: 0.5, ORAL: 0.3},
    "Corynebacterium_glutamicum": {SKIN: 0.4}, "Corynebacterium_callunae": {SKIN: 0.4},
    "Corynebacterium_efficiens": {SKIN: 0.4}, "Corynebacterium_casei": {SKIN: 0.5, STOOL: 0.2},
    "Corynebacterium_variabile": {SKIN: 0.5}, "Corynebacterium_vitaeruminis": {SKIN: 0.4},
    "Cutibacterium_acnes": {SKIN: 1.3, NASAL: 1.1}, "Cutibacterium_granulosum": {SKIN: 1.4, NASAL: 0.6},
    "Cutibacterium_avidum": {SKIN: 1.2, NASAL: 0.4}, "Propionibacterium_humerusii": {SKIN: 1.3, NASAL: 0.9},
    "Propionibacterium_namnetense": {SKIN: 0.8, NASAL: 0.5},
    "Malassezia_pachydermatis": {SKIN: 1.0},
    "Staphylococcus_epidermidis": {SKIN: 1.1, NASAL: 1.1, STOOL: 0.1},
    "Staphylococcus_capitis": {SKIN: 1.5, NASAL: 0.6}, "Staphylococcus_hominis": {SKIN: 1.5, NASAL: 0.4},
    "Staphylococcus_haemolyticus": {SKIN: 0.9, NASAL: 0.3, STOOL: 0.5},
    "Staphylococcus_aureus": {SKIN: 0.9, NASAL: 1.2}, "Staphylococcus_argenteus": {SKIN: 0.5, NASAL: 0.6},
    "Staphylococcus_schweitzeri": {SKIN: 0.5, NASAL: 0.5},
    "Staphylococcus_warneri": {SKIN: 1.2}, "Staphylococcus_lugdunensis": {SKIN: 1.0, NASAL: 0.6},
    "Staphylococcus_pettenkoferi": {SKIN: 1.3}, "Staphylococcus_auricularis": {SKIN: 1.6},
    "Staphylococcus_saprophyticus": {SKIN: 0.8, VAGINA: 0.2}, "Staphylococcus_cohnii": {SKIN: 1.1},
    "Staphylococcus_caprae": {SKIN: 1.0}, "Staphylococcus_simulans": {SKIN: 0.8},
    "Staphylococcus_pasteuri": {SKIN: 0.8}, "Staphylococcus_devriesei": {SKIN: 0.8},
    "Moraxella_catarrhalis": {NASAL: 2.0, ORAL: 0.3}, "Moraxella_nonliquefaciens": {NASAL: 2.4},
    "Moraxella_lincolnii": {NASAL: 1.6}, "Moraxella_lacunata": {NASAL: 1.0, SKIN: 0.3},
    "Moraxella_osloensis": {SKIN: 1.5, NASAL: 0.3}, "Moraxella_atlantae": {SKIN: 0.6},
    "Moraxella_canis": {SKIN: 0.4}, "Moraxella_sp_VT_16_12": {SKIN: 0.6},
    "Micrococcus_luteus": {SKIN: 1.6, NASAL: 0.3},
    "Kocuria_rhizophila": {SKIN: 1.2}, "Kocuria_kristinae": {SKIN: 1.2}, "Kocuria_palustris": {SKIN: 1.1},
    "Acinetobacter_baumannii": {SKIN: 0.5}, "Acinetobacter_johnsonii": {SKIN: 1.1},
    "Acinetobacter_lwoffii": {SKIN: 1.1}, "Acinetobacter_radioresistens": {SKIN: 1.1},
    "Paracoccus_yeei": {SKIN: 1.2}, "Paracoccus_sanguinis": {SKIN: 1.0},
    "Brevibacterium_casei": {SKIN: 1.2}, "Brevibacterium_mcbrellneri": {SKIN: 1.2},
    "Brevibacterium_paucivorans": {SKIN: 1.2}, "Brevibacterium_ravenspurgense": {SKIN: 1.2},
    "Kytococcus_sedentarius": {SKIN: 1.4}, "Dermacoccus_nishinomiyaensis": {SKIN: 1.5},
    "Dermabacter_hominis": {SKIN: 1.3}, "Alloiococcus_otitis": {SKIN: 2.0, NASAL: 0.5},
    # ---- strong gut hallmarks (also of infants / antibiotic-treated / preterm stool)
    "Escherichia_coli": {STOOL: 2.0}, "Klebsiella_pneumoniae": {STOOL: 2.0}, "Klebsiella_oxytoca": {STOOL: 2.0},
    "Klebsiella_michiganensis": {STOOL: 2.0}, "Klebsiella_variicola": {STOOL: 2.0},
    "Klebsiella_quasipneumoniae": {STOOL: 2.0}, "Klebsiella_aerogenes": {STOOL: 1.5},
    "Enterobacter_cloacae_complex": {STOOL: 2.0}, "Citrobacter_freundii": {STOOL: 1.5},
    "Citrobacter_koseri": {STOOL: 1.5}, "Proteus_mirabilis": {STOOL: 1.2},
    "Enterococcus_faecalis": {STOOL: 2.0}, "Enterococcus_faecium": {STOOL: 2.0},
    "Enterococcus_avium": {STOOL: 1.5}, "Enterococcus_gallinarum": {STOOL: 1.2},
    "Enterococcus_casseliflavus": {STOOL: 1.2}, "Enterococcus_durans": {STOOL: 1.2},
    "Enterococcus_hirae": {STOOL: 1.2}, "Enterococcus_raffinosus": {STOOL: 1.2},
    "Clostridium_perfringens": {STOOL: 2.0}, "Clostridium_neonatale": {STOOL: 2.0},
    "Clostridium_paraputrificum": {STOOL: 1.8}, "Clostridium_butyricum": {STOOL: 1.8},
    "Clostridium_tertium": {STOOL: 1.5}, "Clostridioides_difficile": {STOOL: 1.8},
    "Bifidobacterium_longum": {STOOL: 1.8}, "Bifidobacterium_bifidum": {STOOL: 1.6},
    "Bifidobacterium_adolescentis": {STOOL: 1.5}, "Bifidobacterium_pseudocatenulatum": {STOOL: 1.5},
    "Bifidobacterium_catenulatum": {STOOL: 1.4}, "Bifidobacterium_angulatum": {STOOL: 1.3},
    "Bifidobacterium_animalis": {STOOL: 1.3}, "Bifidobacterium_kashiwanohense": {STOOL: 1.2},
    "Bacteroides_fragilis": {STOOL: 1.5}, "Bacteroides_vulgatus": {STOOL: 1.5}, "Bacteroides_uniformis": {STOOL: 1.5},
    "Faecalibacterium_prausnitzii": {STOOL: 1.5}, "Akkermansia_muciniphila": {STOOL: 1.3},
    "Lactobacillus_rhamnosus": {STOOL: 1.0}, "Lactobacillus_reuteri": {STOOL: 0.8},
    "Lactobacillus_plantarum": {STOOL: 0.8}, "Lactobacillus_fermentum": {STOOL: 0.6, VAGINA: 0.2},
    "Lactobacillus_salivarius": {STOOL: 0.6, ORAL: 0.3}, "Lactobacillus_ruminis": {STOOL: 1.0},
    "Lactobacillus_acidophilus": {STOOL: 0.8}, "Lactobacillus_delbrueckii": {STOOL: 0.6, VAGINA: 0.2},
    "Lactobacillus_helveticus": {STOOL: 0.6}, "Lactobacillus_sakei": {STOOL: 0.5},
    "Lactobacillus_curvatus": {STOOL: 0.5}, "Lactobacillus_brevis": {STOOL: 0.5},
    "Lactobacillus_casei": {STOOL: 0.8}, "Lactobacillus_paracasei": {STOOL: 0.8},
    "Lactobacillus_amylovorus": {STOOL: 0.8}, "Lactobacillus_oris": {ORAL: 0.6, STOOL: 0.3},
    "Lactobacillus_antri": {STOOL: 0.4}, "Lactobacillus_gastricus": {STOOL: 0.4},
    "Lactobacillus_rogosae": {STOOL: 0.6},
}

# species-level entries that should be treated as "pure gut" (penalised for other sites)
GUT_SPECIES = {k for k, v in SPECIES.items() if set(v) == {STOOL} and v[STOOL] >= 1.0}

# environmental / skin-surface lineages (default if nothing more specific applies)
ENV_ORDERS_ACTINO_EXCLUDE = {"o__Bifidobacteriales", "o__Coriobacteriales", "o__Eggerthellales"}
ENV_ALPHA_BETA_GUT = {"Sutterella", "Parasutterella", "Turicimonas", "Oxalobacter"}

BIAS = np.array([5.0, 0.0, 0.0, 0.0, -2.0])   # stool is ~92 % of samples: it wins ties
# weight against gut taxa for the non-stool sites (vaginal samples almost never carry gut anaerobes,
# while rectal swabs carry both gut taxa and Prevotella/Peptoniphilus/Anaerococcus)
GUT_PENALTY = {ORAL: 0.5, SKIN: 0.6, VAGINA: 1.0, NASAL: 0.6}


def affinity(lineage):
    p = lineage.split("|")
    if len(p) < 7:
        return {}, False
    phylum, cls, order, fam, genus, sp = p[1], p[2], p[3], p[4], p[5][3:], p[6][3:]
    aff = {}
    gut = False
    # higher-rank environmental defaults
    if phylum == "p__Actinobacteria" and order not in ENV_ORDERS_ACTINO_EXCLUDE:
        aff = {SKIN: 0.5, NASAL: 0.15}
    elif cls in ("c__Alphaproteobacteria", "c__Betaproteobacteria") and genus not in ENV_ALPHA_BETA_GUT:
        aff = {SKIN: 0.5, NASAL: 0.1}
    elif phylum == "p__Deinococcus_Thermus":
        aff = {SKIN: 0.5}
    elif fam in ("f__Bacillaceae", "f__Paenibacillaceae", "f__Planococcaceae", "f__Sphingobacteriaceae",
                 "f__Flavobacteriaceae", "f__Xanthomonadaceae", "f__Moraxellaceae", "f__Pseudomonadaceae"):
        aff = {SKIN: 0.4}
    if genus in GUT_GENERA:
        aff = {STOOL: 1.0}
        gut = True
    if genus in GENUS:
        aff = dict(GENUS[genus])
        gut = False
    if sp in SPECIES:
        aff = dict(SPECIES[sp])
        gut = sp in GUT_SPECIES or (genus in GUT_GENERA and set(aff) == {STOOL})
    return aff, gut


def build(features, classes):
    assert list(classes) == ["stool", "oralcavity", "skin", "vagina", "nasalcavity"]
    n = len(features)
    W0 = np.zeros((5, n))
    for i, f in enumerate(features):
        if not f.startswith("k__"):
            continue  # shannon_diversity / observed_species: unused
        aff, gut = affinity(f)
        for c, w in aff.items():
            W0[c, i] += w
        if gut:
            for c, pen in GUT_PENALTY.items():
                W0[c, i] -= pen
        else:
            # a clear site marker counts a little against stool
            site_max = max([aff.get(c, 0.0) for c in (ORAL, SKIN, VAGINA, NASAL)] + [0.0])
            if site_max >= 1.0 and aff.get(STOOL, 0.0) == 0.0:
                W0[STOOL, i] -= 0.2 * site_max
    # use (x + 5) as the per-species input: W0 @ (x + 5) = W0 @ x + 5 * rowsum(W0)
    b = BIAS + 5.0 * W0.sum(axis=1)
    return {"W0": W0, "b": b}
