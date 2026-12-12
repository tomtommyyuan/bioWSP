"""Hand-written body-site classifier for MetaPhlAn3 species profiles.

Every species gets a hand-set "site affinity" vector over (stool, oral, skin, vagina, nasal), from what is
known about where that species lives in/on the human body. The logit of a site is the sum, over species, of
affinity * (x + 5), i.e. a detected species contributes in proportion to its log-abundance above the
detection floor (x + 5 = 0 when absent, ~1 at 0.01 %, ~3 at 1 %, ~5 when dominant).
A positive stool bias makes stool (92 % of samples) the default when evidence is weak.
"""
import numpy as np

S, O, K, V, N = "stool", "oralcavity", "skin", "vagina", "nasalcavity"


def P(s=0.0, o=0.0, k=0.0, v=0.0, n=0.0):
    return {S: s, O: o, K: k, V: v, N: n}


# ---------------------------------------------------------------- genus defaults
GUT = P(s=1.0)
GUT_STRONG = P(s=1.5)
ORAL = P(o=1.2)
ORAL_STRONG = P(o=1.5)
ENV = P(k=0.35, n=0.15)          # environmental / low-biomass contaminants: mostly seen on skin
FOOD = P(s=0.3)
NONE = P()

GENUS = {}


def g(names, prof):
    for n_ in names.split():
        GENUS[n_] = prof


# gut anaerobes and other intestinal taxa
g("""Bacteroides Parabacteroides Barnesiella Coprobacter Butyricimonas Odoribacter Paraprevotella Mediterranea
Muribaculum Muribaculaceae Rikenella Roseburia Blautia Coprococcus Dorea Anaerostipes Fusicatenibacter Lachnospira
Lachnoclostridium Lachnospiraceae Eisenbergiella Faecalicatena Marvinbryantia Tyzzerella Sellimonas Hungatella
Butyrivibrio Eubacterium Ruminococcus Gemmiger Subdoligranulum Oscillibacter Flavonifractor Pseudoflavonifractor
Intestinimonas Anaerotruncus Anaeromassilibacillus Anaerofilum Agathobaculum Butyricicoccus Ruthenibacterium
Harryflintia Lawsonibacter Ruminococcaceae Clostridiales Firmicutes Christensenella Catabacter Coprobacillus
Erysipelatoclostridium Holdemanella Holdemania Catenibacterium Dielma Faecalicoccus Faecalitalea Absiella
Candidatus Massiliomicrobiota Turicibacter Intestinibacter Romboutsia Terrisporobacter Clostridioides
Paeniclostridium Phascolarctobacterium Acidaminococcus Megamonas Mitsuokella Dialister Collinsella Enorma
Eggerthella Gordonibacter Adlercreutzia Asaccharobacter Enterorhabdus Slackia Methanosphaera Methanomassiliicoccus
Methanomassiliicoccales Bilophila Desulfovibrio Desulfovibrionaceae Sutterella Parasutterella Oxalobacter
Succinatimonas Anaerobiospirillum Turicimonas Victivallis Elusimicrobium Brachyspira Cloacibacillus Clostridium
Anaerofustis Monoglobus Acetatifactor Murimonas Robinsoniella Anaerotignum Lactonifactor Eubacteriaceae
Peptostreptococcaceae Sarcina Butyribacterium Ileibacterium Faecalibaculum Allisonella Anaerosporobacter
Anaerocolumna Cellulosilyticum Acetivibrio Hydrogenoanaerobacterium Bacteroidetes Proteobacteria Lawsonia
Mucispirillum Peptococcus Sanguibacteroides Coprothermobacter Duodenibacillus""", GUT)
g("Faecalibacterium Alistipes Akkermansia Methanobrevibacter Blastocystis Entamoeba Giardia Cryptosporidium", GUT_STRONG)
g("Escherichia Klebsiella", P(s=2.0))
g("Enterobacter Citrobacter Bifidobacterium", P(s=1.5))
g("""Kluyvera Raoultella Proteus Morganella Providencia Hafnia Salmonella Cronobacter Pluralibacter Leclercia
Atlantibacter Yokenella Pseudocitrobacter Pseudescherichia Lelliottia Siccibacter Superficieibacter Phytobacter
Moellerella Edwardsiella Plesiomonas Obesumbacterium Cedecea Buttiauxella Yersinia""", P(s=0.8))
g("Enterococcus", P(s=1.0))
g("Kosakonia Pantoea Erwinia Mixta Tatumella Pectobacterium Dickeya Rahnella Ewingella Rouxiella Sodalis Serratia",
  P(s=0.3, k=0.2))
g("Helicobacter Dysgonomonas Cetobacterium Campylobacter Synergistes Pyrococcus Methanobacterium", P(s=0.6))
g("Lactobacillus", P(s=0.5))
g("""Weissella Leuconostoc Lactococcus Pediococcus Oenococcus Tetragenococcus Sharpea Saccharomyces Aspergillus
Propionibacterium Acetobacter Gluconobacter Gluconacetobacter Zymomonas Brochothrix Carnobacterium
Macrococcus Alkalibacterium Bavariicoccus""", FOOD)
g("""Aeromonas Vibrio Shewanella Photobacterium Pseudoalteromonas Aliivibrio Listeria Arcobacter Bacillus
Paenibacillus Lysinibacillus Brevibacillus Clavibacter Megasphaera""", P(s=0.3))

# oral taxa
g("""Actinomyces Actinobaculum Scardovia Parascardovia Rothia Alloprevotella Prevotella Porphyromonas Tannerella
Capnocytophaga Fusobacterium Leptotrichia Gemella Granulicatella Abiotrophia Oribacterium Lachnoanaerobaculum
Stomatobaculum Johnsonella Catonella Shuttleworthia Solobacterium Bulleidia Mogibacterium Filifactor
Peptoanaerobacter Parvimonas Selenomonas Centipeda Anaeroglobus Pseudoramibacter Haemophilus Aggregatibacter
Neisseria Kingella Eikenella Simonsiella Morococcus Cardiobacterium Lautropia Ottowia Treponema Fretibacterium
Jonquetella Pyramidobacter Desulfobulbus Desulfomicrobium Streptococcus Veillonella Atopobium Olsenella
Pseudopropionibacterium Tropheryma Eggerthia Bergeyella Clostridiales_Family_XIII_Incertae_Sedis Anaerolineaceae
Peptostreptococcus Criibacterium""", ORAL)
g("Neisseria Rothia Aggregatibacter Lautropia Kingella Eikenella Leptotrichia", ORAL_STRONG)
g("Pasteurella Rodentibacter Avibacterium", P(o=0.3))

# skin / nasal taxa
g("""Kocuria Dermacoccus Kytococcus Brevibacterium Dermabacter Janibacter Micrococcus Cutibacterium Malassezia
Lawsonella Alloiococcus Enhydrobacter Roseomonas Paracoccus Brachybacterium""", P(k=1.0, n=0.4))
g("Corynebacterium", P(k=0.6, n=0.6))
g("Staphylococcus", P(k=0.6, n=0.5))
g("Finegoldia Anaerococcus Peptoniphilus Helcococcus", P(s=0.1, k=0.35, v=0.35, n=0.35))
g("Dolosigranulum", P(n=2.5))
g("Moraxella", P(k=0.3, n=0.5))
g("""Acinetobacter Psychrobacter Pseudomonas Stenotrophomonas Methylobacterium Methylorubrum Sphingomonas Sphingobium
Sphingopyxis Novosphingobium Blastomonas Sphingomonadaceae Bradyrhizobium Brevundimonas Caulobacter Rhizobium
Agrobacterium Ensifer Mesorhizobium Phyllobacterium Ochrobactrum Bosea Aureimonas Devosia Ralstonia Delftia
Achromobacter Cupriavidus Burkholderia Paraburkholderia Comamonas Acidovorax Janthinobacterium Massilia Duganella
Herbaspirillum Variovorax Methylibium Xanthomonas Lysobacter Rhodanobacter Pseudoxanthomonas Luteimonas
Thermomonas Xanthomonadaceae Chryseobacterium Elizabethkingia Flavobacterium Pedobacter Sphingobacterium
Empedobacter Cloacibacterium Deinococcus Thermus Meiothermus Microbacterium Arthrobacter Pseudarthrobacter
Glutamicibacter Pseudoglutamicibacter Citricoccus Nesterenkonia Dietzia Gordonia Rhodococcus Mycobacterium
Mycolicibacterium Mycobacteroides Mycolicibacter Nocardia Nocardioides Williamsia Tsukamurella Knoellia Tetrasphaera
Ornithinimicrobium Serinicoccus Blastococcus Geodermatophilus Modestobacter Pseudonocardia Streptomyces Nocardiopsis
Curtobacterium Frigoribacterium Leifsonia Leucobacter Plantibacter Agreia Agrococcus Cryobacterium Cellulomonas
Cellulosimicrobium Sanguibacter Marmoricola Micropruina Microlunatus Friedmanniella Nakamurella Tessaracoccus
Actinomycetospora Amycolatopsis Prauserella Saccharopolyspora Antricoccus Georgenia Calidifontibacter Tersicoccus
Luteipulveratus Rubrobacter Patulibacter Thermoleophilum Kerstersia Advenella Alcaligenes Bordetella Pelistega
Orrella Oligella Leptothrix Paucibacter Tepidimonas Melaminivora Laribacter Microvirgula Vogesella
Methyloversatilis Methyloceanibacter Azorhizobium Starkeya Haematobacter Rhodobacter Rubellimicrobium Salipiger
Acidisphaera Acidocella Belnapia Azospirillum Skermanella Chelatococcus Dichotomicrobium Aquamicrobium
Hephaestia Hydrocarboniphaga Solimonas Halomonas Salinicola Immundisolibacter Thiohalorhabdus Alkanindiges
Perlucidibaca Agitococcus Rheinheimera Pararheinheimera Alkalilimnicola Exiguobacterium Jeotgalicoccus
Salinicoccus Kurthia Planomicrobium Solibacillus Sporosarcina Jeotgalibacillus Psychrobacillus Virgibacillus
Anoxybacillus Geobacillus Aneurinibacillus Planifilum Hydrogenibacillus Anaerobacillus Wohlfahrtiimonas
Sediminibacterium Chitinophagaceae Flavobacteriaceae Candidatus_Nitrosocosmicus Cryptococcus Arthrospira
Chlorogloea Chroococcidiopsis Crinalium Microcoleus Oscillatoria Synechococcus Tolypothrix Tychonema
Kouleothrix Roseiflexus Nitrolancea Fimbriiglobus Gemmata Paludisphaera Singulisphaera Nannocystis Leptospira
Hydrogenophilus Tepidiphilus Rickettsia Candidatus_Pelagibacter""", ENV)

# vaginal / urogenital taxa
g("Gardnerella", P(v=3.5))
g("Sneathia Mobiluncus Mageeibacillus Ureaplasma", P(v=2.5))
g("Varibaculum Propionimicrobium Actinotignum Aerococcus Facklamia Alloscardovia Dolosicoccus Eremococcus", P(v=0.5))
g("Candida", P(s=0.3, o=0.2, v=0.4))

# ---------------------------------------------------------------- species overrides
SP = {}


def sp(names, prof):
    for n_ in names.split():
        SP[n_] = prof


# gut
sp("""Bacteroides_vulgatus Bacteroides_fragilis Bacteroides_dorei Bacteroides_uniformis Bacteroides_ovatus
Bacteroides_thetaiotaomicron Eubacterium_rectale Prevotella_copri Ruminococcus_bromii Bacteroides_stercoris
Parabacteroides_distasonis Ruminococcus_gnavus Blautia_obeum Blautia_wexlerae Dorea_longicatena
Anaerostipes_hadrus Fusicatenibacter_saccharivorans Collinsella_aerofaciens Eubacterium_hallii
Roseburia_intestinalis Roseburia_inulinivorans Coprococcus_comes Dorea_formicigenerans Ruminococcus_torques
Eubacterium_eligens Lachnospira_pectinoschiza Bacteroides_caccae Methanobrevibacter_smithii
Bifidobacterium_longum Bifidobacterium_adolescentis Bifidobacterium_breve Bifidobacterium_bifidum
Bifidobacterium_pseudocatenulatum Clostridium_perfringens Clostridium_neonatale Clostridium_paraputrificum
Enterococcus_faecalis Enterococcus_faecium Klebsiella_pneumoniae Klebsiella_oxytoca Escherichia_coli
Enterobacter_cloacae_complex Klebsiella_variicola Klebsiella_michiganensis Klebsiella_quasipneumoniae
Clostridium_innocuum Erysipelatoclostridium_ramosum Hungatella_hathewayi Clostridium_symbiosum
Flavonifractor_plautii Clostridium_bolteae Eggerthella_lenta Akkermansia_muciniphila Clostridium_butyricum""",
   P(s=2.0))
sp("Prevotella_stercorea Prevotella_sp_AM42_24 Prevotella_sp_CAG_1031 Prevotella_sp_CAG_1058 Prevotella_sp_CAG_1092 "
   "Prevotella_sp_CAG_1124 Prevotella_sp_CAG_1185 Prevotella_sp_CAG_1320 Prevotella_sp_CAG_279 Prevotella_sp_CAG_485 "
   "Prevotella_sp_CAG_520 Prevotella_sp_CAG_5226 Prevotella_sp_CAG_617 Prevotella_sp_CAG_755 Prevotella_sp_CAG_873 "
   "Prevotella_sp_CAG_891 Prevotella_sp_CAG_924 Prevotella_sp_P3_122 Prevotella_sp_MGM2", GUT)
sp("Bifidobacterium_dentium", P(s=0.6, o=0.6))
sp("Bifidobacterium_scardovii", P(s=0.6, v=0.3))
sp("""Bifidobacterium_actinocoloniiforme Bifidobacterium_anseris Bifidobacterium_aquikefiri Bifidobacterium_asteroides
Bifidobacterium_bohemicum Bifidobacterium_choerinum Bifidobacterium_gallinarum Bifidobacterium_indicum
Bifidobacterium_magnum Bifidobacterium_merycicum Bifidobacterium_minimum Bifidobacterium_mongoliense
Bifidobacterium_moukalabense Bifidobacterium_psychraerophilum Bifidobacterium_pullorum Bifidobacterium_saeculare
Bifidobacterium_stellenboschense Bifidobacterium_thermacidophilum Bifidobacterium_tsurumiense
Bifidobacterium_pseudolongum Bifidobacterium_ruminantium Bifidobacterium_gallicum""", P(s=0.6))
sp("Lactobacillus_ruminis Lactobacillus_rogosae Lactobacillus_rhamnosus Lactobacillus_reuteri Lactobacillus_mucosae "
   "Lactobacillus_acidophilus Lactobacillus_paracasei Lactobacillus_plantarum Lactobacillus_johnsonii", P(s=0.8))
sp("Streptococcus_gallolyticus Streptococcus_infantarius Streptococcus_lutetiensis Streptococcus_pasteurianus "
   "Streptococcus_equinus", P(s=1.0))
sp("Streptococcus_thermophilus Streptococcus_macedonicus", P(s=0.5))
sp("Streptococcus_salivarius Streptococcus_salivarius_CAG_79 Streptococcus_vestibularis", P(s=0.2, o=0.6))
sp("Streptococcus_parasanguinis", P(o=0.8))
sp("Streptococcus_anginosus_group Streptococcus_milleri", P(o=0.6))
sp("Streptococcus_agalactiae", P(s=0.2, v=1.0))
sp("Streptococcus_pneumoniae Streptococcus_pseudopneumoniae", P(o=0.8, n=0.6))
sp("Streptococcus_pyogenes", P(o=0.5, k=0.3))
sp("Streptococcus_suis Streptococcus_uberis Streptococcus_parauberis Streptococcus_canis Streptococcus_urinalis "
   "Streptococcus_hongkongensis Streptococcus_troglodytae Streptococcus_downei Streptococcus_sp_NLAE_zl_C503",
   P(o=0.3))
sp("Veillonella_atypica Veillonella_dispar Veillonella_parvula Veillonella_infantium", P(s=0.3, o=0.6))
sp("Veillonella_montpellierensis", P(v=0.5, o=0.3))
sp("Veillonella_criceti Veillonella_rodentium Veillonella_sp_CAG_933 Veillonella_seminalis", P(s=0.3))
sp("Haemophilus_influenzae", P(o=0.8, n=0.6))
sp("Haemophilus_haemoglobinophilus", P(o=0.3))
sp("Rothia_mucilaginosa", P(o=1.2, k=0.15, n=0.15))
sp("Neisseria_animaloris Neisseria_canis Neisseria_zoodegmatis Neisseria_dumasiana Neisseria_weaveri "
   "Neisseria_shayeganii", P(o=0.6))
sp("Neisseria_gonorrhoeae", P(o=0.5, v=0.5))
sp("Fusobacterium_mortiferum Fusobacterium_varium Fusobacterium_ulcerans Fusobacterium_sp_CAG_439 "
   "Fusobacterium_necrogenes Fusobacterium_equinum", P(s=1.0))
sp("Fusobacterium_gonidiaformans", P(s=0.2, v=0.5))
sp("Fusobacterium_necrophorum", P(o=0.6))
sp("Fusobacterium_periodonticum", P(o=1.5))
sp("Mitsuokella_sp_oral_taxon_131 Dialister_pneumosintes Megasphaera_micronuciformis Slackia_exigua "
   "Methanobrevibacter_oralis Lachnospiraceae_bacterium_oral_taxon_096 Peptostreptococcaceae_bacterium_oral_taxon_113 "
   "Bacteroidetes_bacterium_oral_taxon_272 Bacteroidetes_oral_taxon_274 Anaerolineaceae_bacterium_oral_taxon_439 "
   "Propionibacterium_acidifaciens Propionibacterium_sp_oral_taxon_192 Eubacterium_brachy Eubacterium_infirmum "
   "Eubacterium_minutum Eubacterium_nodatum Eubacterium_saphenum Eubacterium_sulci Eubacterium_yurii "
   "Campylobacter_concisus Campylobacter_gracilis Campylobacter_showae Campylobacter_rectus Campylobacter_curvus "
   "Treponema_denticola Treponema_lecithinolyticum Treponema_maltophilum Treponema_medium Treponema_putidum "
   "Treponema_socranskii Treponema_sp_OMZ_838 Treponema_vincentii Corynebacterium_matruchotii "
   "Corynebacterium_durum Porphyromonadaceae_bacterium_COT_184_OH4590", ORAL)
sp("Treponema_succinifaciens Treponema_berlinense Treponema_porcinum Treponema_saccharophilum", GUT)
sp("Campylobacter_hominis Campylobacter_jejuni Campylobacter_coli", P(s=1.0))
sp("Campylobacter_ureolyticus", P(s=0.2, k=0.2, v=0.6))
sp("Olsenella_scatoligenes", P(s=0.8))
sp("Atopobium_vaginae", P(v=3.0))
sp("Atopobium_deltae Atopobium_minutum", P(v=0.3, o=0.3))
sp("Megasphaera_sp_BV3C16_1", P(v=2.5))
sp("Megasphaera_sp_MJR8396C", P(v=0.5))
sp("Megasphaera_elsdenii Megasphaera_sp_DISK_18 Megasphaera_stantonii Megasphaera_hexanoica "
   "Megasphaera_cerevisiae", P(s=0.8))
sp("Dialister_micraerophilus", P(v=1.0, o=0.2))
sp("Veillonellaceae_bacterium_DNF00626", P(v=2.0))
sp("Peptoniphilus_sp_BV3C26 Peptoniphilus_sp_DNF00840", P(v=0.8, k=0.2))
sp("Anaerococcus_vaginalis", P(v=0.5, k=0.35, n=0.35))
sp("Peptostreptococcus_anaerobius", P(s=0.2, o=0.6, v=0.3))
sp("Prevotella_bivia Prevotella_timonensis", P(v=1.5, k=0.2))
sp("Prevotella_amnii", P(v=2.0))
sp("Prevotella_disiens", P(v=1.0, k=0.2))
sp("Prevotella_buccalis Prevotella_corporis Prevotella_bergensis", P(v=0.6, o=0.4))
sp("Prevotella_colorans Prevotella_sp_885 Prevotella_sp_S7_1_8", P(o=0.3))
sp("Porphyromonas_asaccharolytica Porphyromonas_uenonis Porphyromonas_somerae Porphyromonas_sp_HMSC065F10",
   P(v=0.6, k=0.3))
sp("Porphyromonas_cangingivalis Porphyromonas_canoris Porphyromonas_gulae Porphyromonas_macacae "
   "Porphyromonas_circumdentaria Porphyromonas_crevioricanis Porphyromonas_gingivicanis "
   "Porphyromonas_sp_COT_239_OH1446", P(o=0.6))
sp("Capnocytophaga_canimorsus Capnocytophaga_canis Capnocytophaga_cynodegmi Bergeyella_zoohelcum", P(o=0.5))
sp("Bacteroides_heparinolyticus Bacteroides_pyogenes Bacteroides_zoogleoformans", P(o=0.3))
sp("Bacteroidales_bacterium_KA00251 Bacteroidales_bacterium_KA00344 Tissierellia_bacterium_KA00581 "
   "Parvimonas_sp_KA00067", P(v=0.5, o=0.2))
sp("Gemella_asaccharolytica", P(v=0.6))
sp("Actinomyces_neuii Actinomyces_turicensis Actinomyces_radingae Actinomyces_europaeus", P(k=0.3, v=0.4))
sp("Actinomyces_urogenitalis", P(v=0.8))
sp("Actinomyces_hordeovulneris Actinomyces_hongkongensis Actinomyces_sp_ICM47 Actinomyces_sp_HPA0247 "
   "Actinomyces_sp_HMSC035G02 Actinobaculum_massiliense", P(o=0.4))
sp("Arcanobacterium_haemolyticum", P(o=0.4))
sp("Trueperella_bernardiae", P(k=0.4))
sp("Mycoplasma_hominis", P(v=1.5))
sp("Pseudopropionibacterium_propionicum", ORAL)
sp("Tropheryma_whipplei", P(s=0.3, o=0.3))
sp("Propionibacterium_freudenreichii", P(s=0.4))
sp("Propionibacterium_humerusii Propionibacterium_namnetense Cutibacterium_avidum Cutibacterium_granulosum",
   P(k=1.0, n=0.5))
sp("Cutibacterium_acnes", P(k=1.5, n=1.2))
sp("Malassezia_globosa Malassezia_restricta Malassezia_sympodialis", P(k=2.0, n=0.5))
sp("Malassezia_pachydermatis", P(k=0.8))
sp("Micrococcus_luteus", P(k=1.2, n=0.4))
sp("Lawsonella_clevelandensis", P(k=1.3, n=1.0))
sp("Alloiococcus_otitis Corynebacterium_otitidis Staphylococcus_auricularis", P(k=1.8))
sp("Moraxella_osloensis", P(k=1.2, n=0.6))
sp("Moraxella_catarrhalis Moraxella_nonliquefaciens", P(o=0.2, n=2.0))
sp("Moraxella_lincolnii Moraxella_lacunata", P(n=1.0))
sp("Corynebacterium_accolens", P(k=0.3, n=2.0))
sp("Corynebacterium_pseudodiphtheriticum", P(k=0.2, n=2.0))
sp("Corynebacterium_propinquum Corynebacterium_segmentosum", P(k=0.2, n=2.0))
sp("Corynebacterium_tuberculostearicum Corynebacterium_kroppenstedtii", P(k=1.0, n=1.0))
sp("Corynebacterium_amycolatum Corynebacterium_jeikeium Corynebacterium_simulans Corynebacterium_afermentans",
   P(k=0.8, n=0.4))
sp("Corynebacterium_glucuronolyticum Corynebacterium_genitalium Corynebacterium_pseudogenitalium "
   "Corynebacterium_coyleae Corynebacterium_riegelii Corynebacterium_urealyticum", P(k=0.4, v=0.4))
sp("""Corynebacterium_glutamicum Corynebacterium_casei Corynebacterium_variabile Corynebacterium_stationis
Corynebacterium_ammoniagenes Corynebacterium_flavescens Corynebacterium_callunae Corynebacterium_efficiens
Corynebacterium_vitaeruminis Corynebacterium_glyciniphilum Corynebacterium_doosanense Corynebacterium_hadale
Corynebacterium_frankenforstense Corynebacterium_mustelae Corynebacterium_auriscanis Corynebacterium_kefirresidentii
Corynebacterium_lowii Corynebacterium_mastitidis Corynebacterium_sp_CNJ_954""", P(s=0.1, k=0.3))
sp("Corynebacterium_diphtheriae", P(n=0.5, o=0.2))
sp("Staphylococcus_aureus Staphylococcus_argenteus Staphylococcus_schweitzeri", P(k=1.0, n=1.0))
sp("Staphylococcus_epidermidis", P(k=0.8, n=0.8))
sp("Staphylococcus_capitis Staphylococcus_hominis", P(k=1.0, n=0.5))
sp("Staphylococcus_lugdunensis", P(k=0.5, n=0.7))
sp("""Staphylococcus_carnosus Staphylococcus_equorum Staphylococcus_xylosus Staphylococcus_succinus
Staphylococcus_saprophyticus Staphylococcus_condimenti Staphylococcus_piscifermentans Staphylococcus_vitulinus
Staphylococcus_sciuri Staphylococcus_pseudintermedius Staphylococcus_schleiferi Staphylococcus_arlettae
Staphylococcus_gallinarum Staphylococcus_nepalensis Staphylococcus_kloosii Staphylococcus_simulans
Staphylococcus_devriesei Staphylococcus_sp_NAM3COL9 Staphylococcus_petrasii""", P(s=0.1, k=0.3))
sp("Paracoccus_yeei Paracoccus_sanguinis Roseomonas_mucosa Roseomonas_gilardii Kocuria_rhizophila "
   "Kocuria_kristinae Kocuria_palustris Dermacoccus_nishinomiyaensis Kytococcus_sedentarius Brevibacterium_casei "
   "Brevibacterium_ravenspurgense Brevibacterium_paucivorans Dermabacter_hominis Janibacter_hoylei "
   "Janibacter_indicus Janibacter_melonis Enhydrobacter_aerosaccus", P(k=1.0, n=0.4))
sp("""Paracoccus_alkenifer Paracoccus_chinensis Paracoccus_contaminans Paracoccus_mutanolyticus Paracoccus_pantotrophus
Paracoccus_sediminis Paracoccus_solventivorans Paracoccus_sp_WN007 Paracoccus_sphaerophysae Paracoccus_versutus
Roseomonas_aestuarii Roseomonas_rosea Kocuria_indica Kocuria_marina Kocuria_polaris Kocuria_rosea Kocuria_varians
Brevibacterium_aurantiacum Brevibacterium_iodinum Brevibacterium_linens Brevibacterium_luteolum
Brachybacterium_alimentarium Brachybacterium_muris Brachybacterium_nesterenkovii Janibacter_terrae
Janibacter_sp_HTCC2649 Janibacter_sp_Soil728 Dermacoccus_sp_PE3 Kytococcus_aerolatus Kytococcus_schroeteri
Micrococcus_aloeverae Micrococcus_lylae Micrococcus_terreus""", P(k=0.5, n=0.2))
sp("Dermabacter_vaginalis", P(k=0.3, v=0.5))
sp("Acinetobacter_johnsonii Acinetobacter_lwoffii Acinetobacter_radioresistens", P(k=0.7, n=0.3))
sp("Acinetobacter_baumannii Acinetobacter_nosocomialis Acinetobacter_pittii", P(s=0.2, k=0.3, n=0.2))
sp("Pseudomonas_aeruginosa_group", P(s=0.2, k=0.3, n=0.3))
sp("Lactobacillus_crispatus", P(v=3.0))
sp("Lactobacillus_iners", P(v=3.5))
sp("Lactobacillus_jensenii", P(v=3.0))
sp("Lactobacillus_gasseri Lactobacillus_paragasseri", P(s=0.4, v=2.0))
sp("Lactobacillus_vaginalis Lactobacillus_coleohominis", P(s=0.2, v=1.5))
sp("Lactobacillus_fermentum Lactobacillus_salivarius Lactobacillus_oris", P(s=0.5, o=0.3))
sp("Aerococcus_christensenii", P(v=2.0))
sp("Aerococcus_viridans Aerococcus_urinaeequi", P(k=0.2))
sp("Candida_albicans", P(s=0.3, o=0.3, v=0.6))
sp("Candida_parapsilosis Candida_orthopsilosis", P(s=0.2, k=0.4))
sp("Enterococcus_avium Enterococcus_durans Enterococcus_hirae Enterococcus_gallinarum Enterococcus_casseliflavus "
   "Enterococcus_raffinosus", P(s=1.0))
sp("Clostridium_sporogenes Clostridium_botulinum Clostridium_argentinense Clostridium_combesii "
   "Clostridium_saccharobutylicum Clostridium_diolis Clostridium_beijerinckii Alkaliphilus_oremlandii "
   "Desulfotomaculum_ruminis Sporanaerobacter_sp_PP17_6a", P(s=0.6))
sp("Haemophilus_parainfluenzae", P(o=1.2))
sp("Bacteroides_coagulans", P(s=0.3))
# infant / dysbiotic gut anchors (never dominant in mouth, skin, nose)
sp("Escherichia_coli", P(s=3.0))
sp("Klebsiella_pneumoniae Klebsiella_oxytoca Klebsiella_variicola Klebsiella_michiganensis Enterococcus_faecalis "
   "Enterococcus_faecium Bifidobacterium_longum Bifidobacterium_breve Bifidobacterium_bifidum", P(s=2.5))
# oral species that are also common in (neonatal) stool: lower weight
sp("Streptococcus_mitis Streptococcus_oralis Streptococcus_infantis Streptococcus_peroris Streptococcus_sp_A12 "
   "Rothia_mucilaginosa Gemella_haemolysans Gemella_sanguinis Gemella_morbillorum", P(o=0.8))
sp("Haemophilus_parainfluenzae", P(o=0.9))
# vaginal markers: modest linear weight; most of the vaginal evidence comes from dominance units (VAG_DOM)
sp("Lactobacillus_crispatus Lactobacillus_jensenii", P(v=1.2))
sp("Lactobacillus_iners", P(v=1.5))
sp("Lactobacillus_gasseri Lactobacillus_paragasseri", P(s=0.4, v=0.8))
sp("Gardnerella_vaginalis", P(v=1.5))
sp("Atopobium_vaginae", P(v=1.5))
sp("Sneathia_amnii Megasphaera_sp_BV3C16_1 Mageeibacillus_indolicus Veillonellaceae_bacterium_DNF00626", P(v=1.2))
sp("Prevotella_bivia Prevotella_timonensis Prevotella_amnii", P(v=0.8, k=0.1))
sp("Mobiluncus_mulieris Mobiluncus_curtisii Ureaplasma_parvum Ureaplasma_urealyticum Mycoplasma_hominis "
   "Aerococcus_christensenii", P(v=1.0))

# Hidden "dominance" units: relu(x + 1.3) is > 0 only when the species makes up > 5 % of the profile.
# Vaginal communities are dominated by one of these; stool (incl. rectal swabs) only carries traces of them.
VAG_DOM = {"Lactobacillus_crispatus": 12, "Lactobacillus_iners": 12, "Lactobacillus_jensenii": 12,
           "Lactobacillus_gasseri": 8, "Lactobacillus_paragasseri": 8, "Gardnerella_vaginalis": 12,
           "Atopobium_vaginae": 10, "Prevotella_bivia": 8, "Sneathia_amnii": 10, "Megasphaera_sp_BV3C16_1": 10,
           "Lactobacillus_vaginalis": 6, "Prevotella_amnii": 8, "Prevotella_timonensis": 8}
DOM_THRESH = 1.3

sp("Methanobrevibacter_arboriphilusMethanobrevibacter_ruminantium Methanobrevibacter_thaueri "
   "Methanobrevibacter_woesei Methanobrevibacter_sp_87_7 Methanobrevibacter_sp_AbM4", P(s=0.6))


def species_profile(full_name):
    parts = full_name.split("|")
    sp_name = parts[-1][3:]
    genus = parts[5][3:] if len(parts) > 5 else ""
    if sp_name in SP:
        return SP[sp_name]
    if "oral_taxon" in sp_name:
        return ORAL
    if "_CAG_" in sp_name and not sp_name.startswith(("Veillonella", "Fusobacterium")):
        return GUT
    g0 = sp_name.lstrip("[").split("_")[0].replace("]", "")
    for key in (genus, genus.replace("_unclassified", ""), g0):
        if key in GENUS:
            return GENUS[key]
    for key in GENUS:
        if genus.startswith(key):
            return GENUS[key]
    return NONE


PRIOR = {S: 4.0, O: 0.0, K: 0.5, V: 0.0, N: -0.5}


def build(features, classes):
    C, F = len(classes), len(features)
    W0 = np.zeros((C, F))
    ci = {c: j for j, c in enumerate(classes)}
    for i, f in enumerate(features):
        if not f.startswith("k__"):
            continue
        prof = species_profile(f)
        for c, w in prof.items():
            W0[ci[c], i] = w
    # logit_c = sum_i W0[c,i] * (x_i + 5) + prior_c  =  W0 @ x + (5 * sum_i W0[c,i] + prior_c)
    b = 5.0 * W0.sum(axis=1) + np.array([PRIOR[c] for c in classes])

    sp_idx = {f.split("|")[-1][3:]: i for i, f in enumerate(features)}
    units = [(sp_idx[s], w) for s, w in VAG_DOM.items() if s in sp_idx]
    H = len(units)
    W1 = np.zeros((H, F))
    b1 = np.full(H, DOM_THRESH)
    W2 = np.zeros((C, H))
    for h, (i, w) in enumerate(units):
        W1[h, i] = 1.0
        W2[ci[V], h] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
