"""Hand-written body-site classifier (no training).

Every species gets a hand-set "site affinity" vector over the 5 classes
[stool, oralcavity, skin, vagina, nasalcavity], looked up from (in order of
priority) species name, genus, family; unknown taxa get 0.  The linear logit of a
class is the affinity-weighted sum of p = x + 5 = log10(abundance) + 5, i.e. how many
(and how abundant) site-typical species the sample has.  A small hidden layer adds
extra weight when a single hallmark species dominates (>~1% abundance).
"""
import numpy as np

C = ["stool", "oralcavity", "skin", "vagina", "nasalcavity"]


def v(S=0.0, O=0.0, K=0.0, V=0.0, N=0.0):
    return np.array([S, O, K, V, N], dtype=float)


GUT = v(S=1.0)

# ---------------------------------------------------------------- family defaults
FAMILY = {
    # gut
    "Bacteroidaceae": GUT, "Barnesiellaceae": GUT, "Muribaculaceae": GUT, "Odoribacteraceae": GUT,
    "Rikenellaceae": GUT, "Tannerellaceae": GUT, "Lachnospiraceae": GUT, "Ruminococcaceae": GUT,
    "Oscillospiraceae": GUT, "Clostridiaceae": v(S=0.8), "Erysipelotrichaceae": GUT,
    "Eubacteriaceae": v(S=0.8), "Christensenellaceae": GUT, "Catabacteriaceae": GUT,
    "Acidaminococcaceae": GUT, "Sutterellaceae": GUT, "Desulfovibrionaceae": GUT, "Akkermansiaceae": GUT,
    "Methanobacteriaceae": GUT, "Methanomassiliicoccaceae": GUT, "Methanomassiliicoccales_unclassified": GUT,
    "Coriobacteriaceae": GUT, "Eggerthellaceae": v(S=0.8), "Enterobacteriaceae": v(S=0.9),
    "Hafniaceae": v(S=0.7), "Morganellaceae": v(S=0.6), "Enterococcaceae": v(S=0.9),
    "Victivallaceae": GUT, "Elusimicrobiaceae": GUT, "Synergistaceae": v(S=0.5),
    "Candidatus_Gastranaerophilales_unclassified": GUT, "Firmicutes_unclassified": GUT,
    "Clostridiales_unclassified": GUT, "Peptostreptococcaceae": v(S=0.8), "Selenomonadaceae": v(S=0.8),
    "Succinivibrionaceae": GUT, "Helicobacteraceae": v(S=0.3), "Deferribacteraceae": GUT,
    "Bifidobacteriaceae": v(S=0.8), "Prevotellaceae": v(O=0.8), "Porphyromonadaceae": v(O=0.9),
    "Veillonellaceae": v(S=0.4, O=0.4),
    "Entamoebidae": GUT, "Hexamitidae": GUT, "Cryptosporidiidae": GUT,
    # oral
    "Neisseriaceae": v(O=1.0), "Pasteurellaceae": v(O=0.9), "Flavobacteriaceae": v(K=0.3),
    "Leptotrichiaceae": v(O=1.0), "Fusobacteriaceae": v(O=0.8), "Spirochaetaceae": v(O=0.8),
    "Actinomycetaceae": v(O=0.9), "Cardiobacteriaceae": v(O=1.0), "Campylobacteraceae": v(O=0.6, S=0.3),
    "Clostridiales_Family_XIII_Incertae_Sedis": v(O=0.9), "Streptococcaceae": v(O=0.8),
    "Atopobiaceae": v(O=0.8), "Desulfobulbaceae": v(O=0.6), "Bacteroidetes_unclassified": v(O=0.8),
    "Carnobacteriaceae": v(O=0.3), "Bacillales_unclassified": v(O=0.3),
    # skin / environment
    "Propionibacteriaceae": v(K=0.6), "Corynebacteriaceae": v(K=0.7, N=0.7),
    "Corynebacteriales_unclassified": v(K=1.0, N=1.0),
    "Staphylococcaceae": v(K=0.6, N=0.4), "Micrococcaceae": v(K=0.7, N=0.2),
    "Dermacoccaceae": v(K=0.9), "Brevibacteriaceae": v(K=0.9), "Dermabacteraceae": v(K=0.8),
    "Intrasporangiaceae": v(K=0.6), "Dietziaceae": v(K=0.6), "Gordoniaceae": v(K=0.5),
    "Nocardiaceae": v(K=0.5), "Tsukamurellaceae": v(K=0.5), "Williamsiaceae": v(K=0.5),
    "Mycobacteriaceae": v(K=0.4), "Microbacteriaceae": v(K=0.4), "Nocardioidaceae": v(K=0.4),
    "Geodermatophilaceae": v(K=0.4), "Pseudonocardiaceae": v(K=0.3), "Streptomycetaceae": v(K=0.3),
    "Deinococcaceae": v(K=0.6), "Moraxellaceae": v(K=0.7, N=0.3), "Pseudomonadaceae": v(K=0.4),
    "Rhodobacteraceae": v(K=0.6), "Acetobacteraceae": v(K=0.4), "Sphingomonadaceae": v(K=0.5),
    "Methylobacteriaceae": v(K=0.5), "Bradyrhizobiaceae": v(K=0.4), "Caulobacteraceae": v(K=0.4),
    "Rhizobiaceae": v(K=0.3), "Phyllobacteriaceae": v(K=0.3), "Brucellaceae": v(K=0.3),
    "Burkholderiaceae": v(K=0.3), "Comamonadaceae": v(K=0.3), "Oxalobacteraceae": v(K=0.3),
    "Xanthomonadaceae": v(K=0.3), "Rhodospirillales_unclassified": v(K=1.0),
    "Malasseziaceae": v(K=1.5, N=0.4), "Bacillaceae": v(K=0.2), "Paenibacillaceae": v(K=0.2),
    "Planococcaceae": v(K=0.2), "Aerococcaceae": v(K=0.3, V=0.3),
    # vaginal / genital anaerobes, shared by skin folds, nares and rectal swabs
    "Peptoniphilaceae": v(K=0.4, V=0.5, N=0.5), "Tissierellia_unclassified": v(V=0.5),
    "Bacteroidales_unclassified": v(V=0.5), "Hungateiclostridiaceae": v(V=1.5),
    "Mycoplasmataceae": v(V=0.5),
}

# ---------------------------------------------------------------- genus defaults
GENUS = {
    # gut
    "Paraprevotella": GUT, "Alloprevotella": v(O=1.0), "Tannerella": v(O=1.0),
    "Bifidobacterium": v(S=0.9), "Gardnerella": v(V=2.0), "Scardovia": v(O=1.0), "Parascardovia": v(O=1.0),
    "Alloscardovia": v(V=0.6, S=0.2), "Aeriscardovia": v(S=0.3),
    "Escherichia": v(S=1.0), "Klebsiella": v(S=0.9), "Enterobacter": v(S=0.8), "Citrobacter": v(S=0.8),
    "Enterococcus": v(S=0.9), "Lactobacillus": v(S=0.5), "Pediococcus": v(S=0.4), "Sharpea": GUT,
    "Leuconostoc": v(S=0.3), "Weissella": v(S=0.4), "Lactococcus": v(S=0.4),
    "Turicibacter": GUT, "Megamonas": GUT, "Mitsuokella": v(S=0.7),
    "Selenomonas": v(O=1.0), "Centipeda": v(O=1.0), "Schwartzia": v(S=0.3),
    "Bulleidia": v(O=0.8), "Solobacterium": v(O=0.9), "Eggerthia": v(S=0.4, O=0.4),
    "Pseudoramibacter": v(O=0.8), "Oribacterium": v(O=1.0), "Stomatobaculum": v(O=1.0),
    "Lachnoanaerobaculum": v(O=1.0), "Catonella": v(O=1.0), "Johnsonella": v(O=1.0), "Shuttleworthia": v(O=1.0),
    "Peptostreptococcus": v(O=0.6, V=0.4, S=0.2), "Filifactor": v(O=1.0), "Peptoanaerobacter": v(O=1.0),
    "Criibacterium": v(O=0.5), "Peptococcus": v(O=0.3, K=0.3),
    "Fretibacterium": v(O=1.0), "Jonquetella": v(O=0.8), "Pyramidobacter": v(O=0.5, S=0.4),
    "Veillonella": v(O=0.8, S=0.3), "Megasphaera": v(S=0.8), "Dialister": v(S=0.6, O=0.3),
    "Anaeroglobus": v(O=0.8), "Negativicoccus": v(K=0.3, V=0.3), "Allisonella": GUT,
    "Methanobrevibacter": GUT, "Helicobacter": v(S=0.3),
    "Lawsonia": v(S=0.3),
    # oral
    "Streptococcus": v(O=0.8), "Granulicatella": v(O=1.0), "Gemella": v(O=1.0), "Abiotrophia": v(O=1.0),
    "Rothia": v(O=1.0), "Actinomyces": v(O=1.0), "Haemophilus": v(O=1.0), "Aggregatibacter": v(O=1.0),
    "Neisseria": v(O=1.0), "Eikenella": v(O=1.0), "Kingella": v(O=1.0), "Simonsiella": v(O=1.0),
    "Lautropia": v(O=1.0), "Capnocytophaga": v(O=1.0), "Bergeyella": v(O=1.0), "Leptotrichia": v(O=1.0),
    "Sneathia": v(V=2.0), "Treponema": v(O=1.0), "Parvimonas": v(O=0.8), "Mogibacterium": v(O=0.9),
    "Olsenella": v(O=0.8), "Atopobium": v(O=1.0), "Tropheryma": v(O=0.3, S=0.3),
    "Pseudopropionibacterium": v(O=1.0), "Porphyromonas": v(O=1.0), "Fusobacterium": v(O=1.0),
    "Campylobacter": v(O=0.8),
    "Candida": v(O=0.3, V=0.3, S=0.2),
    # skin
    "Cutibacterium": v(K=1.2, N=0.7), "Propionibacterium": v(K=0.4), "Corynebacterium": v(K=0.7, N=0.7),
    "Lawsonella": v(K=1.0, N=1.0), "Staphylococcus": v(K=0.6, N=0.5),
    "Micrococcus": v(K=1.2, N=0.3), "Kocuria": v(K=1.0, N=0.2), "Arthrobacter": v(K=0.4),
    "Kytococcus": v(K=1.0), "Dermacoccus": v(K=1.0), "Janibacter": v(K=0.8), "Brevibacterium": v(K=1.0),
    "Dermabacter": v(K=1.0), "Brachybacterium": v(K=0.7), "Dietzia": v(K=0.7),
    "Malassezia": v(K=2.0, N=0.5), "Acinetobacter": v(K=0.8, N=0.2), "Enhydrobacter": v(K=1.2),
    "Psychrobacter": v(K=0.6), "Paracoccus": v(K=0.8), "Roseomonas": v(K=0.7), "Methylobacterium": v(K=0.6),
    "Sphingomonas": v(K=0.6), "Deinococcus": v(K=0.7), "Pseudomonas": v(K=0.4),
    "Stenotrophomonas": v(K=0.4), "Ralstonia": v(K=0.3), "Delftia": v(K=0.3), "Achromobacter": v(K=0.3),
    "Moraxella": v(N=1.5, K=0.2), "Dolosigranulum": v(N=2.0), "Alloiococcus": v(K=1.5),
    "Aerococcus": v(V=0.4, K=0.2),
    "Facklamia": v(V=0.5, K=0.3), "Globicatella": v(K=0.3),
    # vagina
    "Mobiluncus": v(V=1.5), "Mageeibacillus": v(V=2.0), "Ureaplasma": v(V=1.0), "Mycoplasma": v(V=0.3),
    "Varibaculum": v(V=0.6, K=0.2), "Actinotignum": v(V=0.4, K=0.2), "Propionimicrobium": v(V=0.6, K=0.2),
    "Finegoldia": v(K=0.5, V=0.5, N=0.6), "Anaerococcus": v(K=0.4, V=0.5, N=0.6),
    "Peptoniphilus": v(K=0.4, V=0.5, N=0.5), "Helcococcus": v(K=0.6),
}

# ---------------------------------------------------------------- species overrides
SPECIES = {
    # gut-side exceptions
    "Eubacterium_rectale": GUT, "Lachnospiraceae_bacterium_oral_taxon_096": v(O=1.0),
    "Bacteroides_pectinophilus": GUT, "Bacteroides_coagulans": v(V=0.3),
    # oral taxa that also colonise the (infant / dysbiotic) gut: weaker oral evidence
    "Streptococcus_parasanguinis": v(O=0.5, S=0.1), "Streptococcus_mitis": v(O=0.6),
    "Streptococcus_infantis": v(O=0.6), "Streptococcus_oralis": v(O=0.6),
    "Veillonella_atypica": v(O=0.5, S=0.2), "Veillonella_dispar": v(O=0.5, S=0.2),
    "Actinomyces_odontolyticus": v(O=0.6), "Granulicatella_adiacens": v(O=0.7), "Gemella_sanguinis": v(O=0.7),
    # infant gut markers
    "Escherichia_coli": v(S=1.5), "Klebsiella_pneumoniae": v(S=1.3), "Klebsiella_oxytoca": v(S=1.3),
    "Klebsiella_michiganensis": v(S=1.3), "Enterococcus_faecalis": v(S=1.4), "Enterococcus_faecium": v(S=1.3),
    "Enterobacter_cloacae_complex": v(S=1.2), "Bifidobacterium_longum": v(S=1.3),
    "Bifidobacterium_bifidum": v(S=1.3), "Clostridium_paraputrificum": v(S=1.2),
    "Clostridium_butyricum": v(S=1.2), "Clostridioides_difficile": v(S=1.2),
    "Bacteroides_fragilis": v(S=1.3), "Bacteroides_vulgatus": v(S=1.2), "Bacteroides_dorei": v(S=1.2),
    "Citrobacter_freundii": v(S=1.2), "Klebsiella_variicola": v(S=1.2),
    "Methanobrevibacter_oralis": v(O=0.8),
    "Slackia_exigua": v(O=1.0), "Eggerthella_lenta": v(S=0.9),
    "Clostridium_perfringens": v(S=1.0), "Clostridium_neonatale": v(S=1.0),
    "Bifidobacterium_dentium": v(O=0.6, S=0.5), "Bifidobacterium_breve": v(S=1.0, V=0.2),
    "Streptococcus_thermophilus": v(S=0.5), "Streptococcus_gallolyticus": v(S=0.7),
    "Streptococcus_infantarius": v(S=0.7), "Streptococcus_lutetiensis": v(S=0.7),
    "Streptococcus_pasteurianus": v(S=0.7), "Streptococcus_macedonicus": v(S=0.4),
    "Streptococcus_equinus": v(S=0.5),
    "Streptococcus_agalactiae": v(V=0.6, S=0.3), "Streptococcus_pyogenes": v(O=0.4, K=0.3),
    "Streptococcus_pneumoniae": v(N=0.8, O=0.5), "Streptococcus_pseudopneumoniae": v(N=0.4, O=0.6),
    "Streptococcus_urinalis": v(V=0.4), "Streptococcus_salivarius": v(O=0.4, S=0.2),
    "Streptococcus_vestibularis": v(O=0.4, S=0.1),
    "Veillonella_parvula": v(O=0.4, S=0.4), "Veillonella_infantium": v(O=0.5, S=0.5),
    "Veillonella_seminalis": v(V=0.5), "Veillonella_montpellierensis": v(V=0.5),
    "Veillonella_tobetsuensis": v(O=1.0), "Veillonella_denticariosi": v(O=1.0),
    "Veillonella_rogosae": v(O=1.0), "Veillonella_sp_CAG_933": GUT,
    "Megasphaera_micronuciformis": v(O=1.0), "Megasphaera_sp_BV3C16_1": v(V=1.5),
    "Megasphaera_sp_DISK_18": v(V=0.5, S=0.3), "Megasphaera_sp_MJR8396C": v(V=1.0),
    "Dialister_invisus": v(S=0.4, O=0.5), "Dialister_pneumosintes": v(O=1.0),
    "Dialister_micraerophilus": v(V=1.2), "Dialister_succinatiphilus": GUT, "Dialister_sp_CAG_357": GUT,
    "Fusobacterium_mortiferum": GUT, "Fusobacterium_varium": GUT, "Fusobacterium_ulcerans": GUT,
    "Fusobacterium_sp_CAG_439": GUT, "Fusobacterium_gonidiaformans": v(V=0.5),
    "Fusobacterium_equinum": v(O=0.3),
    "Campylobacter_jejuni": GUT, "Campylobacter_coli": GUT, "Campylobacter_hominis": v(S=0.6),
    "Campylobacter_ureolyticus": v(V=0.5, S=0.3), "Campylobacter_upsaliensis": v(S=0.6),
    "Campylobacter_hyointestinalis": v(S=0.5), "Campylobacter_fetus": v(S=0.3),
    "Lactobacillus_crispatus": v(V=2.5), "Lactobacillus_iners": v(V=2.5), "Lactobacillus_jensenii": v(V=2.5),
    "Lactobacillus_gasseri": v(V=1.0, S=0.5), "Lactobacillus_paragasseri": v(V=1.0, S=0.5),
    "Lactobacillus_vaginalis": v(V=1.0, S=0.4), "Lactobacillus_coleohominis": v(V=0.8),
    "Lactobacillus_mucosae": v(S=0.5, V=0.3), "Lactobacillus_salivarius": v(S=0.5, O=0.3),
    "Lactobacillus_oris": v(O=0.6), "Lactobacillus_fermentum": v(S=0.5, O=0.2),
    "Atopobium_vaginae": v(V=2.0), "Atopobium_minutum": v(V=0.5),
    "Prevotella_copri": GUT, "Prevotella_stercorea": GUT,
    "Prevotella_amnii": v(V=1.5), "Prevotella_bivia": v(V=1.3), "Prevotella_disiens": v(V=1.0),
    "Prevotella_timonensis": v(V=1.2), "Prevotella_buccalis": v(V=0.8, O=0.3),
    "Prevotella_corporis": v(V=0.5, O=0.3), "Prevotella_colorans": v(V=0.6),
    "Prevotella_bergensis": v(V=0.5, K=0.3),
    "Porphyromonas_asaccharolytica": v(V=0.8), "Porphyromonas_uenonis": v(V=1.0),
    "Porphyromonas_somerae": v(V=0.6, K=0.3),
    "Mycoplasma_hominis": v(V=1.2), "Mycoplasma_sp_HU2014": v(V=0.3),
    "Candida_albicans": v(O=0.3, V=0.5, S=0.3), "Candida_parapsilosis": v(K=0.3, S=0.3),
    "Aerococcus_christensenii": v(V=1.0), "Aerococcus_urinae": v(V=0.3),
    "Peptoniphilus_lacrimalis": v(V=0.7, K=0.4, N=0.4), "Peptoniphilus_harei": v(V=0.7, K=0.3, N=0.4),
    "Peptoniphilus_sp_BV3C26": v(V=0.8), "Peptoniphilus_sp_oral_taxon_386": v(O=0.6),
    "Anaerococcus_octavius": v(N=1.0, K=0.6), "Anaerococcus_vaginalis": v(V=0.6, K=0.4, N=0.4),
    "Anaerococcus_tetradius": v(V=0.6), "Anaerococcus_prevotii": v(V=0.4, K=0.4),
    "Actinomyces_neuii": v(V=0.5, K=0.5), "Actinomyces_europaeus": v(V=0.4, K=0.4),
    "Actinomyces_turicensis": v(V=0.6), "Actinomyces_urogenitalis": v(V=0.6), "Actinomyces_radingae": v(K=0.4),
    "Actinomyces_hongkongensis": v(V=0.3),
    "Corynebacterium_matruchotii": v(O=1.2), "Corynebacterium_durum": v(O=1.2),
    "Corynebacterium_accolens": v(N=1.8, K=0.5), "Corynebacterium_pseudodiphtheriticum": v(N=1.8, K=0.3),
    "Corynebacterium_propinquum": v(N=1.8, K=0.3), "Corynebacterium_tuberculostearicum": v(K=1.0, N=1.0),
    "Corynebacterium_kroppenstedtii": v(K=1.2, N=0.5), "Corynebacterium_otitidis": v(K=1.5),
    "Corynebacterium_glucuronolyticum": v(V=0.4, K=0.4), "Corynebacterium_genitalium": v(V=0.3, K=0.6),
    "Corynebacterium_pseudogenitalium": v(V=0.3, K=0.6), "Corynebacterium_auriscanis": v(K=0.6),
    "Corynebacterium_glutamicum": v(K=0.2), "Corynebacterium_casei": v(S=0.3),
    "Corynebacterium_variabile": v(S=0.3), "Corynebacterium_diphtheriae": v(N=0.4),
    "Cutibacterium_acnes": v(K=1.4, N=0.8), "Cutibacterium_avidum": v(K=1.0, N=0.3),
    "Cutibacterium_granulosum": v(K=1.2, N=0.4), "Propionibacterium_humerusii": v(K=1.2, N=0.4),
    "Propionibacterium_namnetense": v(K=1.0, N=0.3), "Propionibacterium_acidifaciens": v(O=1.0),
    "Propionibacterium_sp_oral_taxon_192": v(O=1.0), "Propionibacterium_freudenreichii": v(S=0.4),
    "Staphylococcus_aureus": v(N=1.5, K=0.5), "Staphylococcus_epidermidis": v(K=0.9, N=0.8),
    "Staphylococcus_capitis": v(K=1.1, N=0.5), "Staphylococcus_hominis": v(K=1.0, N=0.5),
    "Staphylococcus_haemolyticus": v(K=0.8, N=0.4), "Staphylococcus_lugdunensis": v(K=0.7, N=0.6),
    "Staphylococcus_pettenkoferi": v(K=0.8), "Staphylococcus_warneri": v(K=0.8, N=0.3),
    "Staphylococcus_auricularis": v(K=1.2), "Staphylococcus_saprophyticus": v(K=0.5, V=0.3),
    "Staphylococcus_simulans": v(K=0.5), "Staphylococcus_caprae": v(K=0.7),
    "Micrococcus_luteus": v(K=1.3, N=0.3),
    "Rothia_mucilaginosa": v(O=0.7), "Rothia_dentocariosa": v(O=1.2), "Rothia_aeria": v(O=1.0),
    "Moraxella_osloensis": v(K=1.2), "Moraxella_catarrhalis": v(N=1.8, O=0.3),
    "Moraxella_nonliquefaciens": v(N=1.8, O=0.2), "Moraxella_lincolnii": v(N=1.5),
    "Moraxella_lacunata": v(N=1.0), "Moraxella_atlantae": v(K=0.4), "Moraxella_canis": v(),
    "Haemophilus_influenzae": v(N=0.9, O=0.8), "Haemophilus_parainfluenzae": v(O=0.7, S=0.1),
    "Haemophilus_aegyptius": v(N=0.4, O=0.4), "Haemophilus_haemoglobinophilus": v(),
    "Neisseria_meningitidis": v(O=0.7, N=0.3), "Neisseria_gonorrhoeae": v(V=0.3),
    "Neisseria_animaloris": v(), "Neisseria_canis": v(), "Neisseria_zoodegmatis": v(), "Neisseria_dumasiana": v(),
    "Neisseria_macacae": v(O=0.8), "Neisseria_weaveri": v(),
    "Malassezia_restricta": v(K=2.0, N=0.6), "Malassezia_globosa": v(K=2.0, N=0.4),
    "Malassezia_sympodialis": v(K=1.5), "Malassezia_pachydermatis": v(K=0.6),
    "Dolosigranulum_pigrum": v(N=2.0, K=0.2), "Alloiococcus_otitis": v(K=1.5, N=0.3),
    "Acinetobacter_baumannii": v(K=0.3), "Acinetobacter_nosocomialis": v(K=0.3),
    "Gemella_haemolysans": v(O=1.0), "Gemella_asaccharolytica": v(V=0.5),
    "Tropheryma_whipplei": v(S=0.3, O=0.3),
    "Treponema_succinifaciens": GUT, "Treponema_berlinense": GUT, "Treponema_porcinum": GUT,
    "Treponema_saccharophilum": v(S=0.5),
    "Pyramidobacter_piscolens": v(O=0.6, S=0.3),
    "Bacteroidales_bacterium_KA00251": v(V=0.5), "Bacteroidales_bacterium_KA00344": v(V=0.5),
    "Tissierellia_bacterium_KA00581": v(V=0.5),
}

# Prevotella placeholder species from gut metagenomes
for _s in ["sp_CAG_1031", "sp_CAG_1058", "sp_CAG_1092", "sp_CAG_1124", "sp_CAG_1185", "sp_CAG_1320",
           "sp_CAG_279", "sp_CAG_485", "sp_CAG_520", "sp_CAG_5226", "sp_CAG_617", "sp_CAG_755", "sp_CAG_873",
           "sp_CAG_891", "sp_CAG_924", "sp_AM42_24", "sp_885", "sp_P3_122"]:
    SPECIES["Prevotella_" + _s] = v(S=0.9)

# Hallmark species whose dominance (> ~1%) is strong evidence: (species, threshold log10, class weights)
DOMINANT = [
    ("Lactobacillus_crispatus", -2.0, v(V=3.0)), ("Lactobacillus_iners", -2.0, v(V=3.0)),
    ("Lactobacillus_jensenii", -2.0, v(V=3.0)), ("Gardnerella_vaginalis", -2.0, v(V=3.0)),
    ("Atopobium_vaginae", -2.0, v(V=2.0)), ("Lactobacillus_gasseri", -1.5, v(V=1.5)),
    ("Cutibacterium_acnes", -2.0, v(K=2.0, N=1.0)), ("Malassezia_restricta", -2.0, v(K=2.0)),
    ("Malassezia_globosa", -2.0, v(K=2.0)), ("Micrococcus_luteus", -2.0, v(K=1.5)),
    ("Staphylococcus_epidermidis", -2.0, v(K=1.0, N=1.0)), ("Staphylococcus_capitis", -2.0, v(K=1.5)),
    ("Staphylococcus_hominis", -2.0, v(K=1.5)), ("Staphylococcus_aureus", -2.0, v(N=2.0, K=0.5)),
    ("Corynebacterium_accolens", -2.0, v(N=2.0)), ("Corynebacterium_pseudodiphtheriticum", -2.0, v(N=2.0)),
    ("Dolosigranulum_pigrum", -2.0, v(N=2.0)), ("Moraxella_catarrhalis", -2.0, v(N=1.5)),
    ("Moraxella_nonliquefaciens", -2.0, v(N=1.5)), ("Corynebacterium_tuberculostearicum", -2.0, v(K=1.0, N=1.0)),
    ("Corynebacterium_kroppenstedtii", -2.0, v(K=1.5)), ("Lawsonella_clevelandensis", -2.0, v(K=1.0, N=1.0)),
    ("Streptococcus_mitis", -2.0, v(O=1.5)), ("Streptococcus_oralis", -2.0, v(O=1.5)),
    ("Streptococcus_sanguinis", -2.0, v(O=1.5)), ("Haemophilus_parainfluenzae", -2.0, v(O=1.5)),
    ("Rothia_mucilaginosa", -2.0, v(O=1.5)), ("Prevotella_melaninogenica", -2.0, v(O=1.5)),
    ("Neisseria_subflava", -2.0, v(O=1.5)), ("Veillonella_atypica", -2.0, v(O=1.0)),
    ("Fusobacterium_periodonticum", -2.0, v(O=1.5)),
    # gut taxa that dominate infant / dysbiotic stool but are rare at >1% elsewhere
    ("Escherichia_coli", -2.0, v(S=1.5)), ("Klebsiella_pneumoniae", -2.0, v(S=1.5)),
    ("Enterococcus_faecalis", -2.0, v(S=1.5)), ("Bifidobacterium_longum", -2.0, v(S=1.5)),
    ("Bifidobacterium_breve", -2.0, v(S=1.5)), ("Bifidobacterium_bifidum", -2.0, v(S=1.5)),
    ("Bacteroides_vulgatus", -2.0, v(S=1.5)), ("Bacteroides_fragilis", -2.0, v(S=1.5)),
    ("Enterobacter_cloacae_complex", -2.0, v(S=1.5)), ("Clostridium_perfringens", -2.0, v(S=1.5)),
]

BIAS = v(S=12.0, O=0.0, K=0.0, V=0.0, N=-1.0)
RICHNESS = v()  # weight on observed_species (unused for now)

# "Absence" units: z = sum of p over a set of core taxa; unit = relu(T - z), i.e. it fires
# when the sample has little of that site's core flora, and penalises that site.
SKIN_CORE = ["Cutibacterium_acnes", "Cutibacterium_granulosum", "Propionibacterium_humerusii",
             "Malassezia_restricta", "Malassezia_globosa", "Malassezia_sympodialis", "Micrococcus_luteus",
             "Corynebacterium_tuberculostearicum", "Corynebacterium_kroppenstedtii", "Lawsonella_clevelandensis",
             "Staphylococcus_capitis", "Corynebacterium_accolens", "Kocuria_rhizophila", "Enhydrobacter_aerosaccus",
             "Moraxella_osloensis", "Dermacoccus_nishinomiyaensis", "Kytococcus_sedentarius"]
NASAL_CORE = ["Cutibacterium_acnes", "Corynebacterium_accolens", "Corynebacterium_pseudodiphtheriticum",
              "Corynebacterium_tuberculostearicum", "Dolosigranulum_pigrum", "Moraxella_catarrhalis",
              "Moraxella_nonliquefaciens", "Moraxella_lincolnii", "Lawsonella_clevelandensis", "Anaerococcus_octavius",
              "Corynebacterium_kroppenstedtii", "Haemophilus_influenzae", "Streptococcus_pneumoniae"]
GUT_ABSENCE = (12.0, v(S=-1.0))      # threshold on sum of p over gut-specific taxa
SKIN_ABSENCE = (8.0, v(K=-1.0))
NASAL_ABSENCE = (8.0, v(N=-1.0))
GUT_PRESENCE = (15.0, v(S=0.7))     # relu(z_gut - T): extra stool evidence once gut flora is clearly present
ORAL_ABSENCE = (8.0, v(O=-0.8))
ORAL_VS_VAGINA = -0.3     # oral needs strictly-oral taxa, not only gut-tolerant streptococci/Veillonella


def oral_specific(name):
    a = affinity(name)
    return a[1] >= 0.8 and a[0] == 0 and a[2:].max() == 0


def gut_specific(name):
    a = affinity(name)
    return a[0] >= 0.8 and a[1:].max() == 0


def affinity(name):
    p = name.split("|")
    fam, gen, sp = p[4][3:], p[5][3:], p[6][3:]
    if sp in SPECIES:
        return SPECIES[sp]
    if gen in GENUS:
        return GENUS[gen]
    if fam in FAMILY:
        return FAMILY[fam]
    return v()


def build(features, classes):
    assert list(classes) == C
    nf = len(features)
    nsp = nf - 2
    W0 = np.zeros((5, nf))
    for j in range(nsp):
        W0[:, j] = affinity(features[j])
        if oral_specific(features[j]):
            W0[3, j] = ORAL_VS_VAGINA   # strictly oral taxa are near-absent from the vagina
    W0[:, nf - 1] = RICHNESS
    # logits use p = x + 5 for species features
    b = BIAS + 5.0 * W0[:, :nsp].sum(axis=1)

    idx = {f.split("|")[-1][3:]: i for i, f in enumerate(features[:nsp])}
    units = [(idx[s], t, w) for s, t, w in DOMINANT if s in idx]
    H = len(units) + 5
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((5, H))
    for k, (j, t, w) in enumerate(units):
        W1[k, j] = 1.0
        b1[k] = -t          # relu(x - t)
        W2[:, k] = w
    # absence units: relu(T - sum_j (x_j + 5)) = relu(-sum_j x_j + T - 5 n)
    gut = [j for j in range(nsp) if gut_specific(features[j])]
    skin = [idx[s] for s in SKIN_CORE if s in idx]
    nasal = [idx[s] for s in NASAL_CORE if s in idx]
    for k, (members, (T, w)) in zip([H - 3, H - 2, H - 1], [(gut, GUT_ABSENCE), (skin, SKIN_ABSENCE),
                                                            (nasal, NASAL_ABSENCE)]):
        W1[k, members] = -1.0
        b1[k] = T - 5.0 * len(members)
        W2[:, k] = w
    # presence unit: relu(sum_j (x_j + 5) - T)
    T, w = GUT_PRESENCE
    W1[H - 4, gut] = 1.0
    b1[H - 4] = 5.0 * len(gut) - T
    W2[:, H - 4] = w
    oral = [j for j in range(nsp) if oral_specific(features[j])]
    T, w = ORAL_ABSENCE
    W1[H - 5, oral] = -1.0
    b1[H - 5] = T - 5.0 * len(oral)
    W2[:, H - 5] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
