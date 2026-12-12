"""Hand-written body-site classifier (stool / oral cavity / skin / vagina / nasal cavity).

No training. Every species gets a hand-set "evidence profile": how strongly its presence (and log-abundance)
points to each of the 5 body sites. Profiles are assigned from microbial ecology knowledge, by species name
first, then genus, then family (as a fallback for the many gut taxa of the MetaPhlAn3 database).

With p_i = x_i + 5 (0 when absent, ~1 at 0.01% abundance, 3 at 1%, 5 at 100%), the per-site evidence is
    E_site = sum_i profile_i[site] * p_i
and the logits mix these evidences: each minority site is penalised by the gut evidence (stool is 92% of the
data, so a non-stool call must come with very little gut signal) and, for skin/vagina/nose, by oral evidence.
"""
import numpy as np

ST, OR, SK, VA, NA = range(5)


def P(st=0.0, o=0.0, sk=0.0, v=0.0, n=0.0):
    return (st, o, sk, v, n)


ENV = P(sk=0.3, n=0.2)          # environmental / reagent-contaminant style taxa: weak skin evidence
ENV_FOOD = P(st=0.2, sk=0.2, n=0.1)
ZERO = P()

# ----------------------------------------------------------------------------------------------- families
FAMILY = {
    # gut anaerobes
    "Bacteroidaceae": P(st=1.0), "Barnesiellaceae": P(st=1.0), "Odoribacteraceae": P(st=1.0),
    "Rikenellaceae": P(st=1.0), "Tannerellaceae": P(st=1.0), "Muribaculaceae": P(st=1.0),
    "Dysgonamonadaceae": P(st=0.5), "Prevotellaceae": P(st=1.0),
    "Lachnospiraceae": P(st=1.0), "Ruminococcaceae": P(st=1.0), "Oscillospiraceae": P(st=1.0),
    "Hungateiclostridiaceae": P(st=1.0), "Christensenellaceae": P(st=1.0), "Catabacteriaceae": P(st=1.0),
    "Clostridiaceae": P(st=1.0), "Eubacteriaceae": P(st=1.0), "Erysipelotrichaceae": P(st=1.0),
    "Peptostreptococcaceae": P(st=1.0), "Peptococcaceae": P(st=0.5), "Acidaminococcaceae": P(st=1.0),
    "Selenomonadaceae": P(st=1.0), "Veillonellaceae": P(st=0.7),
    "Coriobacteriaceae": P(st=1.0), "Eggerthellaceae": P(st=1.0), "Bifidobacteriaceae": P(st=1.0),
    "Methanobacteriaceae": P(st=1.0), "Methanomassiliicoccaceae": P(st=1.0),
    "Methanomassiliicoccales_unclassified": P(st=1.0), "Akkermansiaceae": P(st=1.0),
    "Desulfovibrionaceae": P(st=1.0), "Sutterellaceae": P(st=1.0), "Victivallaceae": P(st=1.0),
    "Succinivibrionaceae": P(st=1.0), "Synergistaceae": P(st=0.5), "Clostridiales_unclassified": P(st=1.0),
    "Firmicutes_unclassified": P(st=1.0), "Bacteroidales_unclassified": P(st=0.5),
    "Candidatus_Gastranaerophilales_unclassified": P(st=1.0), "Elusimicrobiaceae": P(st=1.0),
    "Brachyspiraceae": P(st=1.0), "Deferribacteraceae": P(st=0.3), "Proteobacteria_unclassified": P(st=0.8),
    "Cryptosporidiidae": P(st=0.8), "Entamoebidae": P(st=0.8), "Eukaryota_unclassified": P(st=1.0),
    "Hexamitidae": P(st=0.8), "Helicobacteraceae": P(st=0.4), "Spirochaetaceae": P(st=0.8),
    # facultative gut / infant gut
    "Enterobacteriaceae": P(st=1.0), "Morganellaceae": P(st=0.7), "Hafniaceae": P(st=0.7),
    "Enterococcaceae": P(st=0.6), "Aeromonadaceae": P(st=0.3),
    "Lactobacillaceae": P(st=0.5), "Leuconostocaceae": P(st=0.4), "Streptococcaceae": P(st=0.4),
    "Saccharomycetaceae": P(st=0.4), "Debaryomycetaceae": P(st=0.3, o=0.3, v=0.3),
    "Erwiniaceae": P(st=0.2, sk=0.2), "Yersiniaceae": P(st=0.2, sk=0.2),
    "Enterobacterales_unclassified": P(st=0.3),
    # urogenital / skin anaerobic cocci
    "Peptoniphilaceae": P(st=0.2, sk=0.4, v=0.6, n=0.3), "Tissierellia_unclassified": P(v=0.5),
    "Tissierellales_unclassified": P(v=0.3),
    "Mycoplasmataceae": P(v=0.6),
    # oral families
    "Neisseriaceae": P(o=1.2), "Cardiobacteriaceae": P(o=1.2), "Leptotrichiaceae": P(o=1.2),
    "Pasteurellaceae": P(o=0.6), "Actinomycetaceae": P(o=0.8), "Desulfobulbaceae": P(o=1.0),
    "Desulfomicrobiaceae": P(o=1.0), "Clostridiales_Family_XIII_Incertae_Sedis": P(o=1.0),
    "Anaerolineaceae": P(o=1.0),
    # skin
    "Staphylococcaceae": P(sk=0.4, n=0.3), "Corynebacteriaceae": P(sk=0.3, n=0.2),
    "Propionibacteriaceae": P(sk=0.3), "Micrococcaceae": P(sk=0.6, n=0.3),
    "Moraxellaceae": P(sk=0.4, n=0.2), "Malasseziaceae": P(sk=1.5, n=0.4),
    "Brevibacteriaceae": P(sk=0.6, n=0.2), "Dermabacteraceae": P(sk=0.6, n=0.2),
    "Dermacoccaceae": P(sk=0.7, n=0.2), "Dietziaceae": P(sk=0.4), "Intrasporangiaceae": P(sk=0.4),
    "Acetobacteraceae": P(sk=0.3), "Methylobacteriaceae": P(sk=0.5, n=0.2),
    "Sphingomonadaceae": P(sk=0.4, n=0.2), "Deinococcaceae": P(sk=0.5, n=0.2),
    "Rhodobacteraceae": P(sk=0.4, n=0.2),
    "Carnobacteriaceae": P(), "Aerococcaceae": P(sk=0.2, v=0.3),
    "Atopobiaceae": P(o=0.5),
}
ENV_FAMILIES = [
    "Gordoniaceae", "Mycobacteriaceae", "Nocardiaceae", "Tsukamurellaceae", "Williamsiaceae",
    "Geodermatophilaceae", "Microbacteriaceae", "Nocardioidaceae", "Pseudonocardiaceae", "Streptomycetaceae",
    "Nocardiopsaceae", "Cellulomonadaceae", "Promicromonosporaceae", "Sanguibacteraceae", "Nakamurellaceae",
    "Bogoriellaceae", "Rubrobacteraceae", "Patulibacteraceae", "Thermoleophilaceae", "Frankiales_unclassified",
    "Corynebacteriales_unclassified", "Micrococcales_unclassified", "Chitinophagaceae", "Flavobacteriaceae",
    "Sphingobacteriaceae", "Thermaceae", "Bacillaceae", "Bacillales_unclassified", "Paenibacillaceae",
    "Planococcaceae", "Thermoactinomycetaceae", "Aurantimonadaceae", "Bradyrhizobiaceae", "Brucellaceae",
    "Burkholderiaceae", "Caulobacteraceae", "Chelatococcaceae", "Comamonadaceae", "Hyphomicrobiaceae",
    "Oxalobacteraceae", "Phyllobacteriaceae", "Rhizobiaceae", "Rhodospirillaceae", "Rhodospirillales_unclassified",
    "Rhizobiales_unclassified", "Xanthobacteraceae", "Xanthomonadaceae", "Pseudomonadaceae", "Alcaligenaceae",
    "Pectobacteriaceae", "Halomonadaceae", "Rhodanobacteraceae", "Sinobacteraceae", "Chromobacteriaceae",
    "Burkholderiales_unclassified", "Immundisolibacteraceae", "Ectothiorhodospiraceae", "Chromatiaceae",
    "Hydrogenophilaceae", "Sterolibacteriaceae", "Nannocystaceae", "Gemmataceae", "Isosphaeraceae",
    "Leptospiraceae", "Aspergillaceae", "Gammaproteobacteria_unclassified", "Roseiflexaceae",
    "Sphaerobacteraceae", "Listeriaceae",
]
for _f in ENV_FAMILIES:
    FAMILY.setdefault(_f, ENV)

# ------------------------------------------------------------------------------------------------- genera
GENUS = {
    # oral genera
    "Rothia": P(o=1.2, sk=0.1, n=0.1), "Granulicatella": P(o=1.2), "Abiotrophia": P(o=1.2),
    "Gemella": P(o=1.2), "Neisseria": P(o=1.5), "Kingella": P(o=1.2), "Eikenella": P(o=1.2),
    "Simonsiella": P(o=1.2), "Lautropia": P(o=1.2), "Aggregatibacter": P(o=1.2), "Capnocytophaga": P(o=1.2),
    "Leptotrichia": P(o=1.2), "Selenomonas": P(o=1.2), "Centipeda": P(o=1.2), "Catonella": P(o=1.2),
    "Johnsonella": P(o=1.2), "Lachnoanaerobaculum": P(o=1.2), "Oribacterium": P(o=1.2),
    "Stomatobaculum": P(o=1.2), "Shuttleworthia": P(o=1.0), "Mogibacterium": P(o=1.0),
    "Filifactor": P(o=1.2), "Peptoanaerobacter": P(o=1.0), "Tannerella": P(o=1.2), "Alloprevotella": P(o=1.2),
    "Fretibacterium": P(o=1.2), "Pyramidobacter": P(o=0.5), "Jonquetella": P(o=0.3, st=0.2),
    "Scardovia": P(o=1.0), "Parascardovia": P(o=1.0), "Bulleidia": P(o=0.8), "Solobacterium": P(o=0.6, st=0.3),
    "Anaeroglobus": P(o=0.8), "Cardiobacterium": P(o=1.2), "Pseudopropionibacterium": P(o=1.0),
    "Actinomyces": P(o=1.0, st=0.1), "Veillonella": P(st=0.4, o=0.6),
    "Haemophilus": P(o=0.8),
    "Streptococcus": P(o=0.8),
    "Porphyromonas": P(),
    "Fusobacterium": P(st=0.6),
    "Campylobacter": P(st=0.5),
    "Treponema": P(o=1.0),
    "Lactobacillus": P(st=0.5),
    "Pediococcus": P(st=0.4), "Weissella": P(st=0.4), "Leuconostoc": P(st=0.4), "Lactococcus": P(st=0.5),
    # skin / nose genera
    "Cutibacterium": P(sk=1.0, n=0.6), "Malassezia": P(sk=1.5, n=0.4), "Micrococcus": P(sk=0.8, n=0.3),
    "Kocuria": P(sk=0.8, n=0.3), "Kytococcus": P(sk=0.8, n=0.2), "Dermacoccus": P(sk=0.8, n=0.2),
    "Lawsonella": P(sk=1.0, n=1.0), "Brevibacterium": P(sk=0.6, n=0.2), "Brachybacterium": P(sk=0.4),
    "Janibacter": P(sk=0.4), "Acinetobacter": P(sk=0.5, n=0.3), "Psychrobacter": P(sk=0.3),
    "Enhydrobacter": P(sk=0.8, n=0.4), "Roseomonas": P(sk=0.5, n=0.2), "Paracoccus": P(sk=0.5, n=0.2),
    "Dolosigranulum": P(n=2.0, sk=0.2), "Alloiococcus": P(sk=0.8, n=0.6),
    "Staphylococcus": P(sk=0.4, n=0.3),
    "Bacillus": P(st=0.2, sk=0.2),
    "Mobiluncus": P(v=2.0), "Gardnerella": P(v=2.5), "Sneathia": P(v=2.0), "Mageeibacillus": P(v=2.0),
    "Ureaplasma": P(v=1.5), "Alloscardovia": P(v=0.5), "Actinotignum": P(v=0.4), "Varibaculum": P(v=0.5),
    "Propionimicrobium": P(v=0.5), "Eremococcus": P(v=0.5), "Facklamia": P(v=0.4, sk=0.2),
    "Negativicoccus": P(v=0.3, sk=0.2), "Oligella": P(v=0.3),
    "Moraxella": P(n=0.8, o=0.2),
    "Oxalobacter": P(st=1.0),
    "Megasphaera": P(st=0.7),
    "Dialister": P(st=1.0),
}

# ------------------------------------------------------------------------------------------------ species
SPECIES = {
    # ---- oral Streptococcus / non-oral streptococci
    "Streptococcus_mitis": P(o=1.2), "Streptococcus_oralis": P(o=1.2), "Streptococcus_sanguinis": P(o=1.3),
    "Streptococcus_gordonii": P(o=1.3), "Streptococcus_cristatus": P(o=1.3), "Streptococcus_australis": P(o=1.2),
    "Streptococcus_infantis": P(o=1.2), "Streptococcus_peroris": P(o=1.2), "Streptococcus_sinensis": P(o=1.0),
    "Streptococcus_parasanguinis": P(o=0.6, st=0.1), "Streptococcus_salivarius": P(o=0.4, st=0.2),
    "Streptococcus_salivarius_CAG_79": P(o=0.2, st=0.3), "Streptococcus_vestibularis": P(o=0.5, st=0.1),
    "Streptococcus_mutans": P(o=1.2), "Streptococcus_sobrinus": P(o=1.2), "Streptococcus_downei": P(o=1.0),
    "Streptococcus_pneumoniae": P(o=0.6, n=0.4), "Streptococcus_pseudopneumoniae": P(o=0.8, n=0.3),
    "Streptococcus_anginosus_group": P(o=0.6, st=0.2, v=0.2), "Streptococcus_milleri": P(o=0.5, st=0.2),
    "Streptococcus_thermophilus": P(st=0.8), "Streptococcus_gallolyticus": P(st=1.0),
    "Streptococcus_infantarius": P(st=1.0), "Streptococcus_lutetiensis": P(st=1.0),
    "Streptococcus_equinus": P(st=1.0), "Streptococcus_pasteurianus": P(st=1.0),
    "Streptococcus_macedonicus": P(st=0.6), "Streptococcus_agalactiae": P(v=0.8, st=0.4),
    "Streptococcus_pyogenes": P(o=0.3, sk=0.3), "Streptococcus_suis": P(), "Streptococcus_canis": P(),
    "Streptococcus_uberis": P(), "Streptococcus_parauberis": P(), "Streptococcus_troglodytae": P(o=0.6),
    "Streptococcus_urinalis": P(v=0.3), "Streptococcus_hongkongensis": P(),
    "Streptococcus_sp_NLAE_zl_C503": P(st=0.3),
    # ---- Veillonella / Veillonellaceae / Selenomonadaceae
    "Veillonella_atypica": P(st=0.3, o=0.8), "Veillonella_dispar": P(st=0.3, o=0.8),
    "Veillonella_parvula": P(st=0.5, o=0.6), "Veillonella_denticariosi": P(o=1.0),
    "Veillonella_rogosae": P(o=1.0), "Veillonella_tobetsuensis": P(o=1.0), "Veillonella_infantium": P(o=0.8, st=0.3),
    "Veillonella_criceti": P(), "Veillonella_rodentium": P(), "Veillonella_montpellierensis": P(v=0.4, st=0.3),
    "Veillonella_seminalis": P(v=0.4, st=0.2), "Veillonella_sp_CAG_933": P(st=0.8),
    "Veillonellaceae_bacterium_DNF00626": P(v=1.5),
    "Megasphaera_micronuciformis": P(o=0.8, st=0.2), "Megasphaera_sp_BV3C16_1": P(v=2.0),
    "Megasphaera_sp_MJR8396C": P(v=0.8), "Megasphaera_sp_DISK_18": P(st=0.3),
    "Dialister_micraerophilus": P(v=1.0, o=0.2), "Dialister_pneumosintes": P(o=1.0),
    "Mitsuokella_sp_oral_taxon_131": P(o=1.0),
    # ---- Haemophilus
    "Haemophilus_parainfluenzae": P(o=1.0, st=0.2), "Haemophilus_influenzae": P(o=0.5, n=0.6),
    "Haemophilus_haemolyticus": P(o=1.0), "Haemophilus_aegyptius": P(o=0.5, n=0.3),
    "Haemophilus_haemoglobinophilus": P(), "Avibacterium_paragallinarum": P(), "Pasteurella_multocida": P(),
    "Pasteurella_canis": P(), "Pasteurella_dagmatis": P(), "Pasteurella_bettyae": P(v=0.3),
    "Rodentibacter_heylii": P(),
    # ---- Actinomyces & co
    "Actinomyces_europaeus": P(sk=0.4, v=0.3), "Actinomyces_neuii": P(sk=0.4, v=0.5),
    "Actinomyces_radingae": P(sk=0.4), "Actinomyces_turicensis": P(v=0.5, sk=0.3),
    "Actinomyces_urogenitalis": P(v=0.6), "Actinomyces_hordeovulneris": P(), "Actinomyces_cardiffensis": P(o=0.4),
    "Actinomyces_hongkongensis": P(), "Actinomyces_radicidentis": P(o=0.8),
    "Actinobaculum_massiliense": P(v=0.3, sk=0.2), "Arcanobacterium_haemolyticum": P(o=0.3),
    "Trueperella_bernardiae": P(sk=0.3),
    # ---- Bifidobacteriaceae
    "Gardnerella_vaginalis": P(v=2.5), "Bifidobacterium_dentium": P(o=0.6, st=0.5),
    "Bifidobacterium_longum": P(st=1.5), "Bifidobacterium_breve": P(st=1.5), "Bifidobacterium_bifidum": P(st=1.5),
    "Bifidobacterium_adolescentis": P(st=1.2), "Bifidobacterium_pseudocatenulatum": P(st=1.2),
    "Bifidobacterium_catenulatum": P(st=1.2), "Bifidobacterium_animalis": P(st=1.0),
    # ---- Atopobiaceae / Eggerthellaceae
    "Atopobium_vaginae": P(v=2.5), "Atopobium_parvulum": P(o=1.2), "Atopobium_rimae": P(o=1.0),
    "Atopobium_deltae": P(v=0.3), "Atopobium_minutum": P(v=0.3),
    "Olsenella_uli": P(o=1.0), "Olsenella_profusa": P(o=0.8), "Olsenella_scatoligenes": P(st=0.8),
    "Slackia_exigua": P(o=1.0),
    # ---- Prevotella (gut default from family; oral and vaginal overrides)
    "Prevotella_bivia": P(v=1.8), "Prevotella_amnii": P(v=2.0), "Prevotella_timonensis": P(v=1.5),
    "Prevotella_disiens": P(v=1.2), "Prevotella_buccalis": P(v=1.0), "Prevotella_corporis": P(v=0.8, o=0.2),
    "Prevotella_colorans": P(v=0.3, sk=0.2), "Prevotella_bergensis": P(v=0.5, sk=0.3),
    "Prevotella_melaninogenica": P(o=1.2, st=0.1), "Prevotella_histicola": P(o=1.2), "Prevotella_pallens": P(o=1.2),
    "Prevotella_jejuni": P(o=1.0), "Prevotella_salivae": P(o=1.2), "Prevotella_veroralis": P(o=1.2),
    "Prevotella_oris": P(o=1.2), "Prevotella_buccae": P(o=1.0), "Prevotella_denticola": P(o=1.2),
    "Prevotella_intermedia": P(o=1.2), "Prevotella_nigrescens": P(o=1.2), "Prevotella_loescheii": P(o=1.2),
    "Prevotella_oulorum": P(o=1.2), "Prevotella_enoeca": P(o=1.2), "Prevotella_shahii": P(o=1.2),
    "Prevotella_maculosa": P(o=1.2), "Prevotella_multiformis": P(o=1.2), "Prevotella_multisaccharivorax": P(o=1.2),
    "Prevotella_baroniae": P(o=1.2), "Prevotella_dentalis": P(o=1.2), "Prevotella_micans": P(o=1.2),
    "Prevotella_fusca": P(o=1.2), "Prevotella_scopos": P(o=1.2), "Prevotella_pleuritidis": P(o=1.0),
    "Prevotella_oralis": P(o=1.2), "Prevotella_marshii": P(o=1.2), "Prevotella_saccharolytica": P(o=1.0),
    "Prevotella_sp_F0091": P(o=1.2), "Prevotella_sp_MGM2": P(o=0.5), "Prevotella_sp_oral_taxon_299": P(o=1.2),
    "Prevotella_sp_oral_taxon_306": P(o=1.2), "Prevotella_sp_oral_taxon_376": P(o=1.2),
    "Prevotella_sp_oral_taxon_820": P(o=1.2), "Prevotella_sp_oral_taxon_473": P(o=1.2),
    "Prevotella_sp_S7_1_8": P(o=0.6),
    # ---- Porphyromonas
    "Porphyromonas_gingivalis": P(o=1.5), "Porphyromonas_endodontalis": P(o=1.5), "Porphyromonas_catoniae": P(o=1.5),
    "Porphyromonas_sp_oral_taxon_278": P(o=1.5), "Porphyromonas_asaccharolytica": P(v=0.5, st=0.3),
    "Porphyromonas_uenonis": P(v=0.8, st=0.2), "Porphyromonas_somerae": P(v=0.6, sk=0.2),
    "Porphyromonas_sp_HMSC065F10": P(v=0.3, sk=0.2),
    "Bacteroidetes_bacterium_oral_taxon_272": P(o=1.2), "Bacteroidetes_oral_taxon_274": P(o=1.2),
    "Bacteroidales_bacterium_KA00251": P(v=0.8), "Bacteroidales_bacterium_KA00344": P(v=0.8),
    "Bacteroides_pyogenes": P(), "Bacteroides_heparinolyticus": P(o=0.3), "Bacteroides_zoogleoformans": P(o=0.3),
    "Bacteroides_coagulans": P(v=0.3, st=0.3),
    # ---- Fusobacteria
    "Fusobacterium_nucleatum": P(o=1.0, st=0.1), "Fusobacterium_periodonticum": P(o=1.3),
    "Fusobacterium_hwasookii": P(o=1.3), "Fusobacterium_sp_oral_taxon_370": P(o=1.3),
    "Fusobacterium_necrophorum": P(o=0.5), "Fusobacterium_gonidiaformans": P(v=0.4),
    "Fusobacterium_equinum": P(), "Fusobacterium_necrogenes": P(), "Cetobacterium_somerae": P(st=0.5),
    # ---- Campylobacter
    "Campylobacter_concisus": P(o=1.0, st=0.1), "Campylobacter_showae": P(o=1.3), "Campylobacter_rectus": P(o=1.3),
    "Campylobacter_gracilis": P(o=1.3), "Campylobacter_curvus": P(o=0.8), "Campylobacter_ureolyticus": P(v=0.6, st=0.2),
    "Campylobacter_jejuni": P(st=1.0), "Campylobacter_coli": P(st=1.0), "Campylobacter_hominis": P(st=1.0),
    # ---- Treponema (gut ones)
    "Treponema_succinifaciens": P(st=1.0), "Treponema_berlinense": P(st=1.0), "Treponema_porcinum": P(st=1.0),
    "Treponema_saccharophilum": P(st=0.5),
    # ---- other oral Firmicutes / misc
    "Eubacterium_brachy": P(o=1.0), "Eubacterium_infirmum": P(o=1.0), "Eubacterium_minutum": P(o=1.0),
    "Eubacterium_nodatum": P(o=1.0), "Eubacterium_saphenum": P(o=1.0), "Eubacterium_sulci": P(o=1.2),
    "Eubacterium_yurii": P(o=1.0), "Pseudoramibacter_alactolyticus": P(o=0.8),
    "Peptostreptococcus_stomatis": P(o=0.8, st=0.2), "Peptostreptococcaceae_bacterium_oral_taxon_113": P(o=1.0),
    "Lachnospiraceae_bacterium_oral_taxon_096": P(o=1.0), "Parvimonas_micra": P(o=0.8, st=0.3),
    "Parvimonas_sp_oral_taxon_110": P(o=1.0), "Parvimonas_sp_oral_taxon_393": P(o=1.0),
    "Parvimonas_sp_KA00067": P(v=0.6), "Peptoniphilus_sp_oral_taxon_386": P(o=0.8),
    "Peptoniphilus_sp_BV3C26": P(v=1.2), "Peptoniphilus_sp_DNF00840": P(v=1.0),
    "Tissierellia_bacterium_KA00581": P(v=0.8), "Anaerococcus_vaginalis": P(v=0.8, sk=0.3, n=0.2),
    "Anaerococcus_tetradius": P(v=0.8, sk=0.3), "Finegoldia_magna": P(v=0.5, sk=0.5, n=0.3, st=0.1),
    "Criibacterium_bergeronii": P(o=0.5), "Methanobrevibacter_oralis": P(o=1.0),
    "Propionibacterium_acidifaciens": P(o=1.0), "Propionibacterium_sp_oral_taxon_192": P(o=1.0),
    "Corynebacterium_matruchotii": P(o=1.5), "Corynebacterium_durum": P(o=1.2),
    "Ottowia_sp_oral_taxon_894": P(o=1.0), "Anaerolineaceae_bacterium_oral_taxon_439": P(o=1.0),
    "Tannerella_sp_oral_taxon_808": P(o=1.2), "Tannerella_sp_oral_taxon_HOT_286": P(o=1.2),
    "Actinobaculum_sp_oral_taxon_183": P(o=1.0),
    "Gemella_asaccharolytica": P(v=0.6), "Gemella_bergeri": P(o=0.6),
    "Kingella_kingae": P(o=1.0, n=0.2), "Kingella_negevensis": P(o=0.6),
    "Neisseria_gonorrhoeae": P(v=0.5), "Neisseria_meningitidis": P(o=1.0),
    "Neisseria_animaloris": P(), "Neisseria_canis": P(), "Neisseria_zoodegmatis": P(), "Neisseria_dumasiana": P(),
    "Neisseria_weaveri": P(), "Neisseria_shayeganii": P(o=0.5),
    "Morococcus_cerebrosus": P(o=1.0), "Prolinoborus_fasciculus": P(),
    "Laribacter_hongkongensis": P(st=0.3), "Microvirgula_aerodenitrificans": P(), "Vogesella_sp_EB": P(),
    "Capnocytophaga_canimorsus": P(), "Capnocytophaga_canis": P(), "Capnocytophaga_cynodegmi": P(),
    "Helicobacter_pylori": P(st=0.6, o=0.1),
    "Mycoplasma_hominis": P(v=1.5), "Mycoplasma_bovis": P(), "Mycoplasma_cynos": P(), "Mycoplasma_hyorhinis": P(),
    "Mycoplasma_sp_HU2014": P(),
    "Candida_albicans": P(st=0.3, o=0.3, v=0.6), "Candida_dubliniensis": P(o=0.3, v=0.3),
    "Candida_parapsilosis": P(st=0.3, sk=0.3), "Candida_orthopsilosis": P(sk=0.2),
    "Candida_tropicalis": P(st=0.3),
    # ---- Lactobacillus
    "Lactobacillus_crispatus": P(v=2.5), "Lactobacillus_iners": P(v=2.5), "Lactobacillus_jensenii": P(v=2.5),
    "Lactobacillus_gasseri": P(v=1.2, st=0.4), "Lactobacillus_paragasseri": P(v=1.0, st=0.3),
    "Lactobacillus_vaginalis": P(v=1.0, st=0.3), "Lactobacillus_coleohominis": P(v=0.8, st=0.2),
    "Lactobacillus_johnsonii": P(st=0.4, v=0.3), "Lactobacillus_mucosae": P(st=0.5, v=0.2),
    "Lactobacillus_salivarius": P(st=0.6), "Lactobacillus_ruminis": P(st=1.0),
    "Lactobacillus_rogosae": P(st=1.0), "Lactobacillus_oris": P(o=0.4, st=0.3), "Lactobacillus_fermentum": P(st=0.5),
    "Lactobacillus_rhamnosus": P(st=0.6), "Lactobacillus_reuteri": P(st=0.6), "Lactobacillus_acidophilus": P(st=0.5),
    "Lactobacillus_delbrueckii": P(st=0.7), "Lactobacillus_plantarum": P(st=0.6),
    "Aerococcus_christensenii": P(v=2.0), "Aerococcus_urinae": P(v=0.5, sk=0.2),
    "Aerococcus_sanguinicola": P(v=0.3, sk=0.2),
    # ---- Enterobacteriaceae & infant gut
    "Escherichia_coli": P(st=1.3), "Klebsiella_pneumoniae": P(st=1.3), "Klebsiella_oxytoca": P(st=1.3),
    "Klebsiella_variicola": P(st=1.3), "Klebsiella_michiganensis": P(st=1.3), "Klebsiella_quasipneumoniae": P(st=1.3),
    "Klebsiella_aerogenes": P(st=1.2), "Klebsiella_grimontii": P(st=1.2), "Enterobacter_cloacae_complex": P(st=1.2),
    "Citrobacter_freundii": P(st=1.2), "Citrobacter_koseri": P(st=1.2), "Proteus_mirabilis": P(st=0.8),
    "Morganella_morganii": P(st=0.8), "Hafnia_alvei": P(st=0.8), "Hafnia_paralvei": P(st=0.8),
    "Enterococcus_faecalis": P(st=1.3), "Enterococcus_faecium": P(st=1.3), "Enterococcus_avium": P(st=1.0),
    "Enterococcus_durans": P(st=0.8), "Enterococcus_hirae": P(st=0.8), "Enterococcus_gallinarum": P(st=0.8),
    "Enterococcus_casseliflavus": P(st=0.8), "Enterococcus_raffinosus": P(st=0.8),
    "Clostridium_perfringens": P(st=1.3), "Clostridium_neonatale": P(st=1.3), "Clostridium_paraputrificum": P(st=1.3),
    "Clostridium_butyricum": P(st=1.2), "Clostridium_innocuum": P(st=1.3), "Erysipelatoclostridium_ramosum": P(st=1.3),
    "Clostridioides_difficile": P(st=1.3), "Bacteroides_fragilis": P(st=1.3), "Bacteroides_vulgatus": P(st=1.3),
    "Bacteroides_dorei": P(st=1.3), "Bacteroides_thetaiotaomicron": P(st=1.3), "Bacteroides_uniformis": P(st=1.3),
    "Faecalibacterium_prausnitzii": P(st=1.5), "Eubacterium_rectale": P(st=1.5), "Akkermansia_muciniphila": P(st=1.3),
    "Serratia_marcescens": P(st=0.6, sk=0.2),
    # ---- Staphylococcus
    "Staphylococcus_aureus": P(n=1.5, sk=0.6, st=0.2), "Staphylococcus_epidermidis": P(sk=0.7, n=0.9, st=0.3),
    "Staphylococcus_capitis": P(sk=1.0, n=0.6, st=0.1), "Staphylococcus_hominis": P(sk=1.0, n=0.5),
    "Staphylococcus_haemolyticus": P(sk=0.5, n=0.3, st=0.4), "Staphylococcus_lugdunensis": P(sk=0.6, n=0.6),
    "Staphylococcus_warneri": P(sk=0.6, n=0.3), "Staphylococcus_pasteuri": P(sk=0.6, n=0.3),
    "Staphylococcus_saprophyticus": P(sk=0.5, v=0.3), "Staphylococcus_auricularis": P(sk=1.0),
    "Staphylococcus_caprae": P(sk=0.6, n=0.3), "Staphylococcus_cohnii": P(sk=0.5), "Staphylococcus_simulans": P(sk=0.4),
    "Staphylococcus_pettenkoferi": P(sk=0.6, n=0.3), "Staphylococcus_petrasii": P(sk=0.4),
    "Staphylococcus_argenteus": P(n=0.6, sk=0.3), "Staphylococcus_schweitzeri": P(n=0.4),
    "Staphylococcus_equorum": P(st=0.3, sk=0.2), "Staphylococcus_xylosus": P(st=0.3, sk=0.2),
    "Staphylococcus_carnosus": P(st=0.3), "Staphylococcus_succinus": P(st=0.2), "Staphylococcus_condimenti": P(st=0.2),
    "Staphylococcus_piscifermentans": P(st=0.2), "Staphylococcus_vitulinus": P(st=0.2),
    "Staphylococcus_pseudintermedius": P(sk=0.2), "Staphylococcus_schleiferi": P(sk=0.2),
    "Macrococcus_caseolyticus": P(st=0.2),
    # ---- Corynebacterium
    "Corynebacterium_accolens": P(n=1.5, sk=0.4), "Corynebacterium_pseudodiphtheriticum": P(n=1.5, sk=0.2, o=0.1),
    "Corynebacterium_tuberculostearicum": P(sk=1.0, n=1.0), "Corynebacterium_kroppenstedtii": P(sk=0.8, n=0.8),
    "Corynebacterium_simulans": P(sk=0.7, n=0.7), "Corynebacterium_aurimucosum": P(sk=0.7, v=0.3, n=0.3),
    "Corynebacterium_pseudogenitalium": P(sk=0.6, n=0.8), "Corynebacterium_afermentans": P(sk=0.8, n=0.4),
    "Corynebacterium_amycolatum": P(sk=0.8, v=0.3, n=0.3), "Corynebacterium_jeikeium": P(sk=0.8, n=0.3),
    "Corynebacterium_resistens": P(sk=0.8), "Corynebacterium_minutissimum": P(sk=0.8, n=0.3),
    "Corynebacterium_coyleae": P(sk=0.6, v=0.3), "Corynebacterium_striatum": P(sk=0.8, n=0.5),
    "Corynebacterium_imitans": P(sk=0.6), "Corynebacterium_lipophiloflavum": P(sk=0.6),
    "Corynebacterium_singulare": P(sk=0.6), "Corynebacterium_ureicelerivorans": P(sk=0.6),
    "Corynebacterium_riegelii": P(sk=0.5, v=0.3), "Corynebacterium_urealyticum": P(sk=0.6),
    "Corynebacterium_freneyi": P(sk=0.5), "Corynebacterium_otitidis": P(sk=0.8),
    "Corynebacterium_genitalium": P(sk=0.4, v=0.4), "Corynebacterium_glucuronolyticum": P(v=0.5, sk=0.3),
    "Corynebacterium_mastitidis": P(sk=0.5), "Corynebacterium_falsenii": P(sk=0.5),
    "Corynebacterium_tuscaniense": P(sk=0.4), "Corynebacterium_pyruviciproducens": P(sk=0.4),
    "Corynebacterium_appendicis": P(sk=0.4), "Corynebacterium_argentoratense": P(o=0.3, n=0.3),
    "Corynebacterium_diphtheriae": P(o=0.2, n=0.3), "Corynebacterium_sp_HMSC04H06": P(sk=0.6, n=0.6),
    "Corynebacterium_sp_HMSC058E07": P(sk=0.6, n=0.6), "Corynebacterium_sp_HMSC078H07": P(sk=0.6, n=0.6),
    "Corynebacterium_sp_HMSC08A12": P(sk=0.6, n=0.6), "Corynebacterium_sp_HMSC29G08": P(sk=0.6, n=0.6),
    "Corynebacterium_sp_NML130628": P(sk=0.4), "Corynebacterium_sp_NML140438": P(sk=0.4),
    "Corynebacterium_kefirresidentii": P(sk=0.6, n=0.6),
    "Corynebacterium_glutamicum": P(), "Corynebacterium_efficiens": P(), "Corynebacterium_callunae": P(),
    "Corynebacterium_casei": P(st=0.2), "Corynebacterium_variabile": P(st=0.2), "Corynebacterium_ammoniagenes": P(sk=0.3),
    # ---- Cutibacterium / Propionibacteriaceae
    "Cutibacterium_acnes": P(sk=1.5, n=1.2), "Cutibacterium_avidum": P(sk=1.0, n=0.5, v=0.2),
    "Cutibacterium_granulosum": P(sk=1.0, n=0.8), "Propionibacterium_humerusii": P(sk=1.0, n=0.8),
    "Propionibacterium_namnetense": P(sk=0.8, n=0.5), "Propionibacterium_freudenreichii": P(st=0.4),
    "Acidipropionibacterium_acidipropionici": P(st=0.2), "Propionibacteriaceae_bacterium_NML_130396": P(sk=0.4),
    # ---- Malassezia / skin Actinobacteria
    "Malassezia_restricta": P(sk=2.0, n=0.6), "Malassezia_globosa": P(sk=2.0, n=0.5),
    "Malassezia_sympodialis": P(sk=1.5, n=0.4), "Malassezia_pachydermatis": P(sk=0.5),
    "Micrococcus_luteus": P(sk=1.2, n=0.4), "Kocuria_rhizophila": P(sk=1.0, n=0.3), "Kocuria_kristinae": P(sk=0.8),
    "Kocuria_palustris": P(sk=0.8), "Dermabacter_hominis": P(sk=0.8, n=0.2), "Dermabacter_vaginalis": P(v=0.4, sk=0.3),
    "Rothia_mucilaginosa": P(o=1.3, sk=0.1, n=0.1), "Rothia_dentocariosa": P(o=1.3), "Rothia_aeria": P(o=1.3),
    "Tropheryma_whipplei": P(st=0.3, o=0.2),
    # ---- nose
    "Moraxella_catarrhalis": P(n=1.5, o=0.3), "Moraxella_nonliquefaciens": P(n=1.5, o=0.2),
    "Moraxella_lincolnii": P(n=1.0), "Moraxella_lacunata": P(n=1.0), "Moraxella_atlantae": P(n=0.4),
    "Moraxella_osloensis": P(sk=1.0, n=0.6), "Moraxella_canis": P(), "Moraxella_sp_VT_16_12": P(n=0.4, sk=0.3),
    # ---- other skin
    "Enhydrobacter_aerosaccus": P(sk=0.8, n=0.4), "Roseomonas_mucosa": P(sk=0.8, n=0.4),
    "Paracoccus_yeei": P(sk=0.6, n=0.3), "Acinetobacter_johnsonii": P(sk=0.6, n=0.3),
    "Acinetobacter_lwoffii": P(sk=0.6, n=0.3), "Acinetobacter_radioresistens": P(sk=0.6, n=0.3),
    "Acinetobacter_junii": P(sk=0.5, n=0.3), "Acinetobacter_baumannii": P(st=0.2, sk=0.2),
    "Alcaligenes_faecalis": P(st=0.3, sk=0.2), "Oxalobacter_formigenes": P(st=1.0),
    "Parasutterella_excrementihominis": P(st=1.0), "Sutterella_parvirubra": P(st=1.0),
    "Pseudomonas_aeruginosa_group": P(st=0.2, sk=0.2),
    "Stenotrophomonas_maltophilia": P(st=0.2, sk=0.3, n=0.2),
    "Listeria_monocytogenes": P(st=0.3), "Bacillus_clausii": P(st=0.5), "Bacillus_coagulans": P(st=0.5),
    "Bacillus_cereus_group": P(st=0.3, sk=0.1), "Bacillus_intestinalis": P(st=0.4),
    "Weeksella_virosa": P(v=0.3), "Brevibacterium_mcbrellneri": P(sk=0.4, v=0.2),
}


def species_profile(feature):
    parts = feature.split("|")
    sp = parts[-1][3:]
    genus = parts[5][3:] if len(parts) > 5 else ""
    fam = parts[4][3:] if len(parts) > 4 else ""
    if sp in SPECIES:
        return SPECIES[sp]
    # oral taxa named after their origin
    if "_oral_taxon_" in sp or sp.endswith("_oral") or sp.endswith("_orale") or sp.endswith("_oralis"):
        return P(o=1.0)
    if genus in GENUS:
        return GENUS[genus]
    if sp.split("_")[0] in GENUS:            # species filed under another genus/placeholder
        return GENUS[sp.split("_")[0]]
    if fam in FAMILY:
        return FAMILY[fam]
    return ZERO


# How logits mix the five evidences (rows: logit, columns: evidence st, o, sk, v, n).
MIX = np.array([
    #  st     o     sk    v     n
    [1.00, -0.20, 0.00, 0.00, 0.00],  # stool
    [-0.60, 1.00, 0.00, 0.00, 0.00],  # oral cavity
    [-0.60, -0.30, 1.00, 0.00, 0.00],  # skin
    [-0.60, -0.30, 0.00, 1.00, 0.00],  # vagina
    [-0.60, -0.30, 0.00, 0.00, 1.00],  # nasal cavity
])
BIAS = np.array([3.0, 0.0, 0.0, 0.0, -1.5])
OBS_WEIGHT_STOOL = 0.03   # a bit more stool evidence the more species are detected


def build(features, classes):
    assert list(classes) == ["stool", "oralcavity", "skin", "vagina", "nasalcavity"]
    n_feat = len(features)
    E = np.zeros((5, n_feat))
    for i, f in enumerate(features):
        if f.startswith("k__"):
            E[:, i] = species_profile(f)
    W0 = MIX @ E
    # x enters as log10(a + 1e-5); evidence uses p = x + 5, so fold the +5 into the bias
    b = BIAS + 5.0 * W0.sum(axis=1)
    obs_idx = features.index("observed_species")
    W0[ST, obs_idx] += OBS_WEIGHT_STOOL
    return {"W0": W0.astype(np.float64), "b": b.astype(np.float64)}
