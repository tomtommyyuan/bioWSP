import numpy as np


def build(features, classes):
    """Hand-written ecological scores; no data access, estimation, or fitting.

    The linear branch scores log abundance above the nondetection floor.
    Hidden units soften very large community scores and reward substantial
    abundance of particularly informative species. All constants are fixed.
    """
    n = len(features)
    ci = {name: i for i, name in enumerate(classes)}
    si = {}
    taxa = []
    for i, feature in enumerate(features):
        lineage = dict(p.split('__', 1) for p in feature.split('|') if '__' in p)
        if 's' in lineage:
            si[lineage['s']] = i
            taxa.append((i, lineage.get('g', ''), lineage['s']))
    taxon_columns = [i for i, _, _ in taxa]
    W0 = np.zeros((len(classes), n), dtype=np.float64)

    def put(i, **scores):
        W0[:, i] = 0.0
        for site, value in scores.items():
            W0[ci[site], i] = value

    def species(names, **scores):
        for name in names.split():
            if name in si:
                put(si[name], **scores)

    # Genus-level defaults. Species-level exceptions below take precedence,
    # including organisms whose lineage genus differs from their species name.
    gut_core = set('''Bacteroides Parabacteroides Alistipes Barnesiella
        Odoribacter Butyricimonas Coprobacter Faecalibacterium Roseburia
        Blautia Ruminococcus Coprococcus Dorea Anaerostipes Agathobaculum
        Fusicatenibacter Subdoligranulum Gemmiger Anaerotruncus Butyricicoccus
        Intestinimonas Oscillibacter Lawsonibacter Ruthenibacterium
        Christensenella Akkermansia'''.split())
    gut_other = set('''Absiella Acetatifactor Acetivibrio Acidaminococcus
        Adlercreutzia Allisonella Anaerofustis Anaerofilum Anaeromassilibacillus
        Anaerosporobacter Anaerotignum Asaccharobacter Bacteroidales_unclassified
        Bifidobacterium Bilophila Brachyspira Butyrivibrio Catabacter
        Catenibacterium Cellulosilyticum Cloacibacillus Clostridioides Clostridium
        Clostridiales_unclassified Collinsella Coprobacillus Denitrobacterium
        Desulfovibrio Dielma Eggerthella Eisenbergiella Elusimicrobium Enorma
        Enterorhabdus Erysipelatoclostridium Eubacterium Eubacteriaceae_unclassified
        Faecalibaculum Faecalicatena Faecalicoccus Faecalitalea Flavonifractor
        Gordonibacter Harryflintia Holdemanella Holdemania Hungatella
        Hydrogenoanaerobacterium Ileibacterium Intestinibacter Lachnoclostridium
        Lachnospira Lachnospiraceae_unclassified Lactonifactor Marvinbryantia
        Massiliomicrobiota Mediterranea Megamonas Mitsuokella Monoglobus
        Mucispirillum Muribaculum Murimonas Oxalobacter Paeniclostridium
        Paraclostridium Paraprevotella Parasutterella Phascolarctobacterium
        Pseudoflavonifractor Rikenella Robinsoniella Romboutsia
        Ruminococcaceae_unclassified Sellimonas Succinatimonas Sutterella
        Terrisporobacter Turicibacter Turicimonas Tyzzerella Victivallis
        Methanomassiliicoccus Methanomassiliicoccales_unclassified
        Candidatus_Methanomethylophilus Candidatus_Gastranaerophilales_unclassified
        Candidatus_Stoquefichus Blastocystis Entamoeba Giardia Cryptosporidium'''.split())
    enteric = set('''Escherichia Klebsiella Citrobacter Enterobacter Enterococcus
        Cronobacter Salmonella Shigella Proteus Providencia Morganella Hafnia
        Raoultella Kluyvera Yersinia Edwardsiella Plesiomonas Aeromonas
        Atlantibacter Cedecea Buttiauxella Leclercia Pseudescherichia'''.split())
    oral_core = set('''Abiotrophia Aggregatibacter Alloprevotella Anaeroglobus
        Bulleidia Capnocytophaga Cardiobacterium Catonella Centipeda Eikenella
        Filifactor Fretibacterium Gemella Granulicatella Johnsonella Kingella
        Lachnoanaerobaculum Lautropia Leptotrichia Oribacterium Parascardovia
        Peptoanaerobacter Pseudoramibacter Rothia Scardovia Selenomonas
        Shuttleworthia Simonsiella Solobacterium Stomatobaculum Tannerella'''.split())
    skin_genera = set('''Brevibacterium Dermabacter Dermacoccus Micrococcus
        Kocuria Kytococcus Cutibacterium Lawsonella Malassezia'''.split())
    skin_weak = set('''Acinetobacter Aerococcus Arthrobacter Brachybacterium
        Corynebacterium Dietzia Enhydrobacter Gordonia Helcococcus Janibacter
        Jeotgalicoccus Macrococcus Microbacterium Ornithinimicrobium
        Propionimicrobium Psychrobacter Roseomonas Tsukamurella'''.split())
    environmental = set('''Achromobacter Acidovorax Agrobacterium Bacillus
        Brevundimonas Chryseobacterium Comamonas Cupriavidus Deinococcus Delftia
        Elizabethkingia Empedobacter Massilia Methylobacterium Methylorubrum
        Ochrobactrum Pantoea Paracoccus Pseudomonas Ralstonia Rhizobium
        Rhodococcus Sphingobacterium Sphingobium Sphingomonas Sphingopyxis
        Stenotrophomonas'''.split())

    for i, genus, name in taxa:
        if genus in gut_core:
            put(i, stool=0.65)
        elif genus in gut_other:
            put(i, stool=0.42)
        elif genus in enteric:
            put(i, stool=0.38)
        elif genus in oral_core:
            put(i, oralcavity=0.55)
        elif genus in skin_genera:
            put(i, skin=0.50, nasalcavity=0.15)
        elif genus in skin_weak:
            put(i, skin=0.25, nasalcavity=0.10)
        elif genus in environmental:
            put(i, skin=0.08)
        elif genus == 'Staphylococcus':
            put(i, skin=0.50, nasalcavity=0.30)
        elif genus == 'Streptococcus':
            put(i, oralcavity=0.40, stool=0.05)
        elif genus == 'Actinomyces':
            put(i, oralcavity=0.45)
        elif genus == 'Neisseria':
            put(i, oralcavity=0.50, nasalcavity=0.10)
        elif genus == 'Haemophilus':
            put(i, oralcavity=0.35, nasalcavity=0.15)
        elif genus == 'Veillonella':
            put(i, oralcavity=0.40, stool=0.08)
        elif genus in ('Porphyromonas', 'Fusobacterium', 'Treponema'):
            put(i, oralcavity=0.40)
        elif genus == 'Prevotella':
            put(i, oralcavity=0.45)
        elif genus == 'Atopobium':
            put(i, oralcavity=0.45)
        elif genus == 'Lactobacillus':
            put(i, stool=0.12, oralcavity=0.06, vagina=0.10)
        elif genus == 'Anaerococcus':
            put(i, skin=0.35, vagina=0.25, nasalcavity=0.10)
        elif genus == 'Peptoniphilus':
            put(i, skin=0.30, vagina=0.30, nasalcavity=0.10)
        elif genus in ('Gardnerella', 'Sneathia', 'Mobiluncus', 'Ureaplasma', 'Mageeibacillus'):
            put(i, vagina=0.85)
        elif genus == 'Moraxella':
            put(i, skin=0.10, nasalcavity=0.55)
        elif genus == 'Dolosigranulum':
            put(i, skin=0.10, nasalcavity=1.20)
        elif genus == 'Methanosphaera':
            put(i, stool=0.45)

        # Oral taxon identifiers override miscellaneous placeholder genera.
        if 'oral_taxon' in name:
            put(i, oralcavity=0.50)
        # These assembled gut species carry useful evidence even when their
        # lineage is a placeholder; do not apply this to all unnamed species.
        elif '_CAG_' in name and genus in (
            'Prevotella', 'Firmicutes_unclassified', 'Bacteroidales_unclassified',
            'Bacteroides', 'Clostridium', 'Eubacterium', 'Ruminococcus',
            'Blautia', 'Brachyspira', 'Butyrivibrio',
        ):
            put(i, stool=0.42)

    # Gut/oral genus ambiguities and historical taxonomy.
    species('''Prevotella_copri Prevotella_stercorea Eubacterium_rectale
        Eubacterium_eligens Eubacterium_hallii Eubacterium_siraeum
        Ruminococcus_gnavus Ruminococcus_torques Methanobrevibacter_smithii''', stool=0.70)
    species('''Bacteroides_pectinophilus Clostridium_leptum Clostridium_hiranonis
        Dialister_succinatiphilus Dialister_sp_CAG_357 Olsenella_scatoligenes
        Slackia_isoflavoniconvertens Treponema_succinifaciens
        Treponema_saccharophilum Treponema_berlinense
        Fusobacterium_mortiferum Fusobacterium_varium Fusobacterium_ulcerans
        Megasphaera_elsdenii Megasphaera_hexanoica Megasphaera_stantonii''', stool=0.45)
    species('''Campylobacter_jejuni Campylobacter_coli Campylobacter_hominis
        Campylobacter_hyointestinalis Campylobacter_upsaliensis''', stool=0.40)
    species('''Bifidobacterium_longum Bifidobacterium_breve Bifidobacterium_bifidum
        Bifidobacterium_adolescentis Bifidobacterium_catenulatum
        Bifidobacterium_pseudocatenulatum''', stool=0.65)
    species('Bifidobacterium_dentium', stool=0.25, oralcavity=0.20)
    species('''Streptococcus_thermophilus Streptococcus_gallolyticus
        Streptococcus_equinus Streptococcus_infantarius Streptococcus_lutetiensis
        Streptococcus_pasteurianus Streptococcus_macedonicus
        Lactobacillus_ruminis Lactobacillus_mucosae Lactobacillus_rogosae''', stool=0.35)
    species('Dialister_invisus', stool=0.22, oralcavity=0.18)

    species('''Streptococcus_mitis Streptococcus_oralis Streptococcus_sanguinis
        Streptococcus_gordonii Streptococcus_parasanguinis Streptococcus_cristatus
        Streptococcus_australis Streptococcus_infantis Streptococcus_peroris
        Streptococcus_mutans Streptococcus_sobrinus Streptococcus_vestibularis
        Streptococcus_sinensis''', oralcavity=0.60)
    species('Streptococcus_salivarius Streptococcus_salivarius_CAG_79', oralcavity=0.45, stool=0.10)
    species('Streptococcus_anginosus_group Streptococcus_milleri', oralcavity=0.30, vagina=0.12)
    species('''Corynebacterium_matruchotii Corynebacterium_durum
        Bacteroides_heparinolyticus Eubacterium_brachy Eubacterium_infirmum
        Eubacterium_minutum Eubacterium_nodatum Eubacterium_saphenum
        Eubacterium_sulci Methanobrevibacter_oralis Olsenella_uli Olsenella_profusa
        Slackia_exigua Dialister_pneumosintes Peptostreptococcus_stomatis
        Propionibacterium_acidifaciens Pseudopropionibacterium_propionicum
        Campylobacter_concisus Campylobacter_curvus Campylobacter_gracilis
        Campylobacter_rectus Campylobacter_showae''', oralcavity=0.55)
    species('''Prevotella_melaninogenica Prevotella_histicola Prevotella_salivae
        Prevotella_pallens Prevotella_oralis Prevotella_oris Prevotella_denticola
        Porphyromonas_gingivalis Porphyromonas_endodontalis Porphyromonas_catoniae
        Fusobacterium_nucleatum Fusobacterium_periodonticum''', oralcavity=0.60)
    species('Haemophilus_parainfluenzae', oralcavity=0.65, nasalcavity=0.10)
    species('Neisseria_subflava Neisseria_flavescens Neisseria_mucosa Neisseria_sicca', oralcavity=0.60, nasalcavity=0.08)
    species('Rothia_mucilaginosa Rothia_dentocariosa Rothia_aeria', oralcavity=0.60, nasalcavity=0.08)
    species('Megasphaera_micronuciformis', oralcavity=0.40, stool=0.08)
    species('Parvimonas_micra', oralcavity=0.40, stool=0.10)
    species('Peptostreptococcus_anaerobius', stool=0.15, oralcavity=0.15, vagina=0.15)

    # Vaginal community states: Lactobacillus dominated and diverse anaerobic.
    species('Lactobacillus_crispatus Lactobacillus_iners Lactobacillus_jensenii', vagina=0.90)
    species('Lactobacillus_gasseri Lactobacillus_paragasseri', vagina=0.65, oralcavity=0.08, stool=0.08)
    species('Lactobacillus_vaginalis Lactobacillus_coleohominis', vagina=0.75)
    species('Gardnerella_vaginalis', vagina=0.95)
    species('Atopobium_vaginae Sneathia_amnii', vagina=0.90)
    species('Prevotella_bivia', vagina=0.70, oralcavity=0.08)
    species('Prevotella_amnii', vagina=0.85)
    species('Prevotella_timonensis Prevotella_disiens', vagina=0.75)
    species('Prevotella_buccalis Prevotella_corporis', vagina=0.30, oralcavity=0.25)
    species('''Megasphaera_sp_BV3C16_1 Megasphaera_sp_MJR8396C
        Peptoniphilus_sp_BV3C26 Peptoniphilus_sp_DNF00840
        Mycoplasma_hominis Aerococcus_christensenii''', vagina=0.80)
    species('Dialister_micraerophilus', vagina=0.55)
    species('''Streptococcus_agalactiae Actinomyces_turicensis
        Actinomyces_urogenitalis Corynebacterium_genitalium
        Corynebacterium_pseudogenitalium Corynebacterium_lipophiloflavum''', vagina=0.40, skin=0.10)
    species('Neisseria_gonorrhoeae', vagina=0.65)
    species('Porphyromonas_asaccharolytica Porphyromonas_uenonis Porphyromonas_somerae', vagina=0.35, skin=0.15)
    species('Anaerococcus_vaginalis', skin=0.35, vagina=0.40)
    species('Dermabacter_vaginalis', skin=0.35, vagina=0.40)
    species('Varibaculum_cambriense', skin=0.25, vagina=0.30)
    species('Alloscardovia_omnicolens', stool=0.15, vagina=0.15)

    # Shared skin/nasal inhabitants need graded rather than exclusive evidence.
    species('Cutibacterium_acnes', skin=0.65, nasalcavity=0.40)
    species('Cutibacterium_granulosum Cutibacterium_avidum Propionibacterium_humerusii Propionibacterium_namnetense', skin=0.85, nasalcavity=0.15)
    species('Staphylococcus_epidermidis', skin=0.60, nasalcavity=0.50)
    species('Staphylococcus_hominis Staphylococcus_capitis', skin=0.85, nasalcavity=0.35)
    species('Staphylococcus_haemolyticus Staphylococcus_auricularis Staphylococcus_warneri', skin=0.70, nasalcavity=0.30)
    species('Staphylococcus_lugdunensis', skin=0.55, nasalcavity=0.45)
    species('Staphylococcus_aureus Staphylococcus_argenteus', skin=0.40, nasalcavity=0.90, stool=0.08)
    species('Corynebacterium_tuberculostearicum', skin=0.70, nasalcavity=0.60)
    species('Corynebacterium_jeikeium Corynebacterium_amycolatum Corynebacterium_minutissimum Corynebacterium_kroppenstedtii', skin=0.70, nasalcavity=0.20)
    species('Corynebacterium_striatum Corynebacterium_aurimucosum Corynebacterium_simulans', skin=0.55, nasalcavity=0.35)
    species('Corynebacterium_accolens', skin=0.20, nasalcavity=0.85)
    species('Corynebacterium_pseudodiphtheriticum Corynebacterium_propinquum', skin=0.10, nasalcavity=1.20)
    species('Moraxella_catarrhalis Moraxella_nonliquefaciens', nasalcavity=1.10)
    species('Moraxella_osloensis', skin=0.35, nasalcavity=0.55)
    species('Haemophilus_influenzae', oralcavity=0.25, nasalcavity=0.75)
    species('Haemophilus_haemolyticus', oralcavity=0.30, nasalcavity=0.45)
    species('Streptococcus_pneumoniae Streptococcus_pseudopneumoniae', oralcavity=0.20, nasalcavity=0.75)
    species('Neisseria_meningitidis Neisseria_lactamica', oralcavity=0.30, nasalcavity=0.45)
    species('Finegoldia_magna', skin=0.60, vagina=0.25, nasalcavity=0.25)
    species('Dermabacter_hominis', skin=0.65, nasalcavity=0.20)
    species('Micrococcus_luteus', skin=0.65, nasalcavity=0.20)
    species('Lawsonella_clevelandensis', skin=0.75, nasalcavity=0.25)
    species('Malassezia_globosa Malassezia_restricta Malassezia_sympodialis', skin=0.85, nasalcavity=0.10)
    species('Actinomyces_neuii Actinomyces_radingae Actinomyces_europaeus', skin=0.40, vagina=0.15)
    species('Actinotignum_schaalii Actinotignum_urinale', skin=0.15, vagina=0.15)
    species('Enhydrobacter_aerosaccus Acinetobacter_lwoffii Acinetobacter_johnsonii', skin=0.45, nasalcavity=0.12)

    # Biases are modest tie-breakers, not the heavily imbalanced sample priors.
    prior = dict(stool=1.8, oralcavity=0.0, skin=0.4, vagina=-1.0, nasalcavity=-1.0)
    b = np.array([prior[c] for c in classes], dtype=np.float64)
    b += 5.0 * W0[:, taxon_columns].sum(axis=1)
    rows, offsets, outputs = [], [], []

    def hidden(row, offset, **scores):
        out = np.zeros(len(classes), dtype=np.float64)
        for site, value in scores.items():
            out[ci[site]] = value
        rows.append(row)
        offsets.append(offset)
        outputs.append(out)

    # Diminishing returns for large communities: beyond 24 evidence units,
    # additional gut/oral evidence retains 20%/30% of its original slope.
    # This avoids making the many named gut species an overwhelming prior.
    for site, reduction in [('stool', 0.80), ('oralcavity', 0.70)]:
        row = W0[ci[site]].copy()
        hidden(row, 5.0 * row[taxon_columns].sum() - 24.0, **{site: -reduction})

    def dominant(name, threshold=3.0, **scores):
        if name not in si:
            return
        row = np.zeros(n, dtype=np.float64)
        row[si[name]] = 1.0
        hidden(row, threshold, **scores)

    # Each unit is relu(log10(a + 1e-5) + 3): essentially zero below 0.1%,
    # then one evidence unit per tenfold abundance increase. C. acnes has a
    # slightly higher threshold because trace detection is particularly common.
    vaginal_dominance = {
        'Lactobacillus_crispatus': 4.0, 'Lactobacillus_iners': 4.0,
        'Lactobacillus_jensenii': 4.0, 'Lactobacillus_gasseri': 3.5,
        'Lactobacillus_vaginalis': 3.5, 'Gardnerella_vaginalis': 4.0,
        'Atopobium_vaginae': 3.5, 'Sneathia_amnii': 3.5,
        'Mobiluncus_curtisii': 3.0, 'Mobiluncus_mulieris': 3.0,
        'Prevotella_bivia': 2.4, 'Prevotella_amnii': 3.0,
        'Prevotella_timonensis': 2.7, 'Megasphaera_sp_BV3C16_1': 3.0,
        'Megasphaera_sp_MJR8396C': 3.0, 'Mageeibacillus_indolicus': 3.0,
    }
    for name, value in vaginal_dominance.items():
        dominant(name, vagina=value)

    # Skin and nasal output weights share a hidden unit for shared inhabitants.
    skin_dominance = {
        'Cutibacterium_acnes': (3.0, 1.3),
        'Cutibacterium_avidum': (2.5, 0.4),
        'Cutibacterium_granulosum': (3.0, 0.4),
        'Staphylococcus_epidermidis': (1.3, 1.0),
        'Staphylococcus_capitis': (2.0, 0.35),
        'Staphylococcus_hominis': (2.0, 0.35),
        'Staphylococcus_haemolyticus': (1.8, 0.5),
        'Staphylococcus_auricularis': (2.0, 0.4),
        'Corynebacterium_tuberculostearicum': (1.8, 1.3),
        'Corynebacterium_jeikeium': (2.0, 0.4),
        'Micrococcus_luteus': (2.0, 0.4),
        'Malassezia_globosa': (2.8, 0.0),
        'Malassezia_restricta': (2.8, 0.0),
        'Lawsonella_clevelandensis': (2.5, 0.5),
        'Dermabacter_hominis': (1.8, 0.4),
        'Corynebacterium_striatum': (1.3, 0.8),
    }
    for name, (skin, nasal) in skin_dominance.items():
        dominant(name, threshold=2.5 if name == 'Cutibacterium_acnes' else 3.0,
                 skin=skin, nasalcavity=nasal)
    dominant('Finegoldia_magna', skin=1.3, vagina=0.6, nasalcavity=0.3)

    nasal_dominance = {
        'Dolosigranulum_pigrum': (0.0, 4.0),
        'Corynebacterium_accolens': (0.25, 3.0),
        'Corynebacterium_pseudodiphtheriticum': (0.0, 4.0),
        'Moraxella_catarrhalis': (0.0, 4.5),
        'Moraxella_nonliquefaciens': (0.0, 3.5),
        'Staphylococcus_aureus': (0.8, 3.2),
        'Haemophilus_influenzae': (0.0, 2.5),
        'Streptococcus_pneumoniae': (0.0, 2.5),
        'Moraxella_osloensis': (0.8, 1.5),
    }
    for name, (skin, nasal) in nasal_dominance.items():
        dominant(name, skin=skin, nasalcavity=nasal)

    for name in '''Streptococcus_mitis Streptococcus_oralis
        Streptococcus_salivarius Streptococcus_parasanguinis Veillonella_parvula
        Prevotella_melaninogenica Rothia_mucilaginosa Rothia_dentocariosa
        Haemophilus_parainfluenzae Neisseria_subflava Fusobacterium_nucleatum
        Porphyromonas_gingivalis'''.split():
        dominant(name, oralcavity=1.2)

    for name in '''Escherichia_coli Bifidobacterium_longum Bifidobacterium_breve
        Bifidobacterium_bifidum Prevotella_copri Faecalibacterium_prausnitzii
        Klebsiella_pneumoniae Enterococcus_faecalis'''.split():
        dominant(name, stool=1.8)

    # Diversity is a small supporting signal. Species count is left unused
    # because sequencing depth and detection sensitivity strongly affect it.
    if 'shannon_diversity' in features:
        j = features.index('shannon_diversity')
        W0[ci['stool'], j] = 0.25
        W0[ci['oralcavity'], j] = 0.15
        W0[ci['vagina'], j] = -0.20

    assert 1 <= len(rows) <= 64
    return {'W0': W0, 'b': b, 'W1': np.stack(rows),
            'b1': np.array(offsets, dtype=np.float64), 'W2': np.stack(outputs, axis=1)}
