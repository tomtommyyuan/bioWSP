import numpy as np


def build(features, classes):
    """Hand-set ecological marker scores, with abundance-sensitive bonuses.

    All constants below are expert rules. No data access or estimation occurs.
    Linear species terms act on x + 5, so undetected species contribute zero.
    The hidden units are explicit hinges, not learned representations.
    """
    n = len(features)
    site = {name: i for i, name in enumerate(classes)}
    species = {f.split('|')[-1].removeprefix('s__'): i
               for i, f in enumerate(features) if '|s__' in f}
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    offset = np.array([{'stool': 5.0, 'oralcavity': -1.0, 'skin': 0.0,
                        'vagina': -2.0, 'nasalcavity': -2.0}[c] for c in classes])

    gut_genera = set('''Bacteroides Parabacteroides Alistipes Barnesiella
        Paraprevotella Odoribacter Butyricimonas Coprobacter Rikenella
        Faecalibacterium Roseburia Ruminococcus Blautia Dorea Coprococcus
        Anaerostipes Agathobaculum Butyricicoccus Subdoligranulum Gemmiger
        Fusicatenibacter Lachnospira Lachnoclostridium Anaerotruncus
        Anaeromassilibacillus Intestinimonas Flavonifractor Pseudoflavonifractor
        Oscillibacter Ruthenibacterium Eubacterium Eubacteriaceae_unclassified
        Ruminococcaceae_unclassified Christensenella Catenibacterium
        Holdemanella Holdemania Erysipelatoclostridium Turicibacter
        Faecalicatena Faecalicoccus Faecalitalea Faecalibaculum
        Clostridioides Clostridium Romboutsia Intestinibacter Terrisporobacter
        Hungatella Marvinbryantia Tyzzerella Eisenbergiella Sellimonas
        Coprobacillus Catabacter Dielma Monoglobus Lawsonibacter
        Akkermansia Methanobrevibacter Methanosphaera Methanomassiliicoccus
        Candidatus_Methanomethylophilus Bifidobacterium Collinsella
        Eggerthella Gordonibacter Adlercreutzia Asaccharobacter Enterorhabdus
        Slackia Enorma Lactonifactor Acetatifactor Anaerofilum
        Acidaminococcus Phascolarctobacterium Megamonas Mitsuokella
        Sutterella Parasutterella Bilophila Desulfovibrio Oxalobacter
        Succinatimonas Victivallis Elusimicrobium Cloacibacillus
        Bacteroidales_unclassified Firmicutes_unclassified
        Candidatus_Gastranaerophilales_unclassified
        Blastocystis Entamoeba Giardia Cryptosporidium'''.split())
    oral_genera = set('''Streptococcus Rothia Neisseria Haemophilus
        Veillonella Fusobacterium Porphyromonas Prevotella Alloprevotella
        Actinomyces Capnocytophaga Aggregatibacter Gemella Granulicatella
        Abiotrophia Leptotrichia Tannerella Treponema Selenomonas
        Oribacterium Lautropia Kingella Eikenella Cardiobacterium
        Catonella Johnsonella Lachnoanaerobaculum Stomatobaculum
        Solobacterium Filifactor Fretibacterium Parvimonas Mogibacterium
        Anaeroglobus Bulleidia Centipeda Schwartzia Shuttleworthia
        Simonsiella Bergeyella Desulfobulbus Desulfomicrobium Pseudoramibacter
        Pseudopropionibacterium Scardovia Parascardovia Aeriscardovia
        Clostridiales_Family_XIII_Incertae_Sedis_unclassified'''.split())
    skin_genera = set('''Corynebacterium Staphylococcus Cutibacterium
        Micrococcus Kocuria Dermacoccus Dermabacter Brevibacterium
        Kytococcus Brachybacterium Janibacter Dietzia Gordonia Tsukamurella
        Microbacterium Micrococcaceae_unclassified Macrococcus
        Enhydrobacter Acinetobacter Malassezia Lawsonella
        Anaerococcus Peptoniphilus Finegoldia Negativicoccus
        Propionimicrobium Turicella Alloiococcus'''.split())
    enteric_genera = set('''Escherichia Klebsiella Citrobacter Enterobacter
        Salmonella Shigella Hafnia Raoultella Morganella Proteus Providencia
        Yersinia Enterococcus Cronobacter Kluyvera Plesiomonas'''.split())
    exposed_skin_genera = set('''Pseudomonas Sphingomonas Sphingobium
        Sphingopyxis Stenotrophomonas Paracoccus Methylobacterium Methylorubrum
        Chryseobacterium Roseomonas Deinococcus Ralstonia Cupriavidus
        Pedobacter Brevundimonas Massilia Janthinobacterium Rhodococcus
        Microbacterium Cellulomonas Arthrobacter Pseudarthrobacter
        Pseudoglutamicibacter Glutamicibacter Psychrobacter'''.split())

    def set_marker(name, **scores):
        if name in species:
            j = species[name]
            W0[:, j] = 0.0
            for cls, value in scores.items():
                W0[site[cls], j] = value

    for feature in features:
        if '|s__' not in feature:
            continue
        parts = feature.split('|')
        genus = next(p[3:] for p in parts if p.startswith('g__'))
        name = parts[-1][3:]
        j = species[name]
        if genus in gut_genera:
            W0[site['stool'], j] = 0.35
        if genus in enteric_genera:
            W0[site['stool'], j] = 0.3
        if genus in oral_genera:
            W0[site['oralcavity'], j] = 0.4
        if genus in skin_genera:
            W0[site['skin'], j] = 0.4
        if genus in exposed_skin_genera:
            W0[site['skin'], j] = 0.25
        if genus in {'Corynebacterium', 'Staphylococcus'}:
            W0[site['nasalcavity'], j] = 0.3
        if genus == 'Cutibacterium':
            W0[site['skin'], j] = 0.8
            W0[site['nasalcavity'], j] = 0.25
        if genus == 'Malassezia':
            W0[site['skin'], j] = 1.0
        if genus == 'Moraxella':
            W0[site['nasalcavity'], j] = 0.6
            W0[site['skin'], j] = 0.15
        if genus in {'Gardnerella', 'Mobiluncus', 'Sneathia', 'Ureaplasma',
                     'Mageeibacillus'}:
            W0[site['vagina'], j] = 0.8
        if '_CAG_' in name and 'oral_taxon' not in name:
            W0[:, j] = 0.0
            W0[site['stool'], j] = 0.25
        if 'oral_taxon' in name:
            W0[:, j] = 0.0
            W0[site['oralcavity'], j] = 0.45

    # Resolve ecologically heterogeneous genera at species level.
    for name in ['Eubacterium_rectale', 'Eubacterium_eligens',
                 'Eubacterium_hallii', 'Faecalibacterium_prausnitzii',
                 'Prevotella_copri', 'Prevotella_stercorea',
                 'Akkermansia_muciniphila', 'Bacteroides_vulgatus',
                 'Bacteroides_uniformis', 'Bacteroides_thetaiotaomicron',
                 'Ruminococcus_bromii', 'Roseburia_intestinalis',
                 'Bifidobacterium_longum', 'Bifidobacterium_breve',
                 'Bifidobacterium_bifidum', 'Bifidobacterium_adolescentis']:
        set_marker(name, stool=0.65)
    for name in ['Treponema_succinifaciens', 'Treponema_berlinense',
                 'Treponema_saccharophilum', 'Fusobacterium_mortiferum',
                 'Fusobacterium_varium', 'Fusobacterium_ulcerans',
                 'Dialister_succinatiphilus', 'Megasphaera_elsdenii',
                 'Megasphaera_stantonii', 'Lactobacillus_rogosae',
                 'Lactobacillus_ruminis', 'Lactobacillus_mucosae',
                 'Streptococcus_equinus', 'Streptococcus_gallolyticus',
                 'Streptococcus_infantarius', 'Streptococcus_lutetiensis',
                 'Streptococcus_pasteurianus', 'Streptococcus_thermophilus']:
        set_marker(name, stool=0.3)
    for name in ['Bifidobacterium_dentium', 'Bifidobacterium_scardovii']:
        set_marker(name, stool=0.15, oralcavity=0.15)
    for name in ['Corynebacterium_matruchotii', 'Corynebacterium_durum',
                 'Atopobium_parvulum', 'Atopobium_rimae', 'Atopobium_minutum',
                 'Dialister_pneumosintes', 'Megasphaera_micronuciformis',
                 'Peptostreptococcus_stomatis', 'Propionibacterium_acidifaciens',
                 'Campylobacter_concisus', 'Campylobacter_rectus',
                 'Campylobacter_showae', 'Campylobacter_gracilis',
                 'Campylobacter_curvus', 'Campylobacter_sputorum',
                 'Methanobrevibacter_oralis', 'Bacteroides_heparinolyticus']:
        set_marker(name, oralcavity=0.45)
    set_marker('Dialister_invisus', stool=0.2, oralcavity=0.1)
    for name in ['Veillonella_parvula', 'Veillonella_atypica', 'Veillonella_dispar',
                 'Streptococcus_salivarius', 'Streptococcus_anginosus_group']:
        set_marker(name, stool=0.06, oralcavity=0.3)
    set_marker('Neisseria_gonorrhoeae', vagina=0.4)
    set_marker('Neisseria_meningitidis', oralcavity=0.25, nasalcavity=0.45)
    set_marker('Neisseria_lactamica', oralcavity=0.2, nasalcavity=0.45)
    set_marker('Haemophilus_influenzae', oralcavity=0.15, nasalcavity=0.55)
    set_marker('Streptococcus_pneumoniae', oralcavity=0.15, nasalcavity=0.6)
    set_marker('Streptococcus_pseudopneumoniae', oralcavity=0.25, nasalcavity=0.4)
    set_marker('Streptococcus_pyogenes', oralcavity=0.1, nasalcavity=0.3, skin=0.1)

    for name in ['Lactobacillus_crispatus', 'Lactobacillus_iners',
                 'Lactobacillus_jensenii']:
        set_marker(name, vagina=0.85)
    for name in ['Lactobacillus_gasseri', 'Lactobacillus_paragasseri',
                 'Lactobacillus_vaginalis']:
        set_marker(name, vagina=0.45)
    for name in ['Atopobium_vaginae', 'Prevotella_bivia', 'Prevotella_amnii',
                 'Prevotella_disiens', 'Prevotella_timonensis',
                 'Mycoplasma_hominis', 'Megasphaera_sp_BV3C16_1',
                 'Megasphaera_sp_MJR8396C', 'Megasphaera_sp_DISK_18',
                 'Peptoniphilus_sp_BV3C26']:
        set_marker(name, vagina=0.7)
    set_marker('Prevotella_buccalis', oralcavity=0.2, vagina=0.25)
    set_marker('Prevotella_corporis', oralcavity=0.1, vagina=0.35)
    set_marker('Streptococcus_agalactiae', stool=0.1, vagina=0.3)
    for name in ['Actinomyces_turicensis', 'Actinomyces_urogenitalis',
                 'Actinomyces_neuii', 'Actinomyces_europaeus',
                 'Actinomyces_radingae']:
        set_marker(name, skin=0.25, vagina=0.15)
    for name in ['Porphyromonas_asaccharolytica', 'Porphyromonas_uenonis',
                 'Porphyromonas_somerae']:
        set_marker(name, skin=0.2, vagina=0.25)

    skin_nose = {
        'Cutibacterium_acnes': (0.8, 0.55),
        'Cutibacterium_granulosum': (1.0, 0.15),
        'Cutibacterium_avidum': (0.8, 0.1),
        'Lawsonella_clevelandensis': (0.9, 1.6),
        'Corynebacterium_accolens': (0.4, 1.1),
        'Corynebacterium_pseudodiphtheriticum': (0.2, 1.2),
        'Corynebacterium_tuberculostearicum': (0.65, 1.3),
        'Corynebacterium_simulans': (0.4, 0.7),
        'Corynebacterium_striatum': (0.4, 0.75),
        'Corynebacterium_amycolatum': (0.65, 0.3),
        'Corynebacterium_aurimucosum': (0.45, 0.4),
        'Corynebacterium_jeikeium': (0.7, 0.25),
        'Corynebacterium_kroppenstedtii': (0.65, 0.1),
        'Corynebacterium_lipophiloflavum': (0.6, 0.1),
        'Corynebacterium_minutissimum': (0.65, 0.3),
        'Corynebacterium_afermentans': (0.6, 0.25),
        'Corynebacterium_kefirresidentii': (0.35, 0.65),
        'Staphylococcus_epidermidis': (0.6, 0.75),
        'Staphylococcus_aureus': (0.3, 0.9),
        'Staphylococcus_lugdunensis': (0.5, 0.7),
        'Staphylococcus_capitis': (0.8, 0.25),
        'Staphylococcus_hominis': (0.8, 0.2),
        'Staphylococcus_auricularis': (0.8, 0.1),
        'Staphylococcus_warneri': (0.65, 0.25),
        'Staphylococcus_haemolyticus': (0.5, 0.4),
        'Dolosigranulum_pigrum': (0.0, 1.3),
        'Moraxella_catarrhalis': (0.0, 1.0),
        'Moraxella_nonliquefaciens': (0.05, 1.0),
        'Moraxella_osloensis': (0.5, 0.4),
    }
    for name, (skin_score, nasal_score) in skin_nose.items():
        set_marker(name, skin=skin_score, nasalcavity=nasal_score)

    set_marker('Escherichia_coli', stool=0.8)
    set_marker('Klebsiella_pneumoniae', stool=0.6)
    set_marker('Klebsiella_oxytoca', stool=0.5)
    set_marker('Enterobacter_cloacae_complex', stool=0.5)
    set_marker('Enterococcus_faecalis', stool=0.6)
    set_marker('Enterococcus_faecium', stool=0.7)

    # Compensate the -5 absence floor before assigning non-species features.
    b = offset + 5.0 * W0.sum(axis=1)
    hidden_w, hidden_b, hidden_out = [], [], []

    def hinge(row, bias, **scores):
        out = np.zeros(len(classes), dtype=np.float64)
        for cls, value in scores.items():
            out[site[cls]] = value
        hidden_w.append(row.copy())
        hidden_b.append(bias)
        hidden_out.append(out)

    # Multiple characteristic intestinal commensals are stronger evidence than
    # an incidental oral or skin organism in a fecal/rectal sample. This bounded
    # bonus turns on only after corroborating gut evidence has accumulated.
    gut_core = set('''Bacteroides Parabacteroides Alistipes Barnesiella
        Faecalibacterium Roseburia Ruminococcus Blautia Dorea Coprococcus
        Anaerostipes Agathobaculum Butyricicoccus Subdoligranulum Gemmiger
        Fusicatenibacter Lachnospira Intestinimonas Oscillibacter
        Eubacterium Ruminococcaceae_unclassified Christensenella
        Akkermansia Bifidobacterium Collinsella Eggerthella Gordonibacter
        Methanobrevibacter Methanosphaera Odoribacter Butyricimonas
        Paraprevotella Phascolarctobacterium Catenibacterium'''.split())
    core = np.zeros(n, dtype=np.float64)
    for feature in features:
        if '|s__' not in feature:
            continue
        parts = feature.split('|')
        genus = next(p[3:] for p in parts if p.startswith('g__'))
        name = parts[-1][3:]
        if (genus in gut_core or genus in gut_genera or '_CAG_' in name
                or name in {'Eubacterium_rectale', 'Prevotella_copri',
                            'Prevotella_stercorea'}) and W0[site['stool'], species[name]] >= 0.25:
            core[species[name]] = W0[site['stool'], species[name]]
    hinge(core, 5.0 * core.sum() - 2.0, stool=2.0, vagina=-2.0,
          nasalcavity=-2.0, skin=-1.0, oralcavity=-0.5)
    hinge(core, 5.0 * core.sum() - 7.0, stool=-2.0, vagina=2.0,
          nasalcavity=2.0, skin=1.0, oralcavity=0.5)

    W0[site['stool']] += 0.75 * core
    b[site['stool']] += 5.0 * 0.75 * core.sum()
    for cls in ['vagina']:
        W0[site[cls]] -= core
        b[site[cls]] -= 5.0 * core.sum()

    def abundant(name, threshold, **scores):
        if name in species:
            row = np.zeros(n, dtype=np.float64)
            row[species[name]] = 1.0
            hinge(row, -threshold, **scores)

    # Vaginal community states: lactobacillus dominance or a BV consortium.
    for name in ['Lactobacillus_crispatus', 'Lactobacillus_iners',
                 'Lactobacillus_jensenii', 'Gardnerella_vaginalis',
                 'Atopobium_vaginae', 'Sneathia_amnii']:
        abundant(name, -2.0, vagina=4.0)
    for name in ['Lactobacillus_gasseri', 'Lactobacillus_paragasseri',
                 'Lactobacillus_vaginalis', 'Prevotella_bivia',
                 'Prevotella_amnii', 'Prevotella_disiens',
                 'Mobiluncus_curtisii', 'Mobiluncus_mulieris',
                 'Megasphaera_sp_BV3C16_1', 'Megasphaera_sp_MJR8396C']:
        abundant(name, -2.0, vagina=1.8)

    # Shared skin/nose organisms need abundance-dependent, species-level rules.
    abundant('Cutibacterium_acnes', -3.0, skin=1.7, nasalcavity=0.3)
    abundant('Cutibacterium_granulosum', -3.0, skin=1.4)
    abundant('Cutibacterium_avidum', -2.0, skin=1.0)
    abundant('Lawsonella_clevelandensis', -3.0, skin=1.2, nasalcavity=2.5)
    for name in ['Malassezia_restricta', 'Malassezia_globosa',
                 'Malassezia_sympodialis', 'Micrococcus_luteus',
                 'Staphylococcus_hominis', 'Staphylococcus_capitis']:
        abundant(name, -2.0, skin=1.0)
    abundant('Staphylococcus_epidermidis', -2.0, skin=1.5, nasalcavity=1.5)
    abundant('Staphylococcus_aureus', -2.0, skin=0.2, nasalcavity=1.5)
    abundant('Staphylococcus_lugdunensis', -2.0, skin=0.2, nasalcavity=0.8)
    abundant('Corynebacterium_accolens', -3.0, skin=0.2, nasalcavity=2.3)
    abundant('Corynebacterium_pseudodiphtheriticum', -3.0, nasalcavity=2.0)
    abundant('Corynebacterium_tuberculostearicum', -2.0, skin=0.8, nasalcavity=2.0)
    abundant('Corynebacterium_simulans', -2.0, nasalcavity=1.0)
    abundant('Corynebacterium_striatum', -2.0, skin=0.2, nasalcavity=1.0)
    abundant('Dolosigranulum_pigrum', -3.0, nasalcavity=2.5)
    abundant('Moraxella_catarrhalis', -3.0, nasalcavity=2.0)
    abundant('Moraxella_nonliquefaciens', -3.0, nasalcavity=2.0)
    abundant('Haemophilus_influenzae', -2.0, nasalcavity=1.3)
    abundant('Streptococcus_pneumoniae', -2.0, nasalcavity=1.3)

    for name in ['Streptococcus_mitis', 'Streptococcus_oralis',
                 'Streptococcus_sanguinis', 'Streptococcus_parasanguinis',
                 'Rothia_mucilaginosa', 'Haemophilus_parainfluenzae',
                 'Neisseria_subflava', 'Corynebacterium_matruchotii']:
        abundant(name, -2.0, oralcavity=1.5)

    # A sparse infant or disturbed intestinal community can lack adult markers.
    for name in ['Escherichia_coli', 'Bifidobacterium_longum',
                 'Bifidobacterium_breve', 'Bifidobacterium_bifidum',
                 'Klebsiella_pneumoniae', 'Enterococcus_faecalis',
                 'Enterococcus_faecium']:
        abundant(name, -2.0, stool=3.0)

    # These contextual terms are deliberately weak beside taxonomic evidence.
    # Set them after the abundance-floor corrections and marker-only hinges.
    for j, name in enumerate(features):
        if name == 'shannon_diversity':
            W0[site['stool'], j] = 0.6
            W0[site['vagina'], j] = -0.8
        elif name == 'observed_species':
            W0[site['stool'], j] = 0.01
            W0[site['vagina'], j] = -0.04
            W0[site['nasalcavity'], j] = -0.04
    assert 1 <= len(hidden_w) <= 64
    return {'W0': W0, 'b': b, 'W1': np.stack(hidden_w),
            'b1': np.array(hidden_b), 'W2': np.stack(hidden_out, axis=1)}
