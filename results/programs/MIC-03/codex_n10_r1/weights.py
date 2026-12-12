import numpy as np


def build(features, classes):
    """Hand-written ecological scores; no fitted parameters or external inputs.

    Linear evidence uses log10(abundance + 1e-5) + 5, so an absent
    organism contributes zero. Selected ReLUs add evidence above 1%
    abundance, distinguishing residents from trace carryover.
    """
    n = len(features)
    order = ['stool', 'oralcavity', 'skin', 'vagina', 'nasalcavity']
    class_rows = [classes.index(c) for c in order]
    evidence = np.zeros((5, n), dtype=np.float64)
    species_index = {}

    gut_genera = set('''Absiella Acetatifactor Acidaminococcus Adlercreutzia
        Agathobaculum Akkermansia Alistipes Anaerofustis Anaeromassilibacillus
        Anaerostipes Anaerotruncus Asaccharobacter Bacteroides Barnesiella
        Bifidobacterium Bilophila Blautia Brachyspira Butyricicoccus Butyricimonas
        Butyrivibrio Catabacter Catenibacterium Christensenella Cloacibacillus
        Clostridioides Clostridium Collinsella Coprobacillus Coprobacter Coprococcus
        Desulfovibrio Dielma Dorea Eggerthella Eisenbergiella Elusimicrobium Enorma
        Enterorhabdus Erysipelatoclostridium Eubacterium Faecalibacterium
        Faecalibaculum Faecalicatena Faecalicoccus Faecalitalea Flavonifractor
        Fusicatenibacter Gemmiger Gordonibacter Holdemanella Holdemania Hungatella
        Intestinibacter Intestinimonas Lachnoclostridium Lachnospira Lactonifactor
        Lawsonibacter Marvinbryantia Massiliomicrobiota Mediterranea Megamonas
        Methanobrevibacter Methanomassiliicoccus Methanosphaera Mitsuokella
        Monoglobus Odoribacter Oscillibacter Oxalobacter Parabacteroides
        Paraprevotella Parasutterella Phascolarctobacterium Pseudoflavonifractor
        Rikenella Romboutsia Roseburia Ruminococcus Ruthenibacterium Sellimonas
        Subdoligranulum Succinatimonas Sutterella Turicibacter Tyzzerella
        Victivallis'''.split())
    oral_genera = set('''Abiotrophia Actinomyces Aggregatibacter Alloprevotella
        Anaeroglobus Bulleidia Capnocytophaga Cardiobacterium Catonella Centipeda
        Desulfobulbus Eikenella Filifactor Fretibacterium Gemella Granulicatella
        Haemophilus Johnsonella Kingella Lachnoanaerobaculum Lautropia Leptotrichia
        Mogibacterium Neisseria Oribacterium Parvimonas Peptoanaerobacter
        Porphyromonas Prevotella Pseudopropionibacterium Pseudoramibacter Rothia
        Scardovia Selenomonas Shuttleworthia Simonsiella Solobacterium
        Stomatobaculum Tannerella Treponema Veillonella'''.split())
    gut_families = {'Lachnospiraceae', 'Ruminococcaceae', 'Oscillospiraceae',
                    'Rikenellaceae', 'Bacteroidaceae'}
    skin_genera = set('''Brevibacterium Cutibacterium Dermabacter Dermacoccus
        Dietzia Kocuria Kytococcus Lawsonella Malassezia Micrococcus
        Propionimicrobium'''.split())
    environmental_skin = set('''Acinetobacter Brevundimonas Chryseobacterium
        Enhydrobacter Janibacter Methylobacterium Methylorubrum Microbacterium
        Paracoccus Pseudomonas Psychrobacter Roseomonas Sphingomonas'''.split())

    for i, feature in enumerate(features):
        fields = dict(p.split('__', 1) for p in feature.split('|') if '__' in p)
        species = fields.get('s')
        if species is None:
            continue
        species_index[species] = i
        genus, family = fields.get('g', ''), fields.get('f', '')
        if genus in gut_genera or family in gut_families:
            evidence[0, i] = 1.00
        if genus in oral_genera:
            evidence[:, i] = [0, 0.75, 0, 0, 0]
        if genus in {'Veillonella', 'Actinomyces', 'Parvimonas', 'Gemella'}:
            evidence[:, i] = [0.05, 0.45, 0, 0, 0]
        if genus == 'Streptococcus':
            evidence[:, i] = [0.10, 0.40, 0, 0, 0]
        if genus == 'Atopobium':
            evidence[:, i] = [0, 0.60, 0, 0, 0]
        if genus in skin_genera:
            evidence[:, i] = [0, 0, 0.50, 0, 0.15]
        if genus in environmental_skin:
            evidence[:, i] = [0, 0, 0.20, 0, 0]
        if genus == 'Corynebacterium':
            evidence[:, i] = [0, 0, 0.50, 0, 0.35]
        if genus == 'Staphylococcus':
            evidence[:, i] = [0, 0, 0.50, 0, 0.35]
        if genus in {'Anaerococcus', 'Peptoniphilus', 'Finegoldia'}:
            evidence[:, i] = [0, 0, 0.55, 0.20, 0.15]
        if family == 'Enterobacteriaceae' or genus == 'Enterococcus':
            evidence[:, i] = [0.80, 0, 0, 0, 0]
        if genus == 'Lactobacillus':
            evidence[:, i] = [0.12, 0, 0, 0, 0]
        if genus in {'Gardnerella', 'Mobiluncus', 'Sneathia', 'Mageeibacillus',
                     'Ureaplasma'}:
            evidence[:, i] = [0, 0, 0, 1.50, 0]
        if 'oral_taxon' in species or family == 'Clostridiales_Family_XIII_Incertae_Sedis':
            evidence[:, i] = [0, 0.80, 0, 0, 0]
        if genus == 'Prevotella' and ('_CAG_' in species or species in
                {'Prevotella_copri', 'Prevotella_stercorea'}):
            evidence[:, i] = [0.90, 0, 0, 0, 0]

    def assign(names, values):
        for name in names.split():
            if name in species_index:
                evidence[:, species_index[name]] = values

    # Exceptions matter more than broad taxonomic membership.
    assign('''Eubacterium_brachy Eubacterium_infirmum Eubacterium_minutum
        Eubacterium_nodatum Eubacterium_saphenum Eubacterium_sulci
        Eubacterium_yurii Corynebacterium_matruchotii Corynebacterium_durum
        Campylobacter_concisus Campylobacter_curvus Campylobacter_gracilis
        Campylobacter_rectus Campylobacter_showae Fusobacterium_nucleatum
        Fusobacterium_periodonticum Fusobacterium_naviforme
        Fusobacterium_hwasookii Atopobium_parvulum Atopobium_rimae
        Actinobaculum_sp_oral_taxon_183''', [0, 0.90, 0, 0, 0])
    assign('''Treponema_succinifaciens Methanobrevibacter_smithii
        Methanosphaera_stadtmanae Dialister_invisus Dialister_succinatiphilus
        Megasphaera_elsdenii Megasphaera_stantonii''', [0.80, 0, 0, 0, 0])
    assign('''Fusobacterium_varium Fusobacterium_mortiferum Fusobacterium_ulcerans
        Fusobacterium_necrogenes Streptococcus_equinus Streptococcus_gallolyticus
        Streptococcus_infantarius Streptococcus_lutetiensis
        Streptococcus_pasteurianus Streptococcus_thermophilus''', [0.40, 0, 0, 0, 0])
    assign('Bifidobacterium_dentium', [0.30, 0.35, 0, 0, 0])
    assign('''Dialister_pneumosintes Olsenella_uli Olsenella_profusa Slackia_exigua
        Peptostreptococcus_stomatis Desulfomicrobium_orale
        Bacteroides_heparinolyticus''', [0, 0.80, 0, 0, 0])
    assign('''Olsenella_scatoligenes Slackia_isoflavoniconvertens
        Treponema_berlinense Treponema_porcinum Treponema_saccharophilum
        Dialister_sp_CAG_357''', [0.80, 0, 0, 0, 0])
    assign('Dialister_micraerophilus', [0.10, 0, 0, 0.80, 0])
    assign('Alloiococcus_otitis Helcococcus_kunzii Negativicoccus_succinicivorans',
           [0, 0, 0.80, 0, 0.20])
    assign('Methanobrevibacter_oralis Megasphaera_micronuciformis', [0, 0.80, 0, 0, 0])
    assign('''Lactobacillus_crispatus Lactobacillus_iners Lactobacillus_jensenii
        Lactobacillus_vaginalis''', [0, 0, 0, 1.0, 0])
    assign('Lactobacillus_gasseri Lactobacillus_paragasseri', [0.10, 0.10, 0, 0.5, 0])
    assign('Atopobium_vaginae Gardnerella_vaginalis', [0, 0, 0, 1.0, 0])
    assign('''Prevotella_amnii Prevotella_bivia Prevotella_disiens
        Prevotella_timonensis Prevotella_buccalis Porphyromonas_uenonis
        Megasphaera_sp_BV3C16_1 Megasphaera_sp_MJR8396C
        Peptoniphilus_sp_BV3C26''', [0, 0.10, 0, 1.0, 0])
    assign('''Mycoplasma_hominis Aerococcus_christensenii''', [0, 0, 0, 1.0, 0])
    assign('Prevotella_buccalis', [0, 0.60, 0, 0.50, 0])
    assign('Porphyromonas_uenonis', [0.50, 0, 0, 0.80, 0])
    assign('Streptococcus_agalactiae', [0.15, 0, 0, 0.80, 0])
    assign('''Actinomyces_turicensis Actinomyces_urogenitalis Actinomyces_neuii
        Actinomyces_radingae Actinomyces_europaeus''', [0, 0, 0.20, 0.40, 0])
    assign('Dolosigranulum_pigrum', [0, 0, 0.20, 0, 3.0])
    assign('Corynebacterium_accolens Corynebacterium_pseudodiphtheriticum',
           [0, 0, 0.50, 0, 2.5])
    assign('Moraxella_catarrhalis Moraxella_nonliquefaciens Moraxella_lincolnii',
           [0, 0.10, 0.10, 0, 2.5])
    assign('Moraxella_osloensis', [0, 0, 0.60, 0, 1.2])
    assign('Haemophilus_influenzae Haemophilus_haemolyticus', [0, 0.35, 0, 0, 1.0])
    assign('Neisseria_meningitidis Streptococcus_pneumoniae', [0, 0.35, 0, 0, 0.90])
    assign('Staphylococcus_aureus', [0, 0, 0.70, 0, 1.4])
    assign('Staphylococcus_epidermidis', [0, 0, 0.6, 0, 0.9])
    assign('Staphylococcus_hominis Staphylococcus_capitis', [0, 0, 1.0, 0, 0.25])
    assign('Cutibacterium_acnes', [0, 0, 1.0, 0, 1.0])
    assign('Cutibacterium_granulosum Cutibacterium_avidum', [0, 0, 1.8, 0, 0.25])
    assign('Corynebacterium_tuberculostearicum', [0, 0, 1.0, 0, 1.1])
    assign('Corynebacterium_jeikeium Corynebacterium_amycolatum', [0, 0, 1.2, 0, 0.30])
    assign('Lawsonella_clevelandensis', [0, 0, 1.8, 0, 0.40])
    assign('''Malassezia_globosa Malassezia_restricta Malassezia_sympodialis
        Malassezia_pachydermatis''', [0, 0, 2.0, 0, 0])
    assign('''Propionibacterium_humerusii Propionibacterium_namnetense''',
           [0, 0, 1.8, 0, 0.60])
    assign('Micrococcus_luteus Dermabacter_hominis Corynebacterium_striatum',
           [0, 0, 1.6, 0, 0.35])
    assign('''Corynebacterium_minutissimum Corynebacterium_lipophiloflavum
        Kocuria_kristinae Kocuria_rhizophila Kocuria_rosea''', [0, 0, 1.4, 0, 0.20])
    assign('Candida_parapsilosis', [0, 0, 1.8, 0, 0])

    W0 = np.zeros_like(evidence)
    b = np.zeros(5, dtype=np.float64)
    W0[class_rows, :] = evidence
    b[class_rows] = np.array([8.0, -1.0, 1.0, -4.0, -1.0]) + 5 * evidence.sum(axis=1)

    hidden_rows, hidden_biases, output_columns = [], [], []

    def abundant(names, values, threshold=-2.0):
        for name in names.split():
            if name not in species_index:
                continue
            row = np.zeros(n, dtype=np.float64)
            row[species_index[name]] = 1.0
            hidden_rows.append(row)
            hidden_biases.append(-threshold)
            column = np.zeros(5, dtype=np.float64)
            column[class_rows] = values
            output_columns.append(column)

    # Dominant lactobacilli identify low-diversity vaginal communities;
    # the other vaginal markers cover anaerobic community types.
    abundant('''Lactobacillus_crispatus Lactobacillus_iners Lactobacillus_jensenii
        Lactobacillus_vaginalis Gardnerella_vaginalis Atopobium_vaginae''',
        [0, 0, 0, 8.0, 0])
    abundant('Lactobacillus_gasseri Lactobacillus_paragasseri',
             [0, 0, 0, 7.0, 0], threshold=-1.5)
    abundant('''Dolosigranulum_pigrum Corynebacterium_accolens
        Corynebacterium_pseudodiphtheriticum Moraxella_catarrhalis
        Moraxella_nonliquefaciens Moraxella_lincolnii''', [0, 0, 0, 0, 4.0])
    abundant('Staphylococcus_aureus', [0, 0, 0.5, 0, 2.5])
    abundant('Cutibacterium_acnes', [0, 0, 3.0, 0, 0.5])
    abundant('''Cutibacterium_granulosum Cutibacterium_avidum
        Staphylococcus_hominis Staphylococcus_capitis Malassezia_globosa
        Malassezia_restricta Lawsonella_clevelandensis''', [0, 0, 2.5, 0, 0])
    abundant('Staphylococcus_epidermidis', [0, 0, 1.0, 0, 1.0])
    abundant('Corynebacterium_tuberculostearicum', [0, 0, 1.0, 0, 2.0])
    # Enteric dominance also covers infant or disturbed stool communities
    # that have few of the usual diverse anaerobic gut residents.
    abundant('''Escherichia_coli Klebsiella_pneumoniae Bifidobacterium_longum
        Bifidobacterium_breve Bifidobacterium_bifidum Enterococcus_faecalis
        Enterococcus_faecium''', [3.0, 0, 0, 0, 0])

    # Oral dominance can be decisive even with relatively few species.
    abundant('''Rothia_dentocariosa Neisseria_subflava
        Neisseria_flavescens Neisseria_sicca''', [0, 4.0, 0, 0, 0])
    abundant('''Streptococcus_sanguinis Streptococcus_gordonii Haemophilus_parainfluenzae
        Prevotella_melaninogenica Prevotella_histicola Prevotella_salivae
        Fusobacterium_periodonticum
        Actinomyces_naeslundii Actinomyces_oris''', [0, 2.0, 0, 0, 0])
    abundant('Streptococcus_mutans Streptococcus_sobrinus Atopobium_parvulum',
             [0, 4.0, 0, 0, 0])
    # Swallowed oral organisms can become abundant in the gut; these are
    # deliberately weaker than the more specific mouth-community markers.
    abundant('''Streptococcus_mitis Streptococcus_oralis Streptococcus_salivarius
        Streptococcus_parasanguinis Rothia_mucilaginosa Fusobacterium_nucleatum''',
        [0, 1.0, 0, 0, 0])

    abundant('''Sneathia_amnii Prevotella_bivia Prevotella_disiens Prevotella_amnii
        Mobiluncus_curtisii Mobiluncus_mulieris Mageeibacillus_indolicus
        Mycoplasma_hominis''', [0, 0, 0, 5.0, 0])

    # A coherent core gut community is stronger evidence than occasional
    # swallowed oral organisms or perineal organisms on a rectal swab.
    # Two ReLUs supply a bounded six-point community bonus, not a count
    # that grows without limit with the number of species in the database.
    core = np.zeros(n, dtype=np.float64)
    core_genera = {'Bacteroides', 'Parabacteroides', 'Alistipes', 'Faecalibacterium',
                  'Roseburia', 'Blautia', 'Ruminococcus', 'Akkermansia'}
    for name, i in species_index.items():
        genus = next((p[3:] for p in features[i].split('|') if p.startswith('g__')), '')
        if (genus in core_genera and name != 'Bacteroides_heparinolyticus') or name in {
                'Eubacterium_rectale', 'Bifidobacterium_longum',
                'Bifidobacterium_breve', 'Bifidobacterium_adolescentis'}:
            core[i] = 1.0
    for threshold, strength in [(3.0, 2.0), (6.0, -2.0)]:
        hidden_rows.append(core.copy())
        hidden_biases.append(5 * core.sum() - threshold)
        column = np.zeros(5, dtype=np.float64)
        column[classes.index('stool')] = strength
        output_columns.append(column)

    return {'W0': W0, 'b': b, 'W1': np.stack(hidden_rows),
            'b1': np.array(hidden_biases), 'W2': np.stack(output_columns, axis=1)}
