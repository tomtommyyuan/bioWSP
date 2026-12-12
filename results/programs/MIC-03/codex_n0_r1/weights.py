import numpy as np


def build(features, classes):
    """Compile fixed ecological rules into the specified linear/ReLU model.

    No observations, fitted parameters, randomness, or external resources are
    used. All coefficients below are hand-selected. Channels are, internally,
    stool, mouth, skin, vagina, and nose; outputs follow the supplied classes.
    """
    sites = ('stool', 'oralcavity', 'skin', 'vagina', 'nasalcavity')
    if len(classes) != 5 or set(classes) != set(sites):
        raise ValueError('Expected the five body-site classes from TASK.md')
    order = [sites.index(c) for c in classes]
    n = len(features)
    species = {}
    lineages = {}
    for i, feature in enumerate(features):
        for part in feature.split('|'):
            if part.startswith('s__'):
                name = part[3:].replace('[', '').replace(']', '')
                species[name] = i
                lineages[name] = feature

    # A unit of x+5 is one log10 decade above the nondetection floor.
    # Absent organisms therefore contribute exactly zero, whatever the size
    # of their taxonomic group. Unlisted organisms have zero coefficients.
    evidence = np.zeros((5, n), dtype=np.float64)
    gut_genera = set('''
        Bacteroides Phocaeicola Parabacteroides Alistipes Barnesiella Coprobacter
        Butyricimonas Odoribacter Paraprevotella Bifidobacterium Collinsella
        Adlercreutzia Asaccharobacter Eggerthella Gordonibacter Enorma
        Blautia Roseburia Faecalibacterium Ruminococcus Coprococcus Dorea
        Anaerostipes Anaerotruncus Anaerofustis Anaerotignum Agathobaculum
        Butyricicoccus Butyrivibrio Catenibacterium Christensenella Catabacter
        Eubacterium Erysipelatoclostridium Eisenbergiella Faecalicatena
        Fusicatenibacter Flavonifractor Gemmiger Holdemanella Holdemania
        Hungatella Intestinibacter Intestinimonas Lachnoclostridium Lachnospira
        Lactonifactor Lawsonibacter Marvinbryantia Monoglobus Oscillibacter
        Pseudoflavonifractor Romboutsia Ruthenibacterium Sellimonas
        Subdoligranulum Terrisporobacter Turicibacter Tyzzerella
        Acidaminococcus Phascolarctobacterium Megamonas Mitsuokella
        Akkermansia Bilophila Oxalobacter Parasutterella Sutterella
        Victivallis Succinatimonas Coprobacillus Dielma Faecalitalea
        Faecalicoccus Absiella Massiliomicrobiota Cloacibacillus
    '''.split())
    oral_genera = set('''
        Actinomyces Alloprevotella Capnocytophaga Leptotrichia Neisseria
        Rothia Gemella Granulicatella Abiotrophia Aggregatibacter Kingella
        Eikenella Cardiobacterium Lautropia Tannerella Selenomonas
        Oribacterium Lachnoanaerobaculum Catonella Shuttleworthia
        Stomatobaculum Filifactor Fretibacterium Peptoanaerobacter
        Anaeroglobus Bulleidia Solobacterium Mogibacterium Parascardovia
        Scardovia Pseudoramibacter Pseudopropionibacterium Simonsiella
    '''.split())
    skin_genera = set('''
        Dermabacter Dermacoccus Kytococcus Micrococcus Kocuria Brevibacterium
    '''.split())
    environmental_skin_genera = set('''
        Acinetobacter Enhydrobacter Roseomonas Microbacterium Dietzia
        Gordonia Janibacter Psychrobacter Pseudomonas Methylobacterium
        Methylorubrum Sphingomonas Brevundimonas Paracoccus Rhodococcus
        Chryseobacterium Stenotrophomonas
    '''.split())
    enteric_genera = set('''
        Escherichia Klebsiella Citrobacter Enterobacter Enterococcus
        Salmonella Shigella Proteus Morganella Providencia Hafnia
        Raoultella Cronobacter Kluyvera
    '''.split())

    for name, i in species.items():
        genus = name.split('_', 1)[0]
        if genus in gut_genera:
            evidence[0, i] = 0.20
        if genus in enteric_genera:
            evidence[0, i] = 0.13
        if genus in oral_genera:
            evidence[1, i] = 0.25
        if genus in skin_genera:
            evidence[2, i] = 0.30
            evidence[4, i] = 0.07
        if genus in environmental_skin_genera:
            evidence[2, i] = 0.055
        if genus == 'Corynebacterium':
            evidence[2, i] = 0.12
            evidence[4, i] = 0.10
        if genus == 'Staphylococcus':
            evidence[2, i] = 0.20
            evidence[4, i] = 0.15
        if genus in ('Cutibacterium', 'Malassezia'):
            evidence[2, i] = 0.65 if genus == 'Malassezia' else 0.35
            evidence[4, i] = 0.0 if genus == 'Malassezia' else 0.20
        if genus in ('Anaerococcus', 'Peptoniphilus'):
            evidence[2, i] = 0.18
            evidence[3, i] = 0.12
            evidence[4, i] = 0.04
        if genus == 'Prevotella':
            evidence[1, i] = 0.23
        if genus == 'Porphyromonas':
            evidence[1, i] = 0.25
        if genus == 'Streptococcus':
            evidence[1, i] = 0.12
        if genus == 'Veillonella':
            evidence[1, i] = 0.17
            evidence[0, i] = 0.025
        if genus == 'Lactobacillus':
            evidence[0, i] = 0.035
        if genus == 'Clostridium':
            evidence[0, i] = 0.11
        if '_CAG_' in name and genus not in ('Streptococcus', 'Veillonella'):
            evidence[:, i] = (0.13, 0, 0, 0, 0)
        if not np.any(evidence[:, i]) and any(
            family in lineages[name] for family in (
                'f__Lachnospiraceae|', 'f__Ruminococcaceae|',
                'f__Oscillospiraceae|', 'f__Erysipelotrichaceae|'
            )
        ):
            evidence[0, i] = 0.13
        if 'oral_taxon' in name:
            evidence[:, i] = (0, 0.28, 0, 0, 0)

    def assign(names, scores):
        """Species exceptions replace, rather than stack on, genus rules."""
        for name in names.split():
            if name in species:
                evidence[:, species[name]] = scores

    # Gut specialists, including older names filed under placeholder genera.
    assign('''
        Faecalibacterium_prausnitzii Eubacterium_rectale Eubacterium_eligens
        Eubacterium_hallii Eubacterium_siraeum Eubacterium_ventriosum
        Roseburia_intestinalis Roseburia_hominis Roseburia_inulinivorans
        Ruminococcus_bromii Ruminococcus_gnavus Ruminococcus_torques
        Akkermansia_muciniphila Prevotella_copri Prevotella_stercorea
        Bacteroides_vulgatus Bacteroides_dorei Bacteroides_uniformis
        Bacteroides_thetaiotaomicron Bacteroides_ovatus Bacteroides_fragilis
        Bifidobacterium_longum Bifidobacterium_breve Bifidobacterium_bifidum
        Bifidobacterium_adolescentis Bifidobacterium_catenulatum
        Bifidobacterium_pseudocatenulatum
    ''', (0.28, 0, 0, 0, 0))
    assign('''
        Methanobrevibacter_smithii Methanosphaera_stadtmanae
        Candidatus_Methanomassiliicoccus_intestinalis
        Candidatus_Methanomethylophilus_sp_1R26
        Desulfovibrio_piger Desulfovibrio_fairfieldensis
        Clostridioides_difficile Clostridium_leptum Clostridium_innocuum
        Clostridium_scindens Clostridium_symbiosum Clostridium_bolteae
        Treponema_succinifaciens Dialister_succinatiphilus
        Fusobacterium_varium Fusobacterium_mortiferum
        Campylobacter_jejuni Campylobacter_coli Campylobacter_hominis
        Slackia_isoflavoniconvertens Olsenella_scatoligenes
        Lactobacillus_ruminis Lactobacillus_mucosae
        Candidatus_Gastranaerophilales_bacterium
        Candidatus_Gastranaerophilales_bacterium_HUM_9
    ''', (0.20, 0, 0, 0, 0))
    assign('''
        Entamoeba_dispar Entamoeba_histolytica Entamoeba_nuttalli
        Blastocystis_sp_subtype_1 Giardia_intestinalis
        Cryptosporidium_hominis Cryptosporidium_parvum
    ''', (0.22, 0, 0, 0, 0))
    assign('Bifidobacterium_dentium', (0.12, 0.10, 0, 0, 0))
    assign('Streptococcus_thermophilus Lactobacillus_delbrueckii',
           (0.10, 0.025, 0, 0, 0))
    assign('''
        Streptococcus_equinus Streptococcus_gallolyticus
        Streptococcus_infantarius Streptococcus_lutetiensis
        Streptococcus_pasteurianus
    ''', (0.12, 0.025, 0, 0, 0))

    # Oral communities: distinct aerobic, tongue, and periodontal signatures.
    assign('''
        Streptococcus_mitis Streptococcus_oralis Streptococcus_sanguinis
        Streptococcus_gordonii Streptococcus_parasanguinis
        Streptococcus_infantis Streptococcus_australis Streptococcus_cristatus
        Streptococcus_peroris Streptococcus_sinensis Streptococcus_sobrinus
        Streptococcus_mutans Streptococcus_viridans
        Haemophilus_parainfluenzae Haemophilus_parahaemolyticus
        Haemophilus_paraphrohaemolyticus Haemophilus_pittmaniae
        Haemophilus_sputorum Corynebacterium_matruchotii Corynebacterium_durum
        Atopobium_parvulum Atopobium_rimae Atopobium_minutum
        Olsenella_uli Olsenella_profusa Slackia_exigua
        Eubacterium_brachy Eubacterium_infirmum Eubacterium_minutum
        Eubacterium_nodatum Eubacterium_saphenum Eubacterium_sulci
        Eubacterium_yurii Eggerthia_catenaformis
        Campylobacter_concisus Campylobacter_curvus Campylobacter_gracilis
        Campylobacter_rectus Campylobacter_showae
        Treponema_denticola Treponema_lecithinolyticum Treponema_maltophilum
        Treponema_medium Treponema_putidum Treponema_socranskii
        Treponema_vincentii Treponema_sp_OMZ_838
        Methanobrevibacter_oralis Desulfobulbus_oralis Desulfomicrobium_orale
        Propionibacterium_acidifaciens
    ''', (0, 0.28, 0, 0, 0))
    assign('Streptococcus_salivarius Streptococcus_salivarius_CAG_79 '
           'Streptococcus_vestibularis', (0.03, 0.19, 0, 0, 0.025))
    assign('Rothia_mucilaginosa', (0, 0.25, 0, 0, 0.055))
    assign('Fusobacterium_nucleatum Fusobacterium_periodonticum '
           'Fusobacterium_hwasookii Parvimonas_micra',
           (0.025, 0.22, 0, 0.035, 0))
    assign('Dialister_invisus', (0.10, 0.09, 0, 0.02, 0))
    assign('Dialister_pneumosintes Peptostreptococcus_stomatis '
           'Megasphaera_micronuciformis', (0.015, 0.24, 0, 0, 0))
    assign('Streptococcus_anginosus_group Streptococcus_milleri',
           (0.025, 0.12, 0, 0.06, 0))
    assign('Pyramidobacter_piscolens', (0.07, 0.12, 0, 0, 0))

    # Vaginal Lactobacillus community states and anaerobic/BV communities.
    assign('Lactobacillus_crispatus Lactobacillus_iners Lactobacillus_jensenii',
           (0, 0, 0, 0.55, 0))
    assign('Lactobacillus_gasseri Lactobacillus_paragasseri',
           (0.02, 0.035, 0, 0.28, 0))
    assign('Lactobacillus_vaginalis', (0.015, 0.06, 0, 0.35, 0))
    assign('Gardnerella_vaginalis Atopobium_vaginae Sneathia_amnii',
           (0, 0, 0, 0.65, 0))
    assign('''
        Mobiluncus_curtisii Mobiluncus_mulieris Mageeibacillus_indolicus
        Megasphaera_sp_BV3C16_1 Megasphaera_sp_MJR8396C
        Prevotella_amnii Prevotella_bivia Prevotella_disiens
        Prevotella_timonensis Mycoplasma_hominis
        Ureaplasma_parvum Ureaplasma_urealyticum
        Peptoniphilus_sp_BV3C26 Peptoniphilus_sp_DNF00840
        Veillonellaceae_bacterium_DNF00626
    ''', (0.01, 0, 0, 0.50, 0))
    assign('Prevotella_corporis', (0, 0.08, 0, 0.25, 0))
    assign('Prevotella_buccalis', (0, 0.13, 0, 0.16, 0))
    assign('Dialister_micraerophilus Aerococcus_christensenii',
           (0, 0, 0.025, 0.35, 0))
    assign('Streptococcus_agalactiae', (0.06, 0, 0.025, 0.28, 0))
    assign('Porphyromonas_asaccharolytica Porphyromonas_somerae '
           'Porphyromonas_uenonis', (0.05, 0.015, 0.10, 0.20, 0))
    assign('Actinomyces_turicensis Actinomyces_urogenitalis '
           'Actinomyces_hongkongensis Varibaculum_cambriense '
           'Dermabacter_vaginalis', (0, 0, 0.06, 0.25, 0))
    assign('Actinomyces_neuii Actinomyces_radingae Actinomyces_europaeus',
           (0, 0, 0.20, 0.06, 0.03))
    assign('Actinotignum_schaalii Actinotignum_urinale '
           'Corynebacterium_genitalium Corynebacterium_glucuronolyticum '
           'Corynebacterium_pseudogenitalium', (0, 0, 0.10, 0.12, 0))
    assign('Alloscardovia_omnicolens', (0.05, 0.035, 0, 0.12, 0))
    assign('Neisseria_gonorrhoeae', (0, 0, 0, 0.25, 0))

    # Skin and nose share a baseline for common surface organisms. The large
    # differences are reserved for species with more informative niches.
    assign('Cutibacterium_acnes', (0, 0, 0.35, 0, 0.25))
    assign('Cutibacterium_granulosum Cutibacterium_avidum '
           'Propionibacterium_humerusii Propionibacterium_namnetense',
           (0, 0, 0.55, 0, 0.12))
    assign('Staphylococcus_epidermidis', (0, 0, 0.30, 0, 0.25))
    assign('Staphylococcus_capitis Staphylococcus_hominis '
           'Staphylococcus_caprae Staphylococcus_auricularis',
           (0, 0, 0.48, 0, 0.20))
    assign('Staphylococcus_aureus Staphylococcus_argenteus',
           (0.015, 0, 0.18, 0, 0.38))
    assign('Staphylococcus_haemolyticus Staphylococcus_warneri '
           'Staphylococcus_cohnii Staphylococcus_pettenkoferi '
           'Staphylococcus_pasteuri Staphylococcus_simulans',
           (0, 0, 0.34, 0, 0.15))
    assign('Staphylococcus_lugdunensis', (0, 0, 0.27, 0, 0.25))
    assign('Corynebacterium_accolens', (0, 0, 0.20, 0, 0.65))
    assign('Corynebacterium_pseudodiphtheriticum Corynebacterium_propinquum',
           (0, 0, 0.08, 0, 0.70))
    assign('Dolosigranulum_pigrum', (0, 0.015, 0.04, 0, 0.75))
    assign('Corynebacterium_tuberculostearicum', (0, 0, 0.30, 0, 0.30))
    assign('''
        Corynebacterium_amycolatum Corynebacterium_jeikeium
        Corynebacterium_urealyticum Corynebacterium_kroppenstedtii
        Corynebacterium_minutissimum Corynebacterium_aurimucosum
        Corynebacterium_striatum Corynebacterium_xerosis
        Corynebacterium_lipophiloflavum Corynebacterium_afermentans
        Corynebacterium_simulans Corynebacterium_resistens
    ''', (0, 0, 0.32, 0, 0.18))
    assign('Lawsonella_clevelandensis', (0, 0, 0.30, 0, 0.25))
    assign('Finegoldia_magna', (0.015, 0, 0.25, 0.10, 0.08))
    assign('Anaerococcus_vaginalis', (0, 0, 0.20, 0.22, 0.04))
    assign('Peptoniphilus_lacrimalis', (0, 0, 0.20, 0.20, 0.04))
    assign('Peptostreptococcus_anaerobius', (0.07, 0.04, 0.06, 0.10, 0))
    assign('Acinetobacter_lwoffii Acinetobacter_johnsonii '
           'Acinetobacter_radioresistens Acinetobacter_junii '
           'Acinetobacter_ursingii Acinetobacter_schindleri '
           'Enhydrobacter_aerosaccus Roseomonas_mucosa '
           'Roseomonas_gilardii', (0, 0, 0.28, 0, 0.07))
    assign('Moraxella_catarrhalis Moraxella_nonliquefaciens',
           (0, 0.06, 0.04, 0, 0.60))
    assign('Moraxella_lincolnii', (0, 0, 0.10, 0, 0.55))
    assign('Moraxella_osloensis', (0, 0, 0.27, 0, 0.22))
    assign('Haemophilus_influenzae Haemophilus_haemolyticus '
           'Streptococcus_pneumoniae Streptococcus_pseudopneumoniae',
           (0, 0.14, 0, 0, 0.35))
    assign('Neisseria_meningitidis Neisseria_lactamica',
           (0, 0.18, 0, 0, 0.18))

    # Biases express a mild fallback, not the very imbalanced sample counts.
    # Shannon diversity and observed richness intentionally remain unused.
    prior = np.array([1.0, -0.4, 0.0, -1.0, -1.5], dtype=np.float64)
    W0 = evidence.copy()
    b = prior + 5.0 * evidence.sum(axis=1)
    hidden_rows, hidden_biases, hidden_outputs = [], [], []

    def hinge(name, threshold, scores):
        """Add max(0, x_species + threshold), active above an abundance floor.

        threshold=3 is approximately 0.1%; 2.5 is 0.3%; 2 is 1%; 1 is 10%.
        The small discrepancy is the specified abundance pseudocount.
        """
        if name not in species:
            return
        row = np.zeros(n, dtype=np.float64)
        row[species[name]] = 1.0
        hidden_rows.append(row)
        hidden_biases.append(float(threshold))
        hidden_outputs.append(scores)

    # Abundance is especially important for naturally low-richness samples.
    for name, strength in (
        ('Lactobacillus_crispatus', 4.8),
        ('Lactobacillus_iners', 5.2),
        ('Lactobacillus_jensenii', 4.8),
        ('Lactobacillus_gasseri', 4.0),
        ('Lactobacillus_paragasseri', 4.0),
        ('Lactobacillus_vaginalis', 2.6),
    ):
        hinge(name, 2.5, (0, 0, 0, strength, 0))
    for name, strength in (
        ('Gardnerella_vaginalis', 3.6),
        ('Atopobium_vaginae', 3.0),
        ('Sneathia_amnii', 3.0),
        ('Mobiluncus_curtisii', 2.2),
        ('Mobiluncus_mulieris', 2.2),
        ('Mageeibacillus_indolicus', 2.2),
        ('Megasphaera_sp_BV3C16_1', 2.2),
        ('Megasphaera_sp_MJR8396C', 2.2),
        ('Prevotella_bivia', 2.0),
        ('Prevotella_disiens', 2.0),
        ('Prevotella_timonensis', 2.0),
        ('Prevotella_amnii', 2.0),
        ('Mycoplasma_hominis', 1.8),
        ('Ureaplasma_parvum', 1.8),
        ('Ureaplasma_urealyticum', 1.8),
    ):
        hinge(name, 3.0, (0, 0, 0, strength, 0))

    hinge('Cutibacterium_acnes', 2.0, (0, 0, 1.0, 0, 0.3))
    hinge('Cutibacterium_acnes', 1.0, (0, 0, 1.4, 0, 0))
    hinge('Cutibacterium_granulosum', 3.0, (0, 0, 1.5, 0, 0.10))
    hinge('Cutibacterium_avidum', 3.0, (0, 0, 1.5, 0, 0.10))
    hinge('Staphylococcus_epidermidis', 2.5, (0, 0, 0.5, 0, 0.5))
    hinge('Staphylococcus_hominis', 2.5, (0, 0, 0.9, 0, 0.15))
    hinge('Staphylococcus_capitis', 2.5, (0, 0, 0.9, 0, 0.15))
    hinge('Staphylococcus_aureus', 2.0, (0.15, 0, 0.4, 0, 1.6))
    hinge('Corynebacterium_tuberculostearicum', 2.0, (0, 0, 0.5, 0, 0.9))
    hinge('Corynebacterium_accolens', 3.0, (0, 0, 0.20, 0, 3.0))
    hinge('Corynebacterium_pseudodiphtheriticum', 3.0, (0, 0, 0, 0, 3.0))
    hinge('Dolosigranulum_pigrum', 3.0, (0, 0, 0, 0, 3.2))
    hinge('Moraxella_catarrhalis', 2.5, (0, 0.2, 0, 0, 2.8))
    hinge('Moraxella_nonliquefaciens', 2.5, (0, 0.1, 0, 0, 2.8))
    hinge('Moraxella_lincolnii', 2.5, (0, 0, 0.1, 0, 2.4))
    hinge('Moraxella_osloensis', 2.0, (0, 0, 0.6, 0, 0.4))
    hinge('Lawsonella_clevelandensis', 2.5, (0, 0, 0.6, 0, 0.4))
    for name in ('Acinetobacter_lwoffii', 'Acinetobacter_johnsonii',
                 'Acinetobacter_radioresistens'):
        hinge(name, 2.5, (0, 0, 1.0, 0, 0.15))
    hinge('Corynebacterium_amycolatum', 2.5, (0, 0, 0.8, 0, 0.2))
    hinge('Corynebacterium_jeikeium', 2.5, (0, 0, 0.8, 0, 0.2))
    hinge('Staphylococcus_caprae', 2.5, (0, 0, 0.9, 0, 0.15))
    hinge('Haemophilus_influenzae', 2.0, (0, 0.8, 0, 0, 2.4))
    hinge('Streptococcus_pneumoniae', 2.0, (0, 0.6, 0, 0, 2.4))

    for name, strength in (
        ('Streptococcus_mitis', 1.8),
        ('Streptococcus_oralis', 1.8),
        ('Streptococcus_salivarius', 1.3),
        ('Rothia_mucilaginosa', 1.4),
        ('Haemophilus_parainfluenzae', 1.8),
        ('Neisseria_subflava', 1.8),
    ):
        hinge(name, 2.5, (0, strength, 0, 0, 0))
    for name, strength in (
        ('Escherichia_coli', 2.8),
        ('Klebsiella_pneumoniae', 2.2),
        ('Enterococcus_faecalis', 2.0),
        ('Enterococcus_faecium', 2.0),
        ('Bifidobacterium_longum', 2.5),
        ('Bifidobacterium_breve', 2.5),
        ('Bifidobacterium_bifidum', 2.5),
        ('Prevotella_copri', 2.0),
        ('Akkermansia_muciniphila', 1.5),
    ):
        hinge(name, 2.0, (strength, 0, 0, 0, 0))

    def group_hinge(row, threshold, scores):
        # Input is a weighted sum of x+5, so absent species add nothing.
        hidden_rows.append(row.copy())
        hidden_biases.append(5.0 * row.sum() - threshold)
        hidden_outputs.append(scores)

    fungi = np.zeros(n, dtype=np.float64)
    for name, i in species.items():
        if name.startswith('Malassezia_'):
            fungi[i] = 0.65
    group_hinge(fungi, 1.5, (0, 0, 0.8, 0, 0))

    # Multiple coherent gut/oral markers reinforce one another, helping
    # distinguish a community from a few organisms carried between sites.
    group_hinge(evidence[0], 4.0, (0.25, 0, 0, 0, 0))
    group_hinge(evidence[1], 4.0, (0, 0.20, 0, 0, 0))

    W1 = np.asarray(hidden_rows, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.asarray(hidden_outputs, dtype=np.float64).T
    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError('The hand-written model exceeds the hidden-unit budget')
    return {'W0': W0[order], 'b': b[order], 'W1': W1, 'b1': b1,
            'W2': W2[order]}
