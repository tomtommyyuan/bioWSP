"""Hand-specified ecological classifier; no fitted or data-dependent weights.

The linear part counts log-abundance evidence above the non-detection floor.
Hidden units add abundance-dependent evidence for a small set of characteristic
species. Two other units bound broad stool/oral community evidence, so that the
number of annotated taxa alone cannot make a logit arbitrarily large.
"""

import numpy as np


def build(features, classes):
    """Return deterministic numpy parameters using only feature/class names."""
    names = ('stool', 'oralcavity', 'skin', 'vagina', 'nasalcavity')
    if len(classes) != 5 or set(classes) != set(names):
        raise ValueError('Expected the five body-site classes.')
    class_index = {name: i for i, name in enumerate(classes)}
    n = len(features)
    W0 = np.zeros((5, n), dtype=np.float64)
    species_index = {}

    def vector(stool=0., oral=0., skin=0., vaginal=0., nasal=0.):
        values = (stool, oral, skin, vaginal, nasal)
        result = np.zeros(5, dtype=np.float64)
        for name, value in zip(names, values):
            result[class_index[name]] = value
        return result

    # Genus rules are deliberately restricted to well-characterized ecological
    # groups. Species rules below replace, rather than add to, these defaults.
    genus_weights = {}

    def genera(text, **scores):
        for name in text.split():
            genus_weights[name] = vector(**scores)

    genera('Bacteroides Parabacteroides', stool=.60)
    genera('Alistipes', stool=.55)
    genera('Faecalibacterium', stool=.85)
    genera('Roseburia Ruminococcus Blautia Eubacterium Coprococcus Dorea '
           'Anaerostipes Fusicatenibacter Agathobaculum Subdoligranulum '
           'Gemmiger Anaerotruncus Butyricicoccus Butyrivibrio', stool=.34)
    genera('Lachnoclostridium Lachnospira Lachnospiraceae_unclassified '
           'Ruminococcaceae_unclassified Christensenella Intestinimonas '
           'Lawsonibacter Ruthenibacterium Oscillibacter Flavonifractor '
           'Pseudoflavonifractor Anaerofustis Faecalicatena Faecalicoccus '
           'Faecalitalea Faecalibaculum', stool=.28)
    genera('Akkermansia Barnesiella Odoribacter Butyricimonas Coprobacter '
           'Paraprevotella Phascolarctobacterium Collinsella', stool=.45)
    genera('Bifidobacterium', stool=.45)
    genera('Adlercreutzia Asaccharobacter Gordonibacter Eggerthella Enorma '
           'Enterorhabdus Catenibacterium Holdemanella Holdemania '
           'Erysipelatoclostridium Coprobacillus Turicibacter Intestinibacter '
           'Romboutsia Hungatella Eisenbergiella Marvinbryantia Lactonifactor '
           'Dielma Sellimonas Tyzzerella Absiella Acetatifactor Catabacter '
           'Cloacibacillus Megamonas Mitsuokella Acidaminococcus '
           'Succinatimonas Allisonella', stool=.26)
    genera('Sutterella Parasutterella Oxalobacter Bilophila Desulfovibrio '
           'Victivallis Monoglobus', stool=.35)
    genera('Methanosphaera Methanomassiliicoccus '
           'Candidatus_Methanomethylophilus '
           'Candidatus_Gastranaerophilales_unclassified '
           'Methanomassiliicoccales_unclassified', stool=.25)
    genera('Escherichia', stool=.45)
    genera('Klebsiella Citrobacter Enterobacter Raoultella Salmonella '
           'Morganella Proteus Providencia Hafnia Cronobacter', stool=.24)
    genera('Enterococcus', stool=.22, vaginal=.04)
    genera('Clostridium Clostridioides Paraclostridium Paeniclostridium '
           'Terrisporobacter', stool=.22)
    genera('Brachyspira Dysgonomonas Entamoeba Giardia Blastocystis '
           'Cryptosporidium', stool=.30)

    genera('Streptococcus', oral=.30)
    genera('Prevotella', oral=.33)
    genera('Neisseria', oral=.38)
    genera('Haemophilus', oral=.30, nasal=.07)
    genera('Rothia', oral=.45)
    genera('Actinomyces', oral=.28)
    genera('Veillonella', oral=.30)
    genera('Fusobacterium', oral=.28)
    genera('Porphyromonas', oral=.36)
    genera('Leptotrichia Capnocytophaga Alloprevotella Lautropia '
           'Aggregatibacter Granulicatella Gemella Abiotrophia '
           'Cardiobacterium Eikenella Kingella', oral=.38)
    genera('Selenomonas Tannerella Filifactor Fretibacterium '
           'Anaeroglobus Catonella Centipeda Bulleidia Oribacterium '
           'Lachnoanaerobaculum Stomatobaculum Solobacterium '
           'Mogibacterium Johnsonella Shuttleworthia Desulfobulbus '
           'Desulfomicrobium Pseudoramibacter Pseudopropionibacterium '
           'Peptoanaerobacter', oral=.30)
    genera('Parvimonas Peptostreptococcus', oral=.19, stool=.07)
    genera('Scardovia Parascardovia', oral=.26)

    genera('Cutibacterium', skin=.55, nasal=.25)
    genera('Staphylococcus', skin=.40, nasal=.22)
    genera('Corynebacterium', skin=.35, nasal=.23)
    genera('Micrococcus Kocuria Dermacoccus Dermabacter Kytococcus '
           'Brevibacterium', skin=.40, nasal=.08)
    genera('Malassezia', skin=.75, nasal=.06)
    genera('Lawsonella', skin=.75, nasal=.12)
    genera('Anaerococcus Peptoniphilus', skin=.30, vaginal=.17, nasal=.06)
    genera('Finegoldia', skin=.38, vaginal=.15, nasal=.12)
    genera('Helcococcus Negativicoccus Propionimicrobium',
           skin=.35, vaginal=.08, nasal=.06)
    genera('Acinetobacter', skin=.38, nasal=.10)
    genera('Enhydrobacter', skin=.48, nasal=.16)
    genera('Moraxella', skin=.20, nasal=.35)
    genera('Dolosigranulum', nasal=1.50)
    genera('Alloiococcus', skin=.40, nasal=.35)

    # Environmental genera are weak evidence for an exposed site. Their total
    # contribution is capped separately below; none is a decisive marker.
    environmental = set(('Pseudomonas Stenotrophomonas Sphingomonas '
                         'Sphingobium Sphingopyxis Methylobacterium '
                         'Methylorubrum Roseomonas Deinococcus Paracoccus '
                         'Brachybacterium Dietzia Gordonia Rhodococcus '
                         'Janibacter Microbacterium Arthrobacter '
                         'Brevundimonas Chryseobacterium Psychrobacter '
                         'Massilia Ralstonia Delftia Comamonas '
                         'Ochrobactrum Cupriavidus').split())
    genera(' '.join(sorted(environmental)), skin=.12, nasal=.025)

    genera('Gardnerella', vaginal=1.25)
    genera('Sneathia Mobiluncus Mageeibacillus', vaginal=.95)
    genera('Ureaplasma', vaginal=.80)
    # Lactobacillus as a whole is not a vaginal marker: many members are
    # intestinal, oral or food-associated. Only named species get that vote.
    genera('Lactobacillus', stool=.025)
    genera('Lactococcus Leuconostoc Pediococcus Weissella', stool=.06)

    overrides = {}

    def species(text, **scores):
        for name in text.split():
            overrides[name] = vector(**scores)

    species('Prevotella_copri', stool=.85)
    species('Prevotella_stercorea', stool=.65)
    species('Bacteroides_pectinophilus', stool=.35)
    species('Bacteroides_heparinolyticus', oral=.35)
    species('Bacteroides_pyogenes', oral=.15, vaginal=.10)
    species('Eubacterium_rectale', stool=.65)
    species('Eubacterium_eligens Eubacterium_hallii', stool=.48)
    species('Eubacterium_brachy Eubacterium_infirmum Eubacterium_minutum '
            'Eubacterium_nodatum Eubacterium_saphenum Eubacterium_sulci '
            'Eubacterium_yurii', oral=.30)
    species('Ruminococcus_gnavus Ruminococcus_torques', stool=.40)
    species('Bifidobacterium_longum Bifidobacterium_breve '
            'Bifidobacterium_bifidum Bifidobacterium_adolescentis '
            'Bifidobacterium_catenulatum Bifidobacterium_pseudocatenulatum '
            'Bifidobacterium_animalis', stool=.65)
    species('Bifidobacterium_dentium', stool=.16, oral=.16)
    species('Methanobrevibacter_smithii', stool=.55)
    species('Methanobrevibacter_oralis', oral=.35)
    species('Treponema_succinifaciens Treponema_berlinense '
            'Treponema_saccharophilum', stool=.40)
    species('Treponema_denticola Treponema_lecithinolyticum '
            'Treponema_maltophilum Treponema_medium Treponema_putidum '
            'Treponema_socranskii Treponema_vincentii Treponema_sp_OMZ_838',
            oral=.35)
    species('Dialister_succinatiphilus Dialister_sp_CAG_357', stool=.40)
    species('Dialister_invisus', stool=.24, oral=.10)
    species('Dialister_pneumosintes', oral=.30)
    species('Dialister_micraerophilus', vaginal=.55)
    species('Megasphaera_elsdenii Megasphaera_stantonii '
            'Megasphaera_sp_DISK_18', stool=.32)
    species('Megasphaera_micronuciformis', oral=.30)
    species('Fusobacterium_mortiferum Fusobacterium_varium '
            'Fusobacterium_ulcerans Fusobacterium_sp_CAG_439', stool=.30)
    species('Fusobacterium_nucleatum', oral=.34, stool=.06)
    species('Fusobacterium_periodonticum', oral=.42)
    species('Campylobacter_concisus Campylobacter_curvus '
            'Campylobacter_gracilis Campylobacter_rectus Campylobacter_showae',
            oral=.30)
    species('Campylobacter_coli Campylobacter_jejuni Campylobacter_hominis '
            'Campylobacter_upsaliensis', stool=.35)
    species('Campylobacter_ureolyticus', vaginal=.22, oral=.08)
    species('Slackia_isoflavoniconvertens Olsenella_scatoligenes', stool=.35)
    species('Slackia_exigua Olsenella_uli Olsenella_profusa', oral=.28)
    species('Pyramidobacter_piscolens Eggerthia_catenaformis', oral=.18,
            stool=.06)

    species('Streptococcus_mitis Streptococcus_oralis '
            'Streptococcus_sanguinis Streptococcus_gordonii '
            'Streptococcus_parasanguinis Streptococcus_salivarius '
            'Streptococcus_vestibularis Streptococcus_infantis '
            'Streptococcus_australis Streptococcus_peroris '
            'Streptococcus_cristatus Streptococcus_sinensis '
            'Streptococcus_mutans Streptococcus_sobrinus', oral=.43)
    species('Streptococcus_thermophilus', stool=.18, oral=.04)
    species('Streptococcus_gallolyticus Streptococcus_equinus '
            'Streptococcus_infantarius Streptococcus_lutetiensis '
            'Streptococcus_pasteurianus', stool=.28)
    species('Streptococcus_agalactiae', stool=.09, vaginal=.35)
    species('Streptococcus_pneumoniae Streptococcus_pseudopneumoniae',
            oral=.20, nasal=.55)
    species('Streptococcus_pyogenes', oral=.12, skin=.13, nasal=.20)
    species('Streptococcus_anginosus_group Streptococcus_milleri',
            oral=.22, vaginal=.08, stool=.06)
    species('Haemophilus_parainfluenzae', oral=.48, nasal=.06)
    species('Haemophilus_influenzae', oral=.18, nasal=.60)
    species('Haemophilus_haemolyticus', oral=.25, nasal=.35)
    species('Neisseria_lactamica Neisseria_meningitidis', oral=.22, nasal=.50)
    species('Neisseria_gonorrhoeae', vaginal=.55)
    species('Actinomyces_neuii Actinomyces_radingae', skin=.35, vaginal=.10)
    species('Actinomyces_turicensis Actinomyces_urogenitalis '
            'Actinomyces_europaeus', skin=.15, vaginal=.30)
    species('Actinobaculum_massiliense Actinotignum_schaalii '
            'Actinotignum_urinale Actinotignum_timonense '
            'Alloscardovia_omnicolens', vaginal=.25)
    species('Atopobium_parvulum Atopobium_rimae Atopobium_minutum '
            'Atopobium_deltae', oral=.28)
    species('Propionibacterium_acidifaciens', oral=.30)
    species('Propionibacterium_freudenreichii', stool=.10)
    species('Peptostreptococcus_stomatis', oral=.25, stool=.06)
    species('Peptostreptococcus_anaerobius', stool=.10, vaginal=.20)
    species('Veillonella_sp_CAG_933', stool=.25)
    species('Veillonella_seminalis Veillonella_montpellierensis',
            vaginal=.16, oral=.10)

    species('Lactobacillus_crispatus Lactobacillus_iners '
            'Lactobacillus_jensenii', vaginal=.90)
    species('Lactobacillus_gasseri Lactobacillus_paragasseri',
            vaginal=.32, stool=.04, oral=.04)
    species('Lactobacillus_vaginalis Lactobacillus_coleohominis', vaginal=.60)
    species('Lactobacillus_acidophilus Lactobacillus_johnsonii',
            vaginal=.13, stool=.10)
    species('Lactobacillus_salivarius Lactobacillus_oris', oral=.17, stool=.04)
    species('Lactobacillus_reuteri Lactobacillus_ruminis '
            'Lactobacillus_mucosae Lactobacillus_rogosae', stool=.23)
    species('Atopobium_vaginae Fannyhessea_vaginae', vaginal=1.10)
    species('Prevotella_bivia Prevotella_amnii Prevotella_disiens '
            'Prevotella_timonensis', vaginal=.75)
    species('Prevotella_buccalis Prevotella_corporis', vaginal=.24, oral=.20)
    species('Megasphaera_sp_BV3C16_1 Megasphaera_sp_MJR8396C', vaginal=.95)
    species('Mycoplasma_hominis', vaginal=.85)
    species('Aerococcus_christensenii', vaginal=.65)
    species('Aerococcus_urinae Aerococcus_sanguinicola', vaginal=.20)
    species('Gemella_asaccharolytica', vaginal=.60)
    species('Peptoniphilus_sp_BV3C26 Peptoniphilus_sp_DNF00840', vaginal=.60)
    species('Porphyromonas_asaccharolytica Porphyromonas_somerae '
            'Porphyromonas_uenonis', vaginal=.35, skin=.10)
    species('Varibaculum_cambriense', vaginal=.30, skin=.15)
    species('Corynebacterium_genitalium Corynebacterium_pseudogenitalium '
            'Corynebacterium_glucuronolyticum', vaginal=.35, skin=.12)
    species('Candida_albicans', vaginal=.07, oral=.04)
    species('Candida_parapsilosis', skin=.18)

    species('Cutibacterium_acnes Propionibacterium_acnes', skin=.60, nasal=.45)
    species('Cutibacterium_granulosum Propionibacterium_granulosum',
            skin=.85, nasal=.12)
    species('Cutibacterium_avidum Propionibacterium_avidum', skin=.75, nasal=.12)
    species('Propionibacterium_humerusii Propionibacterium_namnetense',
            skin=.60, nasal=.20)
    species('Staphylococcus_epidermidis', skin=.55, nasal=.40)
    species('Staphylococcus_hominis', skin=.75, nasal=.12)
    species('Staphylococcus_capitis Staphylococcus_caprae', skin=.70, nasal=.22)
    species('Staphylococcus_auricularis', skin=.70, nasal=.12)
    species('Staphylococcus_aureus Staphylococcus_argenteus',
            skin=.40, nasal=.60)
    species('Staphylococcus_lugdunensis', skin=.40, nasal=.38)
    species('Corynebacterium_tuberculostearicum', skin=.65, nasal=.40)
    species('Corynebacterium_accolens', skin=.25, nasal=1.00)
    species('Corynebacterium_pseudodiphtheriticum Corynebacterium_propinquum',
            skin=.10, nasal=1.45)
    species('Corynebacterium_jeikeium Corynebacterium_amycolatum '
            'Corynebacterium_simulans Corynebacterium_minutissimum '
            'Corynebacterium_kroppenstedtii Corynebacterium_lipophiloflavum '
            'Corynebacterium_urealyticum Corynebacterium_ureicelerivorans',
            skin=.55, nasal=.10)
    species('Corynebacterium_matruchotii Corynebacterium_durum', oral=.48)
    species('Corynebacterium_striatum', skin=.30, nasal=.45)
    species('Corynebacterium_aurimucosum', skin=.42, vaginal=.12, nasal=.15)
    species('Moraxella_catarrhalis', nasal=1.30)
    species('Moraxella_nonliquefaciens', skin=.10, nasal=1.15)
    species('Moraxella_osloensis', skin=.40, nasal=.45)
    species('Moraxella_lincolnii', nasal=.70, skin=.10)
    species('Dermabacter_vaginalis', skin=.25, vaginal=.25)
    species('Micrococcus_luteus', skin=.55, nasal=.10)
    species('Acinetobacter_lwoffii Acinetobacter_johnsonii '
            'Acinetobacter_radioresistens', skin=.50, nasal=.12)

    env_row = np.zeros(n, dtype=np.float64)
    for i, feature in enumerate(features):
        lineage = dict(part.split('__', 1) for part in feature.split('|')
                       if '__' in part)
        name = lineage.get('s')
        if name is None:
            # Diversity/richness have no universal body-site thresholds. They
            # intentionally receive zero weight in every layer.
            continue
        species_index[name] = i
        genus = lineage.get('g', '')
        scores = genus_weights.get(genus, np.zeros(5, dtype=np.float64))
        if '_oral_taxon_' in name or '_oral_taxon_' in genus:
            scores = vector(oral=.32)
        # These unnamed genomes belong to intestinal Prevotella clades, unlike
        # the named oral and vaginal species explicitly handled above.
        if name.startswith('Prevotella_sp_CAG_'):
            scores = vector(stool=.32)
        if name in overrides:
            scores = overrides[name]
        W0[:, i] = scores
        if genus in environmental:
            env_row[i] = .12

    # x + 5 is zero for an undetected species. Offset all taxon weights exactly
    # so that the thousands of undetected species cast no vote.
    baseline = vector(stool=2.0, oral=0., skin=.25, vaginal=-1., nasal=-1.5)
    b = baseline + 5.0 * W0.sum(axis=1)
    hidden_rows, hidden_biases, output_columns = [], [], []

    def hidden(row, bias, output):
        hidden_rows.append(np.array(row, dtype=np.float64, copy=True))
        hidden_biases.append(float(bias))
        output_columns.append(np.array(output, dtype=np.float64, copy=True))

    # Bound community evidence without discarding low-abundance support. A
    # characteristic abundant organism can still add evidence beyond the cap.
    for label, ceiling in (('stool', 18.), ('oralcavity', 18.)):
        row = W0[class_index[label]].copy()
        output = np.zeros(5)
        output[class_index[label]] = -1.
        hidden(row, 5. * row.sum() - ceiling, output)
    hidden(env_row, 5. * env_row.sum() - 2.5, vector(skin=-1., nasal=-.025/.12))

    def abundant(name, threshold, **scores):
        if name not in species_index:
            return
        row = np.zeros(n, dtype=np.float64)
        row[species_index[name]] = 1.
        # threshold is a fixed log10-fraction threshold, not a percentile.
        hidden(row, -threshold, vector(**scores))

    # A dominant vaginal Lactobacillus is strong evidence even with very few
    # species. Gasseri is shared with other sites, so requires more abundance.
    for name in ('Lactobacillus_crispatus', 'Lactobacillus_iners',
                 'Lactobacillus_jensenii'):
        abundant(name, -2.5, vaginal=2.6)
    for name in ('Lactobacillus_gasseri', 'Lactobacillus_paragasseri'):
        abundant(name, -2., vaginal=2.7)
    abundant('Lactobacillus_vaginalis', -2.5, vaginal=2.2)
    abundant('Gardnerella_vaginalis', -2.5, vaginal=2.0)
    abundant('Atopobium_vaginae', -2.5, vaginal=1.7)
    for name in ('Sneathia_amnii', 'Mobiluncus_curtisii', 'Mobiluncus_mulieris',
                 'Mageeibacillus_indolicus', 'Megasphaera_sp_BV3C16_1',
                 'Megasphaera_sp_MJR8396C', 'Mycoplasma_hominis'):
        abundant(name, -2.5, vaginal=1.3)
    abundant('Prevotella_bivia', -2., vaginal=1.6)

    # Shared cutaneous species support both exposed sites. Skin-associated
    # species provide the differential evidence; mere presence of S. aureus
    # does not receive the nasal abundance bonus.
    abundant('Cutibacterium_acnes', -2.5, skin=1.3, nasal=.5)
    abundant('Cutibacterium_granulosum', -2.5, skin=1.4)
    abundant('Cutibacterium_avidum', -2.5, skin=1.3)
    abundant('Lawsonella_clevelandensis', -2.5, skin=1.2)
    abundant('Staphylococcus_epidermidis', -2.5, skin=.8, nasal=.7)
    abundant('Staphylococcus_hominis', -2.5, skin=1.3)
    abundant('Staphylococcus_capitis', -2.5, skin=1.2, nasal=.2)
    abundant('Corynebacterium_tuberculostearicum', -2.5, skin=1.0, nasal=.4)
    abundant('Micrococcus_luteus', -2., skin=1.0)
    abundant('Acinetobacter_lwoffii', -2., skin=.9)
    abundant('Dolosigranulum_pigrum', -3., nasal=1.4)
    abundant('Corynebacterium_accolens', -3., nasal=1.4)
    abundant('Corynebacterium_pseudodiphtheriticum', -3., nasal=1.5)
    abundant('Moraxella_catarrhalis', -2.5, nasal=1.6)
    abundant('Moraxella_nonliquefaciens', -2.5, nasal=1.5)
    abundant('Staphylococcus_aureus', -2.5, nasal=2.2)
    abundant('Haemophilus_influenzae', -2., nasal=1.1, oral=.2)
    abundant('Streptococcus_pneumoniae', -2., nasal=1.1, oral=.2)

    # Low-diversity infant/perturbed stool may have only one characteristic
    # dominant species. Adult stool also has ample independent genus evidence.
    for name in ('Bifidobacterium_longum', 'Bifidobacterium_breve',
                 'Bifidobacterium_bifidum', 'Bifidobacterium_adolescentis'):
        abundant(name, -2., stool=1.6)
    abundant('Escherichia_coli', -2., stool=1.8)
    abundant('Klebsiella_pneumoniae', -1.5, stool=1.0)
    abundant('Enterococcus_faecalis', -1.5, stool=.9)
    abundant('Prevotella_copri', -2., stool=2.0)
    abundant('Faecalibacterium_prausnitzii', -2., stool=1.7)
    abundant('Bacteroides_vulgatus', -2., stool=1.2)
    abundant('Bacteroides_uniformis', -2., stool=1.2)
    abundant('Bacteroides_fragilis', -2., stool=1.2)
    abundant('Eubacterium_rectale', -2., stool=1.2)

    for name in ('Streptococcus_mitis', 'Streptococcus_oralis',
                 'Streptococcus_salivarius', 'Streptococcus_sanguinis',
                 'Streptococcus_parasanguinis', 'Rothia_mucilaginosa',
                 'Rothia_dentocariosa', 'Neisseria_subflava',
                 'Neisseria_flavescens', 'Haemophilus_parainfluenzae',
                 'Prevotella_melaninogenica', 'Veillonella_parvula'):
        abundant(name, -2., oral=1.5)

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError('Hidden-layer size exceeds the task limit.')
    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(hidden_rows),
        'b1': np.array(hidden_biases, dtype=np.float64),
        'W2': np.stack(output_columns, axis=1),
    }
