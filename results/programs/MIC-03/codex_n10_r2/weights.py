import numpy as np


def build(features, classes):
    """Hand-specified ecological evidence; no data access or fitted parameters.

    Linear terms use x + 5, so an absent species contributes exactly zero.
    ReLU terms add evidence when a marker exceeds a meaningful abundance.
    """
    n = len(features)
    ci = {name: i for i, name in enumerate(classes)}
    si = {f.split('|')[-1].removeprefix('s__'): i
          for i, f in enumerate(features) if '|s__' in f}
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.array([{'stool': 7.0, 'oralcavity': -1.0, 'skin': 0.0,
                   'vagina': -3.0, 'nasalcavity': -1.0}[c] for c in classes])

    gut = set('''Absiella Acetatifactor Acidaminococcus Adlercreutzia
        Agathobaculum Akkermansia Alistipes Allisonella Anaerofustis
        Anaeromassilibacillus Anaerostipes Anaerotignum Anaerotruncus
        Asaccharobacter Bacteroides Barnesiella Bifidobacterium Bilophila
        Blautia Butyricicoccus Butyricimonas Butyrivibrio Catabacter
        Catenibacterium Christensenella Cloacibacillus Clostridioides
        Clostridium Collinsella Coprobacillus Coprobacter Coprococcus
        Desulfovibrio Dielma Dorea Eggerthella Eisenbergiella Elusimicrobium
        Enorma Enterorhabdus Erysipelatoclostridium Eubacterium
        Faecalibacterium Faecalibaculum Faecalicatena Faecalicoccus
        Faecalitalea Flavonifractor Fusicatenibacter Gemmiger Gordonibacter
        Holdemanella Holdemania Hungatella Intestinibacter Intestinimonas
        Lachnoclostridium Lachnospira Lactonifactor Lawsonibacter
        Marvinbryantia Massiliomicrobiota Mediterranea Megamonas
        Methanomassiliicoccus Methanosphaera Mitsuokella Monoglobus
        Odoribacter Oscillibacter Oxalobacter Parabacteroides Paraprevotella
        Parasutterella Phascolarctobacterium Pseudoflavonifractor Rikenella
        Romboutsia Roseburia Ruminococcus Ruthenibacterium Sellimonas
        Subdoligranulum Succinatimonas Sutterella Turicibacter Tyzzerella
        Victivallis'''.split())
    oral = set('''Abiotrophia Aggregatibacter Alloprevotella Anaeroglobus
        Bulleidia Capnocytophaga Cardiobacterium Catonella Centipeda
        Desulfobulbus Desulfomicrobium Eikenella Filifactor Fretibacterium
        Gemella Granulicatella Johnsonella Kingella Lachnoanaerobaculum
        Lautropia Leptotrichia Mogibacterium Morococcus Neisseria Olsenella
        Oribacterium Parascardovia Peptoanaerobacter Pseudoramibacter
        Rothia Scardovia Selenomonas Shuttleworthia Simonsiella
        Solobacterium Stomatobaculum Tannerella'''.split())
    skin = set('''Brevibacterium Dermabacter Dermacoccus Kocuria Kytococcus
        Lawsonella Micrococcus'''.split())

    def put(species, **scores):
        if species in si:
            for c, value in scores.items():
                W0[ci[c], si[species]] = value

    for f in features:
        if '|s__' not in f:
            continue
        lineage = dict(p.split('__', 1) for p in f.split('|') if '__' in p)
        s, g, family = lineage['s'], lineage.get('g', ''), lineage.get('f', '')
        if g in gut:
            put(s, stool=0.50)
        elif family in {'Lachnospiraceae', 'Ruminococcaceae', 'Eubacteriaceae'}:
            put(s, stool=0.40)
        if family == 'Enterobacteriaceae' or g == 'Enterococcus':
            put(s, stool=0.30)
        if g in oral:
            put(s, oralcavity=0.60)
        if g in skin:
            put(s, skin=0.60, nasalcavity=0.10)
        if g == 'Cutibacterium':
            put(s, skin=0.85, nasalcavity=0.40)
        if g == 'Staphylococcus':
            put(s, skin=0.55, nasalcavity=0.40)
        if g == 'Corynebacterium':
            put(s, skin=0.50, nasalcavity=0.30)
        if g == 'Malassezia':
            put(s, skin=1.20)
        if g == 'Acinetobacter':
            put(s, skin=0.18, nasalcavity=0.08)
        if g in {'Pseudomonas', 'Sphingomonas', 'Methylobacterium', 'Roseomonas'}:
            put(s, skin=0.08)
        if g == 'Anaerococcus':
            put(s, skin=0.35, vagina=0.20, nasalcavity=0.15)
        if g == 'Peptoniphilus':
            put(s, skin=0.25, vagina=0.25)
        if g == 'Actinomyces':
            put(s, oralcavity=0.50)
        if g == 'Atopobium':
            put(s, oralcavity=0.50)
        if g == 'Veillonella':
            put(s, oralcavity=0.45, stool=0.10)
        if g == 'Prevotella':
            if '_CAG_' in s or s in {'Prevotella_copri', 'Prevotella_stercorea'}:
                put(s, stool=0.60)
            else:
                put(s, oralcavity=0.60)
        if g == 'Porphyromonas':
            put(s, oralcavity=0.45)
        if g == 'Treponema':
            put(s, oralcavity=0.55)
        # Oral identifiers take precedence over family-level gut assignments.
        if 'oral_taxon' in s:
            put(s, stool=0.0, oralcavity=0.75)

    for s in '''Streptococcus_australis Streptococcus_cristatus
        Streptococcus_gordonii Streptococcus_infantis Streptococcus_mitis
        Streptococcus_mutans Streptococcus_oralis Streptococcus_parasanguinis
        Streptococcus_peroris Streptococcus_salivarius Streptococcus_sanguinis
        Streptococcus_sinensis Streptococcus_sobrinus Streptococcus_vestibularis
        Streptococcus_viridans Streptococcus_anginosus_group
        Streptococcus_milleri Streptococcus_sp_A12 Streptococcus_sp_SK643
        Haemophilus_parainfluenzae Haemophilus_parahaemolyticus
        Haemophilus_haemolyticus Haemophilus_sputorum
        Fusobacterium_nucleatum Fusobacterium_periodonticum
        Fusobacterium_hwasookii Fusobacterium_naviforme
        Campylobacter_concisus Campylobacter_curvus Campylobacter_gracilis
        Campylobacter_rectus Campylobacter_showae
        Corynebacterium_matruchotii Corynebacterium_durum
        Eubacterium_brachy Eubacterium_infirmum Eubacterium_minutum
        Eubacterium_nodatum Eubacterium_saphenum Eubacterium_sulci
        Methanobrevibacter_oralis Peptostreptococcus_stomatis
        Propionibacterium_acidifaciens Megasphaera_micronuciformis
        Dialister_pneumosintes Parvimonas_micra'''.split():
        put(s, oralcavity=0.65, stool=0.0, skin=0.0, nasalcavity=0.0)

    for s in '''Lactobacillus_crispatus Lactobacillus_iners
        Lactobacillus_gasseri Lactobacillus_jensenii Lactobacillus_vaginalis
        Lactobacillus_paragasseri Gardnerella_vaginalis Atopobium_vaginae
        Sneathia_amnii Mobiluncus_curtisii Mobiluncus_mulieris Prevotella_amnii
        Prevotella_bivia Prevotella_disiens Prevotella_timonensis
        Megasphaera_sp_BV3C16_1 Megasphaera_sp_MJR8396C
        Mageeibacillus_indolicus'''.split():
        put(s, vagina=0.90, oralcavity=0.0)
    for s in '''Ureaplasma_parvum Ureaplasma_urealyticum Mycoplasma_hominis
        Aerococcus_christensenii Peptoniphilus_sp_BV3C26
        Peptoniphilus_sp_DNF00840'''.split():
        put(s, vagina=0.60)
    for s in '''Actinomyces_turicensis Actinomyces_urogenitalis
        Actinomyces_neuii Actinomyces_radingae'''.split():
        put(s, oralcavity=0.0, vagina=0.20, skin=0.20)

    put('Streptococcus_agalactiae', stool=0.15, vagina=0.35)
    put('Streptococcus_thermophilus', stool=0.25)
    put('Streptococcus_gallolyticus', stool=0.40)
    put('Treponema_succinifaciens', stool=0.60, oralcavity=0.0)
    put('Methanobrevibacter_smithii', stool=0.65)
    put('Bifidobacterium_dentium', stool=0.20, oralcavity=0.25)
    put('Dialister_invisus', stool=0.25, oralcavity=0.20)
    put('Dialister_succinatiphilus', stool=0.50)
    put('Dialister_micraerophilus', vagina=0.40)
    put('Fusobacterium_mortiferum', stool=0.40)
    put('Fusobacterium_varium', stool=0.40)
    put('Finegoldia_magna', skin=0.40, vagina=0.20, nasalcavity=0.15)
    put('Enhydrobacter_aerosaccus', skin=0.50, nasalcavity=0.15)
    put('Dolosigranulum_pigrum', nasalcavity=1.40)
    put('Corynebacterium_accolens', skin=0.40, nasalcavity=0.95)
    put('Corynebacterium_pseudodiphtheriticum', skin=0.10, nasalcavity=1.20)
    put('Corynebacterium_tuberculostearicum', skin=0.60, nasalcavity=0.60)
    put('Corynebacterium_striatum', skin=0.50, nasalcavity=0.70)
    put('Staphylococcus_aureus', skin=0.40, nasalcavity=0.65)
    put('Staphylococcus_lugdunensis', skin=0.60, nasalcavity=0.80)
    put('Staphylococcus_epidermidis', skin=0.60, nasalcavity=0.60)
    for s in ['Staphylococcus_hominis', 'Staphylococcus_capitis', 'Staphylococcus_auricularis']:
        put(s, skin=0.90, nasalcavity=0.30)
    for s in ['Moraxella_catarrhalis', 'Moraxella_nonliquefaciens', 'Moraxella_lincolnii']:
        put(s, nasalcavity=1.0, skin=0.10)
    put('Moraxella_osloensis', skin=0.60, nasalcavity=0.35)
    put('Haemophilus_influenzae', oralcavity=0.25, nasalcavity=0.50)
    put('Streptococcus_pneumoniae', oralcavity=0.20, nasalcavity=0.60)
    put('Neisseria_meningitidis', oralcavity=0.20, nasalcavity=0.50)
    put('Staphylococcus_auricularis', skin=1.20)
    for s in '''Acinetobacter_johnsonii Acinetobacter_lwoffii
        Acinetobacter_radioresistens'''.split():
        put(s, skin=0.65)
    for s in '''Micrococcus_luteus Kocuria_rhizophila Kocuria_rosea
        Kocuria_kristinae Moraxella_osloensis'''.split():
        put(s, skin=1.0)
    put('Enhydrobacter_aerosaccus', skin=0.80)
    put('Dermabacter_hominis', skin=0.90)
    put('Corynebacterium_jeikeium', skin=0.80)

    # Gut consortia are more specific than shared aerotolerant colonizers.
    W0[ci['stool']] *= 2.5
    for s in '''Lactobacillus_acidophilus Lactobacillus_johnsonii
        Lactobacillus_reuteri Lactobacillus_rhamnosus Lactobacillus_ruminis
        Lactobacillus_mucosae Lactobacillus_plantarum Lactobacillus_fermentum
        Lactobacillus_salivarius'''.split():
        put(s, stool=0.60)
    put('Lactobacillus_vaginalis', vagina=0.40, oralcavity=0.20)
    for s in '''Streptococcus_mitis Streptococcus_salivarius Streptococcus_oralis
        Streptococcus_parasanguinis Streptococcus_anginosus_group
        Haemophilus_parainfluenzae Veillonella_parvula Veillonella_dispar
        Veillonella_atypica'''.split():
        put(s, oralcavity=0.40)

    # A coherent intestinal community is contrary evidence for a vaginal origin.
    W0[ci['vagina']] -= 0.25 * W0[ci['stool']]

    # Convert centered evidence W0 @ (x + 5) into the required raw-x form.
    b += 5.0 * W0.sum(axis=1)
    # Lactobacillus-dominated vaginal communities often have low diversity;
    # diverse bacterial-vaginosis communities still have multiple specific markers.
    if 'shannon_diversity' in features:
        W0[ci['vagina'], features.index('shannon_diversity')] = -1.5
        b[ci['vagina']] += 1.0
    rows, offsets, outputs = [], [], []

    def hinge(species, threshold, **scores):
        if species not in si:
            return
        row = np.zeros(n)
        row[si[species]] = 1.0
        out = np.zeros(len(classes))
        for c, value in scores.items():
            out[ci[c]] = value
        rows.append(row)
        offsets.append(-threshold)
        outputs.append(out)

    for s in '''Lactobacillus_crispatus Lactobacillus_iners
        Lactobacillus_jensenii Gardnerella_vaginalis
        Atopobium_vaginae Sneathia_amnii Mobiluncus_curtisii Mobiluncus_mulieris
        Prevotella_bivia Prevotella_amnii Prevotella_disiens
        Mageeibacillus_indolicus'''.split():
        hinge(s, -3.0, vagina=2.5)
    hinge('Lactobacillus_gasseri', -2.0, vagina=3.0)
    hinge('Lactobacillus_vaginalis', -2.5, vagina=1.5)
    for s in ['Ureaplasma_parvum', 'Ureaplasma_urealyticum']:
        hinge(s, -3.0, vagina=1.0)

    for s, strength in [('Dolosigranulum_pigrum', 6.0),
                        ('Corynebacterium_accolens', 5.5),
                        ('Corynebacterium_pseudodiphtheriticum', 6.0),
                        ('Moraxella_catarrhalis', 6.0),
                        ('Moraxella_nonliquefaciens', 6.0),
                        ('Corynebacterium_striatum', 1.0),
                        ('Staphylococcus_aureus', 2.0),
                        ('Staphylococcus_lugdunensis', 1.0)]:
        hinge(s, -3.0, nasalcavity=strength)
    hinge('Staphylococcus_aureus', -1.0, nasalcavity=3.0)
    hinge('Cutibacterium_acnes', -2.0, skin=3.0)
    for s, strength in [('Cutibacterium_granulosum', 2.0),
                        ('Cutibacterium_avidum', 1.5),
                        ('Staphylococcus_hominis', 1.2),
                        ('Staphylococcus_capitis', 1.2),
                        ('Staphylococcus_auricularis', 1.5),
                        ('Malassezia_globosa', 2.0),
                        ('Malassezia_restricta', 2.0),
                        ('Malassezia_sympodialis', 2.0),
                        ('Malassezia_pachydermatis', 2.0),
                        ('Lawsonella_clevelandensis', 1.5),
                        ('Dermabacter_hominis', 0.8)]:
        hinge(s, -2.5, skin=strength)
    hinge('Staphylococcus_epidermidis', -3.0, skin=0.5, nasalcavity=0.5)
    hinge('Corynebacterium_tuberculostearicum', -3.0, skin=1.5, nasalcavity=1.5)
    for s in '''Corynebacterium_jeikeium Corynebacterium_amycolatum
        Corynebacterium_simulans Corynebacterium_minutissimum'''.split():
        hinge(s, -2.0, skin=2.5)
    for s in '''Faecalibacterium_prausnitzii Prevotella_copri
        Bacteroides_vulgatus Bacteroides_dorei Bacteroides_uniformis
        Bifidobacterium_longum Bifidobacterium_breve'''.split():
        hinge(s, -2.0, stool=1.0)
    hinge('Escherichia_coli', -2.0, stool=0.8)
    hinge('Klebsiella_pneumoniae', -2.0, stool=0.4)
    for s in '''Streptococcus_mitis Streptococcus_salivarius Streptococcus_oralis
        Rothia_mucilaginosa Neisseria_subflava Haemophilus_parainfluenzae
        Prevotella_melaninogenica Veillonella_parvula'''.split():
        hinge(s, -2.0, oralcavity=1.0)

    # A bounded bonus for characteristic dental/oral organisms also permits
    # sparse oral communities. Shared enteric streptococci are excluded.
    oral_anchor = np.zeros(n)
    for s in '''Neisseria_subflava Neisseria_flavescens Neisseria_mucosa
        Neisseria_sicca Neisseria_elongata Neisseria_perflava
        Streptococcus_gordonii Streptococcus_sanguinis Streptococcus_cristatus
        Streptococcus_peroris Rothia_dentocariosa Corynebacterium_matruchotii
        Corynebacterium_durum Capnocytophaga_gingivalis Capnocytophaga_ochracea
        Capnocytophaga_sputigena Capnocytophaga_leadbetteri
        Tannerella_forsythia Porphyromonas_gingivalis Treponema_denticola
        Leptotrichia_buccalis Leptotrichia_wadei Lautropia_mirabilis
        Cardiobacterium_hominis Aggregatibacter_actinomycetemcomitans'''.split():
        if s in si:
            oral_anchor[si[s]] = 1.0
    for threshold, coefficient in [(2.0, 2.0), (4.0, -2.0)]:
        rows.append(oral_anchor.copy())
        offsets.append(5.0 * oral_anchor.sum() - threshold)
        out = np.zeros(len(classes))
        out[ci['oralcavity']] = coefficient
        outputs.append(out)

    assert 1 <= len(rows) <= 64
    return {'W0': W0, 'b': b, 'W1': np.array(rows), 'b1': np.array(offsets),
            'W2': np.array(outputs).T}
