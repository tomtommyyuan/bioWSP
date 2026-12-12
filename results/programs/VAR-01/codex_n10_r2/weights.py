import numpy as np


def build(features, classes):
    """Hand-written splice-site log-odds; no data or learned parameters."""
    donor = np.array([
        [.35, .35, .19, .11],  # exon -3
        [.60, .13, .13, .14],
        [.09, .035, .81, .065],
        [.002, .002, .994, .002],  # intron +1
        [.002, .007, .001, .990],
        [.60, .035, .33, .035],
        [.67, .075, .12, .135],
        [.08, .045, .82, .055],
        [.17, .15, .18, .50],
    ])
    # A broad pyrimidine tract, followed by the terminal YAG and exon.
    acceptor = np.array(
        [[.12, .28, .12, .48]] * 8
        + [[.08, .32, .08, .52]] * 8
        + [[.12, .32, .10, .46]] * 4
        + [[.20, .30, .15, .35],
           [.03, .70, .03, .24],
           [.97, .01, .01, .01],
           [.001, .001, .997, .001],
           [.25, .14, .49, .12],
           [.26, .24, .26, .24],
           [.25, .25, .25, .25]]
    )
    acceptor_weights = np.log2(4 * acceptor)
    filters = [
        dict(weight=np.log2(4 * donor), bias=-2.0,
             pool='max', start=96, end=140),
        dict(weight=acceptor_weights, bias=-2.0,
             pool='max', start=16, end=59),
    ]
    # Keep secondary plausible alignments when a stronger decoy masks the
    # genuine boundary. Use the full range and its two nonoverlapping halves.
    site_strengths = (1.0, 1.0)
    coefficients = [.5 * strength for strength in site_strengths]
    for site, strength in zip(tuple(filters), site_strengths):
        midpoint = (site['start'] + site['end']) // 2
        filters.append(dict(site, end=midpoint))
        coefficients.append(.5 * strength)
        filters.append(dict(site, start=midpoint))
        coefficients.append(.5 * strength)

    def motif(pattern, strength, start=41, end=136):
        codes = dict(A='A', C='C', G='G', T='T', R='AG', Y='CT',
                     S='CG', W='AT', K='GT', M='AC', N='ACGT')
        matrix = np.array([[float(base in codes[symbol]) for base in 'ACGT']
                           for symbol in pattern])
        filters.append(dict(weight=matrix, bias=1.0-len(pattern),
                            pool='mean', start=start, end=end))
        # Mean pooling times the number of starts counts exact motif occurrences.
        coefficients.append(strength * (end-start))

    # Purine-rich SR-protein and TRA2 enhancer elements. Each match is weak
    # compared with loss of an invariant splice-site nucleotide.
    for pattern in ('GAAGAA', 'GAGAAG', 'AAGAAG', 'AAGGAA',
                    'GAAGAG', 'GAGGAG', 'GGAAGA', 'GGAGGA',
                    'GAGGAA', 'AGAAGA', 'AGGAAG', 'AGGAGA'):
        motif(pattern, .20)
    motif('SRSASGA', .30, end=135)  # SRSF1 consensus
    motif('SSNG', .12, end=138)     # SRSF2 consensus
    motif('AGAA', .15, end=138)     # TRA2 recognition core
    # Short purine-rich cores provide weak support in diverse flanking
    # contexts; longer motifs above provide the more specific evidence.
    for pattern in ('GAA', 'GGA', 'AAG', 'AGA'):
        motif(pattern, .05, end=139)
    for pattern in ('CAGACG', 'CAGGAC'):
        motif(pattern, .20)
    motif('ACGAC', .15, end=137)
    motif('GAYGAY', .20)
    return dict(filters=filters, V=np.array([coefficients]), b=np.zeros(1))
