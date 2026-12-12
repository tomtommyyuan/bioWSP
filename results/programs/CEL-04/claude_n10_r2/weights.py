import numpy as np

# Hand-set marker weights (knowledge-based, no training).
# Class order: B_cell, CD14_monocyte, CD34_progenitor, NK_cell, CD4_memory_T, CD8_naive_T, CD4_naive_T, Treg

B_MARK = dict(CD79A=1.5, CD79B=1.2, MS4A1=1.5, CD19=1.0, CD22=1.0, BANK1=1.0, VPREB3=1.0, TCL1A=1.0,
              LINC00926=1.0, FCER2=0.8, CR2=0.6, HLA_DQA1=0.6, HLA_DQB1=0.6, HLA_DRA=0.5, HLA_DRB1=0.4,
              HLA_DPA1=0.4, HLA_DPB1=0.4, CD74=0.4, IL4R=0.2, CD37=0.3, FCRLA=0.8, FCRL1=0.6, FCRL2=0.6,
              FCRL5=0.5, BLK=0.8, PAX5=1.0, SPIB=0.6, CD72=0.6, TNFRSF13C=0.6, KIAA0125=0.4, CD24=0.5,
              MEF2C=0.4, POU2AF1=0.6, IGLL5=0.6, HVCN1=0.4, CD40=0.5, BLNK=0.5, EBF1=0.8, TSPAN13=0.4,
              IRF8=0.3, MZB1=0.2, CXCR5=0.4, FAM129C=0.6, STAG3=0.3, SWAP70=0.3)

MONO_MARK = dict(LYZ=0.8, S100A8=0.9, S100A9=0.9, CD14=1.5, FCN1=1.2, S100A12=1.0, VCAN=1.2, CST3=0.6,
                 TYROBP=0.4, FCER1G=0.4, LGALS2=0.6, CSTA=0.8, MNDA=1.0, CD68=0.6, AIF1=0.5, LST1=0.4,
                 SERPINA1=0.8, MS4A6A=0.8, CEBPD=0.4, CTSS=0.5, FTL=0.3, G0S2=0.5, IL1B=0.4, CD163=0.6,
                 FPR1=0.8, TYMP=0.5, CFD=0.6, LGALS3=0.3, KLF4=0.4, CPVL=0.6, NCF2=0.5, MPEG1=0.6,
                 CEBPB=0.4, SAT1=0.2, PSAP=0.2, CTSB=0.3, CD36=0.6, CSF3R=0.5, CYBB=0.4, LILRB2=0.5,
                 CSF1R=0.5, ZNF385A=0.2, RNF130=0.3, CLEC7A=0.5, TLR2=0.4, PLBD1=0.5,
                 MS4A7=0.4, FCGR1A=0.4, CD33=0.3, ITGAM=0.4, SPI1=0.4, NAMPT=0.2, BCL2A1=0.3, CTSD=0.3,
                 LGALS1=0.1, S100A6=0.1, CCR2=0.4, IL8=0.3, IFI30=0.3, TIMP1=0.1, MAFB=0.5, RETN=0.5,
                 # progenitor genes argue against a mature monocyte
                 CD34=-1.5, SPINK2=-1.0, PRSS57=-1.0, MPO=-0.6, ELANE=-0.6, AZU1=-0.6, PRTN3=-0.6,
                 CTSG=-0.5, MS4A3=-0.3, SOX4=-0.6, MYB=-0.6, CYTL1=-0.8, EGFL7=-0.6, NPM1=-0.2,
                 STMN1=-0.4, KIAA0125=-0.6, CD164=-0.3, NREP=-0.4, C1QTNF4=-0.6, HLF=-0.5, CRHBP=-0.6,
                 AVP=-0.6, GATA2=-0.6, CPA3=-0.5, TFRC=-0.2)
B_MARK.update(CD34=-1.5, SPINK2=-1.0, PRSS57=-1.0, DNTT=-1.0, IGLL1=-1.0, VPREB1=-1.0, SOX4=-0.4,
              CYTL1=-0.8, EGFL7=-0.6, MYB=-0.5, CRHBP=-0.6, AVP=-0.6, GATA2=-0.6, NPM1=-0.2,
              STMN1=-0.4, MPO=-0.5, CPA3=-0.5, C1QTNF4=-0.5, HLF=-0.5)

CD34_MARK = dict(CD34=2.0, PRSS57=1.2, SPINK2=1.5, CYTL1=1.2, EGFL7=1.0, GATA2=1.0, AVP=1.2, CRHBP=1.2,
                 MYB=0.8, KIAA0125=0.8, SOX4=0.8, PROM1=1.0, KIT=1.0, MEIS1=1.0, MLLT3=0.6, BAALC=1.0,
                 CD164=0.4, NPM1=0.2, STMN1=0.5, TFRC=0.3, IGLL1=1.0, DNTT=1.0, MPO=0.8, ELANE=0.8,
                 AZU1=0.8, PRTN3=0.8, CPA3=0.8, HDC=0.6, C1QTNF4=0.8, ANKRD28=0.3, NREP=0.6, LAPTM4B=0.6,
                 HOPX=0.2, CD38=0.2, MSI2=0.4, HLF=0.8, PROCR=0.5, FLT3=0.6, ERG=0.6, NPR3=0.6,
                 SMIM10=0.3, TSC22D1=0.3, GUCY1A3=0.6, GPR126=0.5, VPREB1=1.0, CTSG=0.6, MS4A3=0.5,
                 CLEC12A=0.3, SRGN=0.1, CD99=0.2, HMGA1=0.3, H2AFY=0.3, SERPINB1=0.3,
                 MDK=0.4, GYPC=0.2, CDK6=0.5, PDZD8=0.3, FAM101B=0.2, TPSAB1=0.5, CLEC11A=0.5,
                 CALCRL=0.5, IGFBP2=0.4, MYCN=0.5, SPN=0.0, HBD=0.4, CA1=0.4, KLF1=0.4, GATA1=0.5,
                 PLEK=0.1, MKI67=0.3, TOP2A=0.3, TUBB=0.2, NUCB2=0.3)

NK_MARK = dict(GNLY=1.2, NKG7=1.0, KLRD1=1.0, KLRF1=1.5, PRF1=1.0, GZMB=1.0, GZMA=0.6, FCGR3A=1.0,
               NCAM1=1.0, CTSW=0.6, CST7=0.6, SPON2=1.0, FGFBP2=0.8, SH2D1B=1.2, TYROBP=0.8, FCER1G=0.8,
               XCL1=0.6, XCL2=0.6, KLRC1=0.8, IL2RB=0.6, GZMH=0.3, HOPX=0.4, KLRB1=0.2, CD160=0.5,
               CD247=0.3, CLIC3=0.6, AKR1C3=0.8, IGFBP7=0.6, PTGDR=0.4, MYOM2=0.6, CCL4=0.3, CCL3=0.3,
               CD7=0.3, TXK=0.3, KIR2DL1=0.6, KIR2DL3=0.6, KIR2DL4=0.6, KIR3DL1=0.6, KIR3DL2=0.6,
               KIR2DS4=0.6, NCR1=0.8, NCR3=0.3, SH2D1B_=0.0, PRSS23=0.4, LAIR2_=0.0, TTC38=0.4,
               B3GAT1=0.3, SPTSSB=0.3, CMC1=0.4, TBX21=0.5, EOMES=0.3, CCL5=0.2, PLEK=0.2, LYAR=0.0)
NK_NEG = dict(CD3D=-1.2, CD3E=-0.6, CD3G=-1.0, CD5=-1.0, CD6=-1.0, CD28=-1.0, TRAT1=-1.0, CD8B=-0.8,
              CD4=-0.6, LEF1=-0.5, CCR7=-0.5, IL7R=-0.4, BCL11B=-0.8, CD40LG=-0.6, LDHB=-0.2)

T_MARK = dict(CD3D=1.2, CD3E=1.0, CD3G=1.0, CD2=0.4, CD5=0.8, CD6=0.8, CD28=0.6, TRAT1=0.8, LCK=0.4,
              CD247=0.2, IL7R=0.3, LDHB=0.3, CD27=0.3, BCL11B=0.8, TCF7=0.5, LEF1=0.3, CD7=0.1, LAT=0.4,
              ITK=0.4, SIT1=0.5, CD96=0.2, GIMAP7=0.2, GIMAP4=0.2, GIMAP5=0.2, LTB=0.2, IL32=0.2,
              TXK=0.1, CD1E=0.0, UBASH3A=0.4, THEMIS=0.5, SH2D1A=0.3, SKAP1=0.3, CAMK4=0.4, TRABD2A=0.3,
              CD48=0.1)

# Subtype axes (added on top of T_MARK)
CD8_AXIS = dict(CD8B=2.0, CD8A=1.6, RUNX3=0.4, CRTAM=0.6, KLRK1=0.5, CD248=0.6, CTSW=0.2,
                ZBTB7B=-0.5, CD4=-1.5, CD40LG=-0.9, ANKRD55=-0.5, IL6ST=-0.2)
CD8N_EXTRA = {"RP11-291B21.2": 1.0, "S100B": 1.0, "NELL2": 0.4, "LRRN3": 0.0, "OXNAD1": 0.3,
              "RGS10": 0.1, "GZMH": 0.6, "NKG7": 0.3, "CCL5": 0.3, "CST7": 0.3, "FGFBP2": 0.3,
              "ZNF683": 0.3, "GNLY": 0.2, "FOXP3": -1.0, "IL2RA": -0.6, "ADTRP": -0.3}

NAIVE_AXIS = dict(CCR7=0.6, SELL=0.6, LEF1=0.5, TCF7=0.2, PIK3IP1=0.4, NOSIP=0.4, LDHB=0.2, SATB1=0.3,
                  TSHZ2=0.4, FHIT=0.4, PRKCA=0.3, BACH2=0.4, LRRN3=0.4, CHI3L2=0.4, TRABD2A=0.3,
                  SERINC5=0.2, PASK=0.3, MAL=0.2, NOG=0.3, AIF1=0.1, PECAM1=0.0, SOX4=0.2,
                  S100A4=-0.8, ANXA1=-0.6, S100A11=-0.5, LGALS1=-0.5, CRIP1=-0.3, VIM=-0.3, AHNAK=-0.3,
                  IL32=-0.5, KLRB1=-0.6, PLP2=-0.3, TIMP1=-0.4, ITGB1=-0.5, LMNA=-0.3, AQP3=-0.2,
                  GZMK=-0.4, CCL5=-0.3, GZMA=-0.2, CD58=-0.3, DUSP4=-0.3, PRDM1=-0.3, MAF=-0.4,
                  CCR6=-0.4, CCR4=-0.4, TNFRSF4=-0.3, ANXA2=-0.4, EMP3=-0.3, CXCR3=-0.3, CXCR6=-0.4,
                  HOPX=-0.2, SH3BGRL3=-0.2, CAPG=-0.2, PTGER2=-0.2, MYO1F=-0.2, CD99=-0.1, IL2RB=-0.2,
                  FAS=-0.4, HLA_DRA=-0.2, PPP1R16B=-0.2, CTSH=-0.2, LGALS3=-0.2, TNFRSF18=-0.2,
                  CTLA4=-0.3, IL2RA=-0.2, CD52=-0.1, MIR4435_1HG=-0.2, LINC00152=-0.2)

CD4_AXIS = {k: -v for k, v in CD8_AXIS.items()}
CD4_AXIS.update(dict(CD4=1.5, CD40LG=0.8, ANKRD55=0.6, ZBTB7B=0.5, IL6ST=0.2))
CD4N_EXTRA = dict(ADTRP=0.4, TSHZ2=0.2, FHIT=0.2, MAL=0.2, NOSIP=0.1, FOXP3=-1.5, IL2RA=-0.6,
                  CTLA4=-0.4, IKZF2=-0.5, RTKN2=-0.5)

TREG_AXIS = dict(FOXP3=2.0, IL2RA=1.2, CTLA4=1.0, TIGIT=0.8, IKZF2=1.0, RTKN2=1.0, FCRL3=0.6,
                 LAIR2=0.8, TNFRSF18=0.6, TNFRSF4=0.1, BATF=0.1, LAYN=0.8, F5=0.6, FANK1=0.5, CCR8=0.6,
                 ENTPD1=0.3, TNFRSF1B=0.2, LRRC32=0.6, IL1R1=0.2, IL1R2=0.3, PMCH=0.3, HPGD=0.3,
                 IL7R=-0.5, KLRB1=-0.4, CCL5=-0.3, GZMK=-0.3, CD40LG=-0.3, CCR6=-0.1, GZMA=-0.2)
MEM_EXTRA = dict(IL7R=0.5, KLRB1=0.5, CCL5=0.3, GZMK=0.3, CD40LG=0.3, ANXA1=0.2, GZMA=0.2, CST7=0.1,
                 CCR6=0.1, FOXP3=-1.0,
                 IL2RA=-0.4, IKZF2=-0.4, RTKN2=-0.4, CTLA4=-0.3)


RP_W = 0.0  # disabled: acts as a large offset rather than a contrast


def _add(W, idx, c, d, scale=1.0):
    for g, v in d.items():
        name = g.replace('_', '-') if g not in idx else g
        if name in idx:
            W[c, idx[name]] += v * scale


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    C = {c: i for i, c in enumerate(classes)}
    W = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes))

    _add(W, idx, C['B_cell'], B_MARK)
    _add(W, idx, C['CD14_monocyte'], MONO_MARK)
    _add(W, idx, C['CD34_progenitor'], CD34_MARK, 1.3)
    b[C['CD34_progenitor']] += 1.0
    b[C['CD4_naive_T']] += 1.9
    b[C['CD8_naive_T']] += 0.4
    b[C['Treg']] += 0.2

    # Ribosomal-protein content: higher in naive T cells than in memory / regulatory T cells.
    rp = [i for g, i in idx.items()
          if g.startswith(('RPL', 'RPS')) and '-' not in g and g[3:4].isdigit() and 'P' not in g[3:]]
    for t, v in (('CD8_naive_T', RP_W), ('CD4_naive_T', RP_W), ('CD4_memory_T', -RP_W), ('Treg', -RP_W)):
        W[C[t], rp] += v
    _add(W, idx, C['NK_cell'], NK_MARK)
    _add(W, idx, C['NK_cell'], NK_NEG)

    T = ['CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg']
    for t in T:
        _add(W, idx, C[t], T_MARK)
    # CD4 vs CD8
    for t in ['CD4_memory_T', 'CD4_naive_T', 'Treg']:
        _add(W, idx, C[t], CD4_AXIS, 0.5)
    _add(W, idx, C['CD8_naive_T'], CD8_AXIS, 0.5)
    _add(W, idx, C['CD8_naive_T'], CD8N_EXTRA)
    # naive vs memory
    for t in ['CD8_naive_T', 'CD4_naive_T']:
        _add(W, idx, C[t], NAIVE_AXIS, 0.5)
    for t in ['CD4_memory_T', 'Treg']:
        _add(W, idx, C[t], NAIVE_AXIS, -0.5)
    _add(W, idx, C['CD4_naive_T'], CD4N_EXTRA)
    # Treg vs conventional memory
    _add(W, idx, C['Treg'], TREG_AXIS, 1.3)
    _add(W, idx, C['CD4_memory_T'], MEM_EXTRA)

    return {'W0': W.astype(np.float32), 'b': b.astype(np.float32)}
