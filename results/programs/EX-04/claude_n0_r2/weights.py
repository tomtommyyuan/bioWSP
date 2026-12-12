import numpy as np

# Hand-set model of peak VO2 (mL/kg/min) from the first 4 min of a treadmill ramp.
# Inputs are z-scores. Assumed raw scales (training population of an exercise lab,
# mostly young active males): age ~28 +/- 11 y, sex 1 = female (~14%),
# weight ~72 +/- 12 kg, height ~175 +/- 8 cm.

AGE_MEAN, AGE_SD = 28.0, 11.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))

    def w(name, v):
        W0[0, idx[name]] = v

    # Sex: women ~6 mL/kg/min lower at equal submaximal HR (part of the raw
    # ~9 gap is already carried by their higher HR at the same speed).
    # SD of a 14% binary = 0.35 -> -6 * 0.35 per z.
    w("sex_code", -2.1)
    # Body size: ~ -0.6 mL/kg/min per BMI unit. dBMI/dkg ~0.33, dBMI/dcm ~ -0.27.
    w("weight_kg", -2.4)   # -0.6*0.33*12
    w("height_cm", +1.3)   # +0.6*0.27*8
    # Heart rate at a given (protocol-fixed) speed: lower HR -> larger reserve
    # -> higher VO2max (HR-reserve / %VO2R logic, ~ -0.25 mL/kg/min per bpm
    # after attenuation for HR noise and lag). Split between end-of-window HR
    # (best submax marker) and mean HR.
    w("hr_final_30sec", -2.5)
    w("hr_mean", -1.0)
    # External work: if the protocol pushed less (low speed tail), the low HR
    # is not a sign of fitness, so pull the prediction down.
    w("speed_final_kmh", +0.8)
    w("speed_mean_kmh", +0.4)

    # Age: flat in youth, declining ~0.28 mL/kg/min per year after ~22 y.
    z22 = (22.0 - AGE_MEAN) / AGE_SD
    W1 = np.zeros((1, n))
    W1[0, idx["age_years"]] = 1.0
    b1 = np.array([-z22])
    W2 = np.array([[-0.28 * AGE_SD]])

    # Intercept: typical male (~86% of tests) lands near 48, overall near 46.5.
    b = np.array([47.8])
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
