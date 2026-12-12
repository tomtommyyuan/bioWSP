# Hand-written hourly sepsis early-warning score

## What the model does
`weights.py` builds a small hidden-layer model (H = 57 ReLU units). Every weight is set by hand and nothing is
fitted. All the evidence for sepsis goes into logit 1, and logit 0 stays at 0. That makes the score a sum of
hand-set log-odds contributions plus an intercept of -5.6 (corrected for the "lab drawn" terms below). The intercept
places a physiologically normal patient at about the 2% base rate. As a result, few hours score above 0.

1. **Abnormal-value hinges (52 units):** each variable adds risk only once it leaves its normal range. Each one has
   a second, opposite hinge that caps it, so a bad value or a unit error (for example FiO2 = 50) cannot take over the
   score. The terms, roughly in order of weight:
   - **Vitals** (SIRS, qSOFA and NEWS signs):
     - fever above 37.6 °C (+0.8 per °C) and hypothermia below 36.2 °C
     - heart rate above 90
     - breathing rate above 20
     - MAP below 70 and SBP below 100
     - SpO2 below 95
     - FiO2 above 0.4 (oxygen support or a ventilator)
   - **Perfusion and acid–base:** lactate above 1.8, pH below 7.35, low bicarbonate, low base excess.
   - **Inflammation and blood counts:**
     - high or low white cell count
     - platelets below 150 (SOFA clotting score)
     - long PTT, low fibrinogen, low haematocrit
   - **Organ failure:**
     - creatinine and BUN (SOFA kidney score)
     - total bilirubin (SOFA liver score)
     - AST
   - **Metabolic:** high glucose, low calcium, high chloride, high phosphate.
2. **Time in the ICU:** the risk rises with ICULOS, steeply over the first 10 h (+0.1/h), then more slowly up to
   about 170 h, then stays flat. This follows the known shape of the challenge data: there are few positive hours
   early in a stay, and a high share of positives among long stays. The fixed 6-hour pre-onset label window makes
   the positive hours collect later in a stay.
3. **Time in hospital before the ICU:** a longer stay before ICU admission (negative HospAdmTime, capped at 72 h)
   adds up to +0.43. These patients have worsened on the ward and are more exposed to hospital-acquired infection.
4. **Small linear terms:** age (+0.006 per year), male sex, medical ICU.
5. **"Lab drawn this hour" bonuses:** a value measured in this hour raises the score a little. The largest bonus is
   for lactate (+0.25); smaller ones are for WBC, temperature, pH, BUN and fibrinogen. Doctors order these tests when
   they suspect infection or shock, and the sepsis label itself depends on cultures and antibiotics ordered then.

## Why I expect it to work
The label marks Sepsis-3 onset: suspected infection plus a SOFA rise of 2 or more points. It is also brought forward
6 hours. The features that track it best are therefore:
- the SIRS and qSOFA signs that lead clinicians to suspect infection (fever, fast heart rate, fast breathing, low
  blood pressure, abnormal white cell count)
- the markers of SOFA organ failure (oxygen need, platelets, bilirubin, creatinine, MAP, lactate)
- time in the ICU, which is one of the strongest features reported for this dataset

The additive design with capped hinges is monotone and easy to read, and it is robust to outliers. Because only the
ranking (AUROC) matters, getting the direction and rough size of each effect right matters most.

## Limits
- The model sees only the current carried-forward values. It cannot see trends, such as a rising SOFA score.
- The weights are based on clinical judgement and have not been checked against data.

## How it was checked
- `python3 check.py` passes.
- `try_cases.py`, run through `run.py`, gives these scores for made-up patients:

| Made-up patient | Score |
|---|---|
| Normal patient at 24 h in the ICU | -3.9 |
| Fever, fast heart rate and fast breathing | -1.9 |
| Septic shock picture | +0.9 |
| Absurd values | capped at +2.8 |
