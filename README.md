# Fuzzy Logic-Based Clinical Decision Support System (CDSS)

A small **learning** program that estimates a patient's overall health risk
(**Low / Medium / High**, plus a **0–100 score**) from three vital signs —
Heart Rate, Systolic Blood Pressure, and SpO₂ — using a **classic Mamdani
fuzzy inference** system implemented entirely from scratch.

> ⚠️ **DISCLAIMER**: This is a learning exercise, **not** a real diagnostic
> tool. It must not be used as medical advice. Real triage requires clinical
> judgment, context, and far more than three vital signs.

## How to run

```bash
# Interactive mode (default)
python fuzzy_cdss.py

# Run the built-in test cases (6 patients)
python fuzzy_cdss.py --test

# Generate membership-function plots + aggregated output plot (PNG)
python fuzzy_cdss.py --plot

# Web frontend (no extra dependencies - Python stdlib http.server)
python web_server.py
# then open http://localhost:8000 in your browser
```

**Dependencies:** `numpy` (required), `matplotlib` (optional, only for plots).
The web frontend uses only Python's standard library.

---

## Web frontend

A small browser UI is included. It lets you adjust Heart Rate, Systolic BP,
and SpO₂ with sliders, watch the **live membership degrees** for each
linguistic term, and click **Evaluate Risk** to get the risk score, class,
and plain-language reasons.

```
web_server.py          # stdlib HTTP server + JSON API (/api/evaluate)
static/index.html      # page layout
static/style.css       # clinical-style theme
static/app.js          # slider sync, live fuzzy bars, result rendering
test_server.py         # smoke test for all server endpoints
```

Run `python test_server.py` to verify the server and API (it starts the
server in a thread, exercises every endpoint, and shuts down).

---

## Why these membership boundaries?

All boundaries come from common vital-sign reference ranges (e.g., resting
adult norms: HR 60–100 bpm, systolic BP < 120 mmHg, SpO₂ ≥ 95%):

| Variable | Term | Shape | Boundaries | Reasoning |
|---|---|---|---|---|
| **Heart Rate (bpm)** | Low | Left shoulder | 0–50–65 | Bradycardia region |
| | Normal | Triangle | 60–80–100 | Resting normal range, peak at 80 |
| | High | Right shoulder | 90–110–200 | Tachycardia region |
| **Systolic BP (mmHg)** | Low | Left shoulder | 0–90–100 | Hypotension region |
| | Normal | Triangle | 95–120–140 | Normal range, peak at 120 |
| | High | Right shoulder | 130–145–220 | Hypertension region |
| **SpO₂ (%)** | Low | Left shoulder | 0–90–95 | Hypoxia (<90% is significant) |
| | Normal | Right shoulder | 94–97–100 | Fully saturated at ≥97 |
| **Risk (output, 0–100)** | Low | Triangle | 0–25–50 | Centered near low risk |
| | Medium | Triangle | 25–50–75 | Centered at 50 |
| | High | Triangle | 50–75–100 | Centered near high risk |

Triangular/trapezoidal shapes are used because they are simple, interpretable,
and the standard choice for a classic Mamdani system. Adjacent terms overlap
so that a value like BP = 141 can be *mostly* "high" and *a little* "normal" —
exactly the graded behavior that hard thresholds lack.

## Rule base (12 rules)

All rules follow `IF ... AND ... THEN` form. The fuzzy **AND** is the
`min` of the antecedent memberships; only the inputs listed in a rule
participate (the rest are "don't care").

| # | Rule | Consequent risk |
|---|---|---|
| R1 | HR is **normal** AND BP is **normal** AND SpO₂ is **normal** | **Low** |
| R2 | HR is **low** AND BP is **normal** AND SpO₂ is **normal** | **Low** |
| R3 | HR is **high** AND BP is **high** | **High** |
| R4 | HR is **high** AND SpO₂ is **low** | **High** |
| R5 | BP is **high** AND SpO₂ is **low** | **High** |
| R6 | HR is **high** AND BP is **high** AND SpO₂ is **low** | **High** |
| R7 | HR is **low** AND BP is **low** | **High** |
| R8 | HR is **low** AND SpO₂ is **low** | **High** |
| R9 | HR is **high** AND BP is **normal** AND SpO₂ is **normal** | **Medium** |
| R10 | HR is **normal** AND BP is **high** AND SpO₂ is **normal** | **Medium** |
| R11 | HR is **normal** AND BP is **normal** AND SpO₂ is **low** | **Medium** |
| R12 | HR is **normal** AND BP is **low** AND SpO₂ is **normal** | **Medium** |

### Reasoning behind the rules

- **R1/R2** — all normal (or a lone mild bradycardia) ⇒ patient appears stable.
- **R3–R6** — any *combination* of tachycardia, hypertension, or hypoxia
  stresses multiple systems simultaneously ⇒ **High** risk. R6 (all three
  deranged) is the clearest emergency picture.
- **R7/R8** — bradycardia with hypotension is a classic **shock** pattern;
  bradycardia with low SpO₂ suggests respiratory depression ⇒ **High**.
- **R9–R12** — a *single isolated* abnormal vital sign (tachycardia, high BP,
  low SpO₂, or mild hypotension) is concerning but not immediately critical
  ⇒ **Medium** risk and worth monitoring.

## Inference & defuzzification

1. **Fuzzification** — each crisp vital sign is converted to membership
   degrees in its linguistic terms.
2. **Rule evaluation (Mamdani)** — each rule's antecedent strength is the
   `min` of its input memberships (fuzzy AND). The consequent output
   membership function is **clipped** at that strength.
3. **Aggregation** — all clipped rule outputs are combined with the fuzzy OR
   (`max`) into one aggregated risk fuzzy set.
4. **Defuzzification** — the aggregated set is collapsed to a crisp score by
   the **centroid** method:

   ```
   score = Σ(x · μ(x)) / Σ(μ(x))
   ```

   The score is then mapped: **0–33 → Low, 34–66 → Medium, 67–100 → High**.

## Test cases

```
(HR bpm | BP mmHg | SpO2 % -> Score / Class)

[PASS] HR= 75 BP=120 SpO2= 98 -> Score= 25.0 | LOW    | Clearly healthy: all vitals normal.
[PASS] HR=150 BP=185 SpO2= 82 -> Score= 75.0 | HIGH   | Clearly high-risk: tachycardia + HTN + hypoxia.
[PASS] HR= 95 BP=135 SpO2= 95 -> Score= 50.0 | MEDIUM | Borderline: mildly elevated HR and BP.
[PASS] HR= 45 BP= 85 SpO2= 96 -> Score= 75.0 | HIGH   | Shock picture: bradycardia + hypotension.
[PASS] HR=110 BP=122 SpO2= 97 -> Score= 50.0 | MEDIUM | Isolated mild tachycardia.
[PASS] HR= 76 BP=121 SpO2= 90 -> Score= 50.0 | MEDIUM | Isolated low SpO2 (hypoxia).

All test cases: PASSED
```

A "clearly healthy" patient (75 / 120 / 98) scores **25 → Low**, while a
"clearly high-risk" patient (150 / 185 / 82) scores **75 → High**, confirming
the system behaves sensibly at both extremes.

