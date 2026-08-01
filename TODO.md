# Project TODO — Fuzzy Logic-Based Clinical Decision Support System

## Phase 1 — Complete the fuzzy engine in `fuzzy_cdss.py`
- [x] Output membership functions for Risk (Low / Medium / High on 0–100)
- [x] Rule base (12 fuzzy rules in IF...AND...THEN form)
- [x] Mamdani inference (fuzzy AND = min, clip output terms)
- [x] Aggregation (fuzzy OR = max across rules)
- [x] Centroid defuzzification (0–100 risk score)
- [x] Risk classification (Low / Medium / High)
- [x] Reasons generation for abnormal vital signs
- [x] Test mode (`--test`) with ≥5 built-in test cases
- [x] Interactive input mode (default)

## Phase 2 — matplotlib graphs
- [x] Plot input membership functions (HR, BP, SpO2, Risk)
- [x] Plot aggregated output fuzzy set with centroid marked

## Phase 3 — Deliverables
- [x] `README.md` (membership boundaries, rule reasoning, 5 test outputs)
- [x] Run program, verify healthy ≈ Low and extreme vitals ≈ High

## Phase 4 — Web Frontend (no extra dependencies)
- [x] `web_server.py` — stdlib http.server serving static UI + JSON API
- [x] `static/index.html` — sliders, live membership bars, result gauge
- [x] `static/style.css` — clinical-style UI theme
- [x] `static/app.js` — input sync, live fuzzy bars, API calls, result rendering
- [x] `test_server.py` — smoke test of all endpoints (PASSED)
- [x] Update README with frontend run instructions

## All phases complete ✅

