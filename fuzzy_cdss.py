"""
====================================================================
 Fuzzy Logic-Based Clinical Decision Support System (CDSS)
====================================================================
 A small learning program that estimates a patient's OVERALL HEALTH
 RISK (Low / Medium / High, plus a 0-100 score) from three vital signs
 (Heart Rate, Systolic Blood Pressure, SpO2) using classic Mamdani
 fuzzy inference.

 The four classic fuzzy-system stages are implemented from scratch:
   1. Fuzzification    - convert crisp vital signs into degrees of
                         membership in linguistic terms (Low/Normal/High)
   2. Rule base        - 12 medical reasoning rules in IF...AND...THEN
   3. Inference        - fuzzy AND = min, combine rule consequents
   4. Defuzzification  - fuzzy OR = max aggregation, then centroid
                         method to obtain a crisp 0-100 risk score

 DISCLAIMER
 ----------
 This is a LEARNING EXERCISE and NOT a real diagnostic tool. It must
 NOT be used as medical advice. Real triage requires clinical judgment,
 context, and far more than three vital signs.

 Allowed libraries: numpy (and matplotlib, optionally, for plotting).
 No scikit-fuzzy or other fuzzy-logic libraries are used.
====================================================================
"""

import sys
import numpy as np

# -------------------------------------------------------------------
# matplotlib is OPTIONAL (encouraged). We import it lazily so the core
# fuzzy logic runs even if matplotlib is not installed.
# -------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ===================================================================
# 1. MEMBERSHIP FUNCTIONS
# ===================================================================
def triangular(x, a, b, c):
    """
    Triangular membership function.
    - 0 at x <= a
    - rises linearly to 1 at x == b
    - falls linearly to 0 at x >= c
    """
    if x <= a:
        return 0.0
    elif a < x < b:
        return (x - a) / (b - a)
    elif x == b:
        return 1.0
    elif b < x < c:
        return (c - x) / (c - b)
    else:
        return 0.0


def trapezoidal(x, a, b, c, d):
    """
    Trapezoidal membership function.
    - 0 up to 'a'
    - rises linearly from 'a' to 'b'
    - stays 1 between 'b' and 'c'
    - falls linearly from 'c' to 'd'
    Special cases: a==b gives a left shoulder (open on the left),
                   c==d gives a right shoulder (open on the right).
    """
    # Left shoulder
    if a == b:
        if x <= c:
            return 1.0
        elif c < x < d:
            return (d - x) / (d - c)
        else:
            return 0.0

    # Right shoulder
    elif c == d:
        if x <= a:
            return 0.0
        elif a < x < b:
            return (x - a) / (b - a)
        else:
            return 1.0

    # Normal trapezoid
    else:
        if x <= a:
            return 0.0
        elif a < x < b:
            return (x - a) / (b - a)
        elif b <= x <= c:
            return 1.0
        elif c < x < d:
            return (d - x) / (d - c)
        else:
            return 0.0


# ===================================================================
# 2. LINGUISTIC VARIABLE DEFINITIONS
# ===================================================================
# Each input variable maps a term name -> (function, parameters).
# Boundaries are chosen from common vital-sign reference ranges:

# HEART RATE (bpm):  resting normal ~60-100.
#   - Low    : left shoulder up to 65  (bradycardia region)
#   - Normal : triangle peaking at 80, spanning 60-100
#   - High   : right shoulder from 90  (tachycardia region)
HR_MF = {
    "low":    ("trapezoidal", (0, 0, 50, 65)),
    "normal": ("triangular",  (60, 80, 100)),
    "high":   ("trapezoidal", (90, 110, 200, 200)),
}

# SYSTOLIC BLOOD PRESSURE (mmHg): normal ~<120.
#   - Low    : left shoulder up to 100 (hypotension region)
#   - Normal : triangle peaking at 120, spanning 95-140
#   - High   : right shoulder from 130 (hypertension region)
BP_MF = {
    "low":    ("trapezoidal", (0, 0, 90, 100)),
    "normal": ("triangular",  (95, 120, 140)),
    "high":   ("trapezoidal", (130, 145, 220, 220)),
}

# SPO2 (%): healthy is >=95%, <90% is clinically significant hypoxia.
#   - Low    : left shoulder up to 95  (hypoxia region)
#   - Normal : right shoulder from 94 (fully saturated at >=97)
# NOTE: only 2 terms here (Low/Normal) - the fuzzy model handles this
#       fine because SpO2 deviations are one-directional in practice.
SPO2_MF = {
    "low":    ("trapezoidal", (0, 0, 90, 95)),
    "normal": ("trapezoidal", (94, 97, 100, 100)),
}

# OUTPUT: RISK score (0-100).
#   - Low    : triangle peaking at 25, spanning 0-50
#   - Medium : triangle peaking at 50, spanning 25-75
#   - High   : triangle peaking at 75, spanning 50-100
RISK_MF = {
    "low":    ("triangular", (0, 25, 50)),
    "medium": ("triangular", (25, 50, 75)),
    "high":   ("triangular", (50, 75, 100)),
}

# Names of the three input variables (used for output & reasons).
INPUT_NAMES = {
    "hr":   "Heart Rate",
    "bp":   "Blood Pressure",
    "spo2": "Oxygen saturation (SpO2)",
}


def make_mf(name, params):
    """
    Return a callable membership function from its spec.
    Vectorized so it works with both scalar inputs (fuzzification)
    and numpy arrays (output-set sampling).
    """
    if name == "triangular":
        scalar_fn = lambda x: triangular(x, *params)
    else:
        scalar_fn = lambda x: trapezoidal(x, *params)
    return np.vectorize(scalar_fn)


# ===================================================================
# 3. RULE BASE  (12 rules, all in IF ... AND ... THEN form)
# ===================================================================
# Each rule is a dict:
#   {"ante": {"hr": "normal", "bp": "normal", "spo2": "normal"},
#    "con":  "low"}
# Only the inputs listed in "ante" participate (missing = don't-care).
# The consequent "con" is one of the RISK output terms.

RULES = [
    # ---- Rules that lead to LOW risk ----
    # R1: All vitals normal -> patient looks healthy.
    {"ante": {"hr": "normal", "bp": "normal", "spo2": "normal"}, "con": "low"},
    # R2: Mild bradycardia but otherwise fine -> still low.
    {"ante": {"hr": "low", "bp": "normal", "spo2": "normal"}, "con": "low"},

    # ---- Rules that lead to HIGH risk ----
    # R3: Tachycardia AND hypertension together -> serious stress.
    {"ante": {"hr": "high", "bp": "high"}, "con": "high"},
    # R4: Tachycardia AND low SpO2 -> the heart is working hard to
    #     compensate for poor oxygenation -> high risk.
    {"ante": {"hr": "high", "spo2": "low"}, "con": "high"},
    # R5: Hypertension AND low SpO2 -> dual organ-system concern.
    {"ante": {"bp": "high", "spo2": "low"}, "con": "high"},
    # R6: All three deranged -> definitely high risk.
    {"ante": {"hr": "high", "bp": "high", "spo2": "low"}, "con": "high"},
    # R7: Bradycardia AND hypotension -> classic shock picture.
    {"ante": {"hr": "low", "bp": "low"}, "con": "high"},
    # R8: Bradycardia AND low SpO2 -> possible respiratory depression.
    {"ante": {"hr": "low", "spo2": "low"}, "con": "high"},

    # ---- Rules that lead to MEDIUM risk ----
    # R9:  Isolated tachycardia (normal BP, normal SpO2) -> watch.
    {"ante": {"hr": "high", "bp": "normal", "spo2": "normal"}, "con": "medium"},
    # R10: Isolated hypertension (normal HR, normal SpO2) -> watch.
    {"ante": {"hr": "normal", "bp": "high", "spo2": "normal"}, "con": "medium"},
    # R11: Isolated low SpO2 (normal HR, normal BP) -> needs oxygen review.
    {"ante": {"hr": "normal", "bp": "normal", "spo2": "low"}, "con": "medium"},
    # R12: Mild hypotension with otherwise normal vitals -> observe.
    {"ante": {"hr": "normal", "bp": "low", "spo2": "normal"}, "con": "medium"},
]

# Build a quick lookup of all input variables and their terms.
VARIABLES = {"hr": HR_MF, "bp": BP_MF, "spo2": SPO2_MF}


# ===================================================================
# 4. FUZZIFICATION
# ===================================================================
def fuzzify(variable, value):
    """
    Convert a crisp input value into a dict of membership degrees,
    one per linguistic term of the given variable.
    """
    mfs = VARIABLES[variable]
    result = {}
    for term, (fn_name, params) in mfs.items():
        fn = make_mf(fn_name, params)
        result[term] = fn(value)
    return result


def fuzzify_patient(hr, bp, spo2):
    """Fuzzify all three vital signs of a patient."""
    return {
        "hr":   fuzzify("hr", hr),
        "bp":   fuzzify("bp", bp),
        "spo2": fuzzify("spo2", spo2),
    }


# ===================================================================
# 5. INFERENCE + AGGREGATION (Mamdani style)
# ===================================================================
RISK_X = np.linspace(0, 100, 1001)  # crisp domain for the output score

# Pre-build the callable output membership functions once.
RISK_MF_CALLABLES = {
    term: make_mf(fn_name, params) for term, (fn_name, params) in RISK_MF.items()
}


def infer(fuzzy_inputs):
    """
    Mamdani inference:
      - antecedent of each rule = fuzzy AND  = min of input memberships
      - output of each rule      = the consequent's membership function
                                   CLIPPED at the antecedent strength
      - aggregation across rules = fuzzy OR   = max of clipped sets
    Returns a 1-D numpy array: aggregated risk membership over RISK_X.
    """
    aggregated = np.zeros_like(RISK_X)

    for rule in RULES:
        # Antecedent strength: min over all terms mentioned in the rule.
        strength = 1.0
        for var, term in rule["ante"].items():
            strength = min(strength, fuzzy_inputs[var][term])
        if strength <= 0.0:
            continue  # rule does not fire

        # Consequent output set: clip the output MF at 'strength'.
        out_mf = RISK_MF_CALLABLES[rule["con"]]
        rule_output = np.minimum(out_mf(RISK_X), strength)

        # Aggregate with fuzzy OR (max) into the combined output set.
        aggregated = np.maximum(aggregated, rule_output)

    return aggregated


# ===================================================================
# 6. DEFUZZIFICATION  (centroid method)
# ===================================================================
def defuzzify(aggregated):
    """
    Centroid method: crisp score = weighted mean of the domain,
    where the weights are the aggregated membership degrees.
        score = sum(x * mu(x)) / sum(mu(x))
    """
    total_mass = np.sum(aggregated)
    if total_mass <= 1e-12:
        # No rule fired at all - fall back to a neutral 50.
        return 50.0
    return float(np.sum(RISK_X * aggregated) / total_mass)


# ===================================================================
# 7. RISK CLASSIFICATION
# ===================================================================
def classify(score):
    """Map a crisp 0-100 score to Low / Medium / High."""
    if score < 34:
        return "LOW"
    elif score <= 66:
        return "MEDIUM"
    else:
        return "HIGH"


# ===================================================================
# 8. HUMAN-READABLE REASONS
# ===================================================================
def build_reasons(fuzzy_inputs, hr, bp, spo2):
    """
    Generate short plain-language reasons by checking which
    abnormal linguistic terms have a membership degree >= 0.5
    (i.e. the vital sign is 'fairly clearly' abnormal).
    """
    reasons = []

    if fuzzy_inputs["hr"]["high"] >= 0.5:
        reasons.append(f"Heart rate is high ({hr:.0f} bpm).")
    if fuzzy_inputs["hr"]["low"] >= 0.5:
        reasons.append(f"Heart rate is low ({hr:.0f} bpm).")
    if fuzzy_inputs["bp"]["high"] >= 0.5:
        reasons.append(f"Blood pressure is high ({bp:.0f} mmHg).")
    if fuzzy_inputs["bp"]["low"] >= 0.5:
        reasons.append(f"Blood pressure is low ({bp:.0f} mmHg).")
    if fuzzy_inputs["spo2"]["low"] >= 0.5:
        reasons.append(f"Oxygen saturation is low ({spo2:.0f}%).")

    if not reasons:
        reasons.append("All vital signs appear within normal ranges.")

    return reasons


# ===================================================================
# 9. END-TO-END PATIENT EVALUATION
# ===================================================================
def evaluate_patient(hr, bp, spo2, verbose=True):
    """
    Run the full fuzzy pipeline for one patient:
    fuzzify -> infer -> aggregate -> defuzzify -> classify.
    Returns (score, risk_class, reasons, aggregated, fuzzy_inputs).
    """
    fuzzy_inputs = fuzzify_patient(hr, bp, spo2)
    aggregated = infer(fuzzy_inputs)
    score = defuzzify(aggregated)
    risk_class = classify(score)
    reasons = build_reasons(fuzzy_inputs, hr, bp, spo2)

    if verbose:
        print("=" * 55)
        print(f"Inputs      : HR={hr} bpm | BP={bp} mmHg | SpO2={spo2}%")
        print(f"Fuzzy score : {score:.1f} / 100")
        print(f"Risk class  : {risk_class}")
        print("Reasons:")
        for r in reasons:
            print(f"  - {r}")
        print("=" * 55)

    return score, risk_class, reasons, aggregated, fuzzy_inputs


# ===================================================================
# 10. PLOTTING  (matplotlib, optional)
# ===================================================================
def plot_membership_functions():
    """Plot all input + output membership functions and save to PNG."""
    if not HAS_MPL:
        print("[plot] matplotlib not installed - skipping plots.")
        return

    domains = {
        "hr":   (0, 200, "Heart Rate (bpm)"),
        "bp":   (0, 220, "Systolic BP (mmHg)"),
        "spo2": (80, 100, "SpO2 (%)"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    flat_axes = axes.flatten()

    # Input variable membership functions
    for idx, (var, (lo, hi, label)) in enumerate(domains.items()):
        ax = flat_axes[idx]
        xs = np.linspace(lo, hi, 500)
        for term, (fn_name, params) in VARIABLES[var].items():
            fn = make_mf(fn_name, params)
            ax.plot(xs, [fn(x) for x in xs], label=term.capitalize())
        ax.set_title(f"{INPUT_NAMES[var]} - Membership Functions")
        ax.set_xlabel(label)
        ax.set_ylabel("Membership degree")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()

    # Output (Risk) membership functions
    ax = flat_axes[3]
    xs = np.linspace(0, 100, 500)
    for term, fn in RISK_MF_CALLABLES.items():
        ax.plot(xs, [fn(x) for x in xs], label=term.capitalize(), linewidth=2)
    ax.set_title("Risk Output - Membership Functions")
    ax.set_xlabel("Risk score (0-100)")
    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig("membership_functions.png", dpi=120)
    print("[plot] Saved membership_functions.png")


def plot_output_set(aggregated, score, filename="risk_output_set.png"):
    """Plot the aggregated output fuzzy set + centroid."""
    if not HAS_MPL:
        return
    plt.figure(figsize=(8, 5))
    plt.plot(RISK_X, aggregated, linewidth=2, label="Aggregated risk set")
    plt.axvline(score, color="red", linestyle="--",
                label=f"Centroid = {score:.1f}")
    plt.title("Aggregated Output Fuzzy Set & Defuzzified Centroid")
    plt.xlabel("Risk score (0-100)")
    plt.ylabel("Membership degree")
    plt.ylim(-0.05, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    print(f"[plot] Saved {filename}")


# ===================================================================
# 11. TEST CASES
# ===================================================================
TEST_CASES = [
    # (hr, bp, spo2, expected_class, description)
    (75,  120, 98, "LOW",    "Clearly healthy: all vitals normal."),
    (150, 185, 82, "HIGH",   "Clearly high-risk: tachycardia + HTN + hypoxia."),
    (95,  135, 95, "MEDIUM", "Borderline: mildly elevated HR and BP."),
    (45,  85,  96, "HIGH",   "Shock picture: bradycardia + hypotension."),
    (110, 122, 97, "MEDIUM", "Isolated mild tachycardia."),
    (76,  121, 90, "MEDIUM", "Isolated low SpO2 (hypoxia)."),
]


def run_test_cases():
    """Evaluate all built-in test patients."""
    print("\n==================== TEST CASES ====================")
    print("(HR bpm | BP mmHg | SpO2 % -> Score / Class)\n")
    all_pass = True
    for hr, bp, spo2, expected, desc in TEST_CASES:
        score, risk_class, _, _, _ = evaluate_patient(hr, bp, spo2, verbose=False)
        status = "PASS" if risk_class == expected else "FAIL"
        if risk_class != expected:
            all_pass = False
        print(f"[{status}] HR={hr:>3} BP={bp:>3} SpO2={spo2:>3} "
              f"-> Score={score:5.1f} | {risk_class:<6} | expected {expected:<6} | {desc}")
    print("\nAll test cases:", "PASSED" if all_pass else "SOME FAILED")


# ===================================================================
# 12. MAIN
# ===================================================================
def main():
    # Optionally generate the membership-function plots.
    if "--plot" in sys.argv:
        plot_membership_functions()

    # Test mode: evaluate the built-in cases and exit.
    if "--test" in sys.argv:
        run_test_cases()
        return

    # Default: interactive console mode.
    print("=" * 55)
    print(" Fuzzy Logic Clinical Decision Support System")
    print(" (Learning exercise - NOT real medical advice)")
    print("=" * 55)

    hr = float(input("\nEnter Heart Rate (bpm): "))
    bp = float(input("Enter Systolic Blood Pressure (mmHg): "))
    spo2 = float(input("Enter SpO2 (%): "))

    score, risk_class, reasons, aggregated, _ = evaluate_patient(hr, bp, spo2)

    # Pretty result banner
    print("\n" + "=" * 55)
    print(f"   Patient Risk: {risk_class} ({score:.0f}%)")
    print("=" * 55)
    print("Reasons:")
    for r in reasons:
        print(f"   - {r}")
    print("=" * 55)

    # Optionally visualize the aggregated output set.
    if "--plot" in sys.argv:
        plot_output_set(aggregated, score)


if __name__ == "__main__":
    main()

