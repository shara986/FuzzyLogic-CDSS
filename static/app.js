// ============================================================
// Fuzzy Logic CDSS - Frontend logic
// - Syncs sliders with numeric inputs
// - Renders live membership-degree bars for each vital sign
// - Calls POST /api/evaluate and displays risk result
// ============================================================

const VITALS = [
  { key: "hr",   sliderId: "hr",   numId: "hr-num",   barsId: "hr-bars" },
  { key: "bp",   sliderId: "bp",   numId: "bp-num",   barsId: "bp-bars" },
  { key: "spo2", sliderId: "spo2", numId: "spo2-num", barsId: "spo2-bars" },
];

const RISK_COLORS = { LOW: "#16a34a", MEDIUM: "#d97706", HIGH: "#dc2626" };

// Holds the fuzzy variable schema fetched from the server.
let membershipSchema = null;

// ------------------------------------------------------------
// Live membership bars
// ------------------------------------------------------------

/**
 * Compute a fuzzy membership value client-side for display.
 * Re-implements the triangular/trapezoidal shapes so the UI can
 * show live bars before the user presses "Evaluate".
 */
function computeMembership(value, shape, params) {
  if (shape === "triangular") {
    const [a, b, c] = params;
    if (value <= a || value >= c) return 0;
    if (value === b) return 1;
    if (a < value && value < b) return (value - a) / (b - a);
    return (c - value) / (c - b);
  }
  // trapezoidal (including left/right shoulders via a==b or c==d)
  const [a, b, c, d] = params;
  if (a === b) {
    // left shoulder
    if (value <= c) return 1;
    if (value < d) return (d - value) / (d - c);
    return 0;
  }
  if (c === d) {
    // right shoulder
    if (value <= a) return 0;
    if (value < b) return (value - a) / (b - a);
    return 1;
  }
  if (value <= a || value >= d) return 0;
  if (value >= b && value <= c) return 1;
  if (a < value && value < b) return (value - a) / (b - a);
  return (d - value) / (d - c);
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function renderBars(vital, value) {
  const container = document.getElementById(vital.barsId);
  if (!container || !membershipSchema) return;

  const schema = membershipSchema[vital.key];
  if (!schema) return;

  container.innerHTML = "";
  for (const [term, def] of Object.entries(schema.terms)) {
    const degree = clamp(computeMembership(value, def.shape, def.params), 0, 1);
    const pct = Math.round(degree * 100);

    const row = document.createElement("div");
    row.className = "bar-row";

    const label = document.createElement("span");
    label.className = "bar-label";
    label.textContent = term.charAt(0).toUpperCase() + term.slice(1);

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = pct + "%";
    fill.style.background =
      term === "low" ? RISK_COLORS.LOW
      : term === "high" ? RISK_COLORS.HIGH
      : "#2563eb";

    const pctSpan = document.createElement("span");
    pctSpan.className = "bar-pct";
    pctSpan.textContent = pct + "%";

    track.appendChild(fill);
    row.appendChild(label);
    row.appendChild(track);
    row.appendChild(pctSpan);
    container.appendChild(row);
  }
}

// ------------------------------------------------------------
// Sync slider <-> number input
// ------------------------------------------------------------
function syncSliderToNum(vital) {
  const slider = document.getElementById(vital.sliderId);
  const num = document.getElementById(vital.numId);
  if (!slider || !num) return;

  const value = parseFloat(slider.value);
  num.value = value;
  renderBars(vital, value);
}

function syncNumToSlider(vital) {
  const slider = document.getElementById(vital.sliderId);
  const num = document.getElementById(vital.numId);
  if (!slider || !num) return;

  let value = parseFloat(num.value);
  if (isNaN(value)) value = parseFloat(slider.value);

  const min = parseFloat(slider.min);
  const max = parseFloat(slider.max);
  value = clamp(value, min, max);
  num.value = value;
  slider.value = value;
  renderBars(vital, value);
}

function wireInputs() {
  for (const vital of VITALS) {
    const slider = document.getElementById(vital.sliderId);
    const num = document.getElementById(vital.numId);
    if (!slider || !num) continue;

    slider.addEventListener("input", () => syncSliderToNum(vital));
    num.addEventListener("input", () => syncNumToSlider(vital));
  }
}

// ------------------------------------------------------------
// Result rendering
// ------------------------------------------------------------
function showResult(data) {
  document.getElementById("placeholder").classList.add("hidden");

  const result = document.getElementById("result");
  result.classList.remove("hidden");

  // Risk badge
  const badge = document.getElementById("risk-badge");
  badge.textContent = data.risk_class;
  badge.className = "risk-badge " + data.risk_class;
  badge.classList.remove("hidden");

  // Score value + gauge
  const score = clamp(data.score, 0, 100);
  document.getElementById("score-value").textContent = score.toFixed(0) + "%";
  document.getElementById("gauge-fill").style.left =
    (score / 100) * 100 + "%";

  // Reasons
  const list = document.getElementById("reasons-list");
  list.innerHTML = "";
  data.reasons.forEach((reason) => {
    const li = document.createElement("li");
    li.textContent = reason;
    list.appendChild(li);
  });
}

// ------------------------------------------------------------
// Evaluate via API
// ------------------------------------------------------------
async function evaluate() {
  const btn = document.getElementById("evaluate-btn");
  btn.disabled = true;
  btn.textContent = "Evaluating…";

  const payload = {};
  for (const vital of VITALS) {
    payload[vital.key] = parseFloat(document.getElementById(vital.numId).value);
  }

  try {
    const res = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Evaluation failed.");
      return;
    }
    showResult(data);
  } catch (err) {
    alert("Network error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Evaluate Risk";
  }
}

// ------------------------------------------------------------
// Init
// ------------------------------------------------------------
async function init() {
  wireInputs();

  try {
    const res = await fetch("/api/memberships");
    const data = await res.json();
    membershipSchema = data.variables;
    // Initial bars
    for (const vital of VITALS) {
      const value = parseFloat(document.getElementById(vital.numId).value);
      renderBars(vital, value);
    }
  } catch (err) {
    console.warn("Could not load membership schema:", err);
  }

  document.getElementById("evaluate-btn").addEventListener("click", evaluate);
  // Allow Enter key in number inputs to evaluate.
  for (const vital of VITALS) {
    document.getElementById(vital.numId).addEventListener("keydown", (e) => {
      if (e.key === "Enter") evaluate();
    });
  }
}

document.addEventListener("DOMContentLoaded", init);

