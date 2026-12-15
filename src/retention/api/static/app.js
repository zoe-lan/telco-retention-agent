// Retention Analyst web UI. Vanilla JS, no build step.
const $ = (sel) => document.querySelector(sel);
const fmt = {
  int: (v) => Math.round(v).toLocaleString("en-US"),
  money: (v) => (v < 0 ? "-$" : "$") + Math.round(Math.abs(v)).toLocaleString("en-US"),
  moneyK: (v) => {
    const a = Math.abs(v), s = v < 0 ? "-$" : "$";
    return a >= 1000 ? s + +(a / 1000).toFixed(a >= 10000 ? 0 : 1) + "K" : s + Math.round(a);
  },
  pct: (v, d = 1) => (v == null ? "n/a" : v.toFixed(d) + "%"),
};

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail ? (typeof data.detail === "string" ? data.detail : "Invalid input") : res.statusText);
  return data;
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal, safe markdown: escape first, then paragraphs, bullet lists, **bold**, *italic*, `code`.
function md(text) {
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*]+)\*/g, "$1<i>$2</i>")
    .replace(/_(\(.+?\))_/g, "<i>$1</i>").replace(/`([^`]+)`/g, "<code>$1</code>");
  const out = [];
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const item = line.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)/);
    if (item) { (list ||= []).push(`<li>${inline(item[1])}</li>`); continue; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${inline(line.replace(/^#+\s*/, ""))}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("");
}

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((b) => { b.classList.toggle("active", b === btn); b.setAttribute("aria-selected", b === btn); });
  document.querySelectorAll(".panel").forEach((p) => (p.hidden = p.id !== "tab-" + btn.dataset.tab));
  if (btn.dataset.tab === "sim") runSim();
}));

// ------------------------------------------------------------------ overview + meta
async function loadOverview() {
  const o = await api("/api/overview");
  $("#k-customers").textContent = fmt.int(o.customers);
  $("#n-customers").textContent = fmt.int(o.customers);
  $("#k-churn").textContent = fmt.pct(o.expected_churn_rate_pct);
  $("#k-high").textContent = fmt.int(o.risk_tiers.high);
  $("#k-var").textContent = fmt.moneyK(o.expected_value_at_risk_12m);
}

let META = null;
async function loadMeta() {
  META = await api("/api/meta");
  if (!META.agent_enabled) {
    const n = $("#agent-off");
    n.hidden = false;
    n.textContent = "The AI analyst is turned off in this deployment (no API key configured). The simulator, segments and model tabs still work.";
    $("#ask-btn").disabled = true;
  }
  const sel = $("#seg-by");
  for (const [k, label] of Object.entries(META.segment_options)) sel.add(new Option(label[0].toUpperCase() + label.slice(1), k));
  sel.value = "Contract";
  sel.addEventListener("change", loadSegments);
}

// ------------------------------------------------------------------ chat
const history = [];
function addMsg(cls, html) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerHTML = html;
  $("#chat").appendChild(div);
  $("#chat").scrollTop = $("#chat").scrollHeight;
  return div;
}

function workHtml(res) {
  if (!res.steps.length) return "";
  const items = res.steps.map((s) => `<li><code>${esc(s.tool)}</code> ${Object.keys(s.input).length ? `<code>${esc(JSON.stringify(s.input))}</code>` : ""}${s.is_error ? " <i>(error: " + esc(s.preview) + ")</i>" : ""}</li>`).join("");
  return `<details class="work"><summary>Show work: ${res.steps.length} tool call${res.steps.length > 1 ? "s" : ""}</summary><ol>${items}</ol></details>`;
}

async function ask(question) {
  question = question.trim();
  if (!question || $("#ask-btn").disabled) return;
  addMsg("user", esc(question));
  $("#q").value = "";
  $("#ask-btn").disabled = true;
  const pending = addMsg("bot", '<span class="typing">Analyzing…</span>');
  try {
    const res = await api("/api/agent/chat", { question, history: history.slice(-12) });
    pending.innerHTML = md(res.answer) + workHtml(res) +
      `<div class="meta">${res.latency_s}s · ${res.llm_calls} model call${res.llm_calls > 1 ? "s" : ""} · ~$${res.est_cost_usd.toFixed(4)}</div>`;
    history.push({ role: "user", content: question }, { role: "assistant", content: res.answer });
  } catch (e) {
    pending.className = "msg error";
    pending.textContent = e.message;
  } finally {
    $("#ask-btn").disabled = !META?.agent_enabled;
    $("#chat").scrollTop = $("#chat").scrollHeight;
  }
}
$("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask($("#q").value); });
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => ask(c.textContent)));

// ------------------------------------------------------------------ simulator
function simParams() {
  const f = new FormData($("#sim-form"));
  const v = (k) => f.get(k) || null;
  const budget = parseFloat(f.get("budget"));
  return {
    contract: v("contract"), risk_tier: v("risk_tier"), internet_service: v("internet_service"),
    only_positive_value: f.get("only_positive_value") === "on",
    discount_pct: +f.get("discount_pct") / 100, offer_months: +f.get("offer_months"),
    save_rate: +f.get("save_rate") / 100, contact_cost: +f.get("contact_cost") || 0,
    budget: budget > 0 ? budget : null,
  };
}

function tile(label, value) {
  return `<div class="result"><div class="kpi-label">${label}</div><div class="kpi-value">${value}</div></div>`;
}

let simTimer = null;
async function runSim() {
  const p = simParams();
  $("#o-discount").textContent = Math.round(p.discount_pct * 100) + "%";
  $("#o-months").textContent = p.offer_months;
  $("#o-save").textContent = Math.round(p.save_rate * 100) + "%";
  try {
    const [r, c] = await Promise.all([
      api("/api/campaign/simulate", p),
      api("/api/campaign/profit-curve", { discount_pct: p.discount_pct, offer_months: p.offer_months, save_rate: p.save_rate, contact_cost: p.contact_cost }),
    ]);
    if (!r.customers_targeted) {
      $("#sim-result").innerHTML = tile("Customers targeted", "0");
      $("#sim-note").textContent = r.note || "No customers match.";
    } else {
      $("#sim-result").innerHTML = [
        tile("Customers targeted", fmt.int(r.customers_targeted)),
        tile("Expected customers saved", r.expected_customers_saved.toFixed(1)),
        tile("Expected cost", fmt.money(r.expected_cost)),
        tile("Expected net value", fmt.money(r.expected_net_value)),
        tile("Return on spend", r.roi_pct == null ? "n/a" : fmt.pct(r.roi_pct, 0)),
        tile("Break-even save rate", r.break_even_save_rate_pct == null ? "n/a" : fmt.pct(r.break_even_save_rate_pct)),
      ].join("");
      const be = r.break_even_save_rate_pct;
      $("#sim-note").textContent = be == null ? "" :
        `This campaign pays off if the offer keeps at least ${be.toFixed(1)}% of the customers who would otherwise leave. ` +
        `You assumed ${Math.round(p.save_rate * 100)}%. A randomized pilot with a no-offer holdout group is how to find the real number.`;
    }
    drawCurve($("#curve"), c.points);
  } catch (e) {
    $("#sim-note").textContent = e.message;
  }
}
$("#sim-form").addEventListener("input", () => { clearTimeout(simTimer); simTimer = setTimeout(runSim, 150); });

// Profit curve: one series, a dashed break-even reference line, peak labelled, crosshair + tooltip.
function niceStep(range) {
  const raw = range / 5, mag = 10 ** Math.floor(Math.log10(raw)), n = raw / mag;
  return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
}

function drawCurve(el, pts) {
  const W = 640, H = 260, m = { l: 58, r: 74, t: 18, b: 38 };
  const ys = pts.map((p) => p.net_value);
  let lo = Math.min(0, ...ys), hi = Math.max(0, ...ys);
  const step = niceStep(hi - lo || 1);
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
  const x = (v) => m.l + (v / 100) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
  const peak = pts.reduce((a, b) => (b.net_value > a.net_value ? b : a), pts[0]);
  let g = "";
  for (let v = lo; v <= hi + 1e-9; v += step) {
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)" stroke-width="1"/>` +
         `<text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="var(--text-2)">${fmt.moneyK(v)}</text>`;
  }
  for (let v = 0; v <= 100; v += 20) {
    g += `<text x="${x(v)}" y="${H - m.b + 18}" text-anchor="middle" font-size="11" fill="var(--text-2)">${v}%</text>`;
  }
  g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="var(--text-2)">Customers contacted, highest risk first</text>`;
  g += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}" stroke="var(--text-2)" stroke-width="1.5" stroke-dasharray="6 4"/>` +
       `<text x="${W - m.r + 6}" y="${y(0) + 4}" font-size="11" fill="var(--text-2)">Break-even</text>`;
  const d = pts.map((p, i) => `${i ? "L" : "M"}${x(p.pct_contacted).toFixed(1)},${y(p.net_value).toFixed(1)}`).join("");
  g += `<path d="${d}" fill="none" stroke="var(--series-1)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  const px = x(peak.pct_contacted), py = y(peak.net_value);
  const anchor = peak.pct_contacted > 60 ? "end" : "start", dx = anchor === "end" ? -10 : 10;
  g += `<circle cx="${px}" cy="${py}" r="4.5" fill="var(--series-1)" stroke="var(--surface)" stroke-width="2"/>` +
       `<text x="${px + dx}" y="${Math.max(py - 8, 12)}" text-anchor="${anchor}" font-size="12" fill="var(--text)">Best: contact ${Math.round(peak.pct_contacted)}% → ${fmt.moneyK(peak.net_value)}</text>`;
  g += `<line id="xh" y1="${m.t}" y2="${H - m.b}" stroke="var(--text-2)" stroke-width="1" visibility="hidden"/>` +
       `<circle id="xd" r="4.5" fill="var(--series-1)" stroke="var(--surface)" stroke-width="2" visibility="hidden"/>` +
       `<rect id="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Net value by share of customers contacted. Peak ${fmt.money(peak.net_value)} at ${Math.round(peak.pct_contacted)}%.">${g}</svg>`;

  const svg = el.querySelector("svg"), tip = $("#tooltip"), xh = svg.querySelector("#xh"), xd = svg.querySelector("#xd");
  const hit = svg.querySelector("#hit");
  hit.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect();
    const vx = ((ev.clientX - r.left) / r.width) * W;
    const pct = Math.max(0, Math.min(100, ((vx - m.l) / (W - m.l - m.r)) * 100));
    const p = pts.reduce((a, b) => (Math.abs(b.pct_contacted - pct) < Math.abs(a.pct_contacted - pct) ? b : a));
    xh.setAttribute("x1", x(p.pct_contacted)); xh.setAttribute("x2", x(p.pct_contacted)); xh.setAttribute("visibility", "visible");
    xd.setAttribute("cx", x(p.pct_contacted)); xd.setAttribute("cy", y(p.net_value)); xd.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.innerHTML = `Contact <b>${Math.round(p.pct_contacted)}%</b> (${fmt.int(p.customers)} customers)<br>Net value <b>${fmt.money(p.net_value)}</b>`;
    tip.style.left = ev.clientX + 14 + "px"; tip.style.top = ev.clientY - 10 + "px";
  });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; xh.setAttribute("visibility", "hidden"); xd.setAttribute("visibility", "hidden"); });

  const rows = pts.filter((p) => Math.round(p.pct_contacted) % 10 === 0)
    .map((p) => `<tr><td class="num">${Math.round(p.pct_contacted)}%</td><td class="num">${fmt.int(p.customers)}</td><td class="num">${fmt.money(p.net_value)}</td></tr>`).join("");
  $("#curve-table").innerHTML = `<table><thead><tr><th class="num">Contacted</th><th class="num">Customers</th><th class="num">Net value</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ------------------------------------------------------------------ segments
async function loadSegments() {
  const s = await api("/api/segments/" + encodeURIComponent($("#seg-by").value));
  const max = Math.max(...s.segments.map((r) => r.avg_churn_probability_pct));
  const rows = s.segments.map((r) => `<tr><td>${esc(r.segment)}</td><td class="num">${fmt.int(r.customers)}</td>
    <td><div class="bar-cell"><div class="bar" style="width:${(120 * r.avg_churn_probability_pct) / max}px"></div>${fmt.pct(r.avg_churn_probability_pct)}</div></td>
    <td class="num">${fmt.int(r.high_risk_customers)}</td><td class="num">${fmt.money(r.expected_value_at_risk_12m)}</td></tr>`).join("");
  $("#seg-table").innerHTML = `<table><thead><tr><th>${esc(s.label[0].toUpperCase() + s.label.slice(1))}</th><th class="num">Customers</th>
    <th>Avg. churn probability</th><th class="num">High risk</th><th class="num">12-month value at risk</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="hint">Overall average churn probability: ${fmt.pct(s.overall_avg_churn_probability_pct)}.</p>`;
}

// ------------------------------------------------------------------ model card
async function loadModel() {
  const c = await api("/api/model-card");
  $("#model-card").innerHTML = `<div class="card-grid">
      ${tile("Model", esc(c.model))}${tile("ROC AUC (held-out)", c.roc_auc.toFixed(3))}
      ${tile("Top-decile lift", c.top_decile_lift.toFixed(2) + "×")}${tile("Calibration error", (100 * c.expected_calibration_error).toFixed(1) + " pts")}
    </div>
    <div class="model-text">
      <p><b>Why this model:</b> ${esc(c.why_this_model)}</p>
      <p><b>Is it worth it?</b> Targeting with the model is worth ${fmt.money(c.policy_net_value_test)} on held-out customers, versus
        ${fmt.money(c.rule_of_thumb_net_value_test)} for a hand-written rule of thumb (difference, 95% interval: ${fmt.money(c.model_minus_rule_ci95[0])} to ${fmt.money(c.model_minus_rule_ci95[1])}).
        Offering everyone the discount would lose ${fmt.money(-c.contact_everyone_net_value_test)}.</p>
      <p><b>Not used as inputs:</b> ${c.not_used_as_inputs.map(esc).join(", ")} (checked in a fairness audit instead).</p>
      <p><b>Limitations</b></p><ul>${c.limitations.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>
    </div>`;
}

// ------------------------------------------------------------------ init
(async () => {
  try {
    await Promise.all([loadOverview(), loadMeta(), loadModel()]);
    await loadSegments();
  } catch (e) {
    addMsg("error", "Could not load data: " + esc(e.message));
  }
})();
