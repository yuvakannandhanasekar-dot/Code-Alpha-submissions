/* Prognos: interactive front end for the disease prediction models. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(kid));
  return el;
};
const svg = (tag, attrs = {}) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
};

const SHORT = { heart: "Heart disease", diabetes: "Diabetes", breast_cancer: "Breast cancer" };
const SHARED = ["age"]; // kept in step across models
const BAND_COLOR = { low: "var(--ok)", moderate: "var(--warn)", high: "var(--bad)", "very high": "var(--bad)" };

const S = {
  meta: null,
  active: "heart",
  values: { heart: {}, diabetes: {}, breast_cancer: {} },
  sources: { heart: {}, diabetes: {}, breast_cancer: {} },
  results: {},
  pinned: {},
  rx: null,
  sweepFeature: {},
  allDrivers: false,
  seq: 0,
  parsed: null,
};

// ------------------------------------------------------------------ utils
const api = async (path, body) => {
  const res = await fetch(path, body instanceof FormData
    ? { method: "POST", body }
    : body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
};
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const pct = (p, d) => (p * 100).toFixed(d ?? (p < 0.1 ? 1 : 0));
const decimals = step => (step >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(step))));
const field = (ds, key) => S.meta[ds].fields.find(f => f.key === key);
function fmtVal(ds, key, v) {
  const f = field(ds, key);
  if (!f || v == null) return "—";
  if (f.kind === "select") return (f.options.find(o => +o.value === +v) || {}).label ?? v;
  return `${(+v).toFixed(decimals(f.step))}${f.unit ? " " + f.unit : ""}`;
}
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 3200);
}

// ------------------------------------------------------------------ tubes (tabs with live rings)
function renderTubes() {
  const nav = $("#tubes");
  nav.replaceChildren();
  for (const ds of ["heart", "diabetes", "breast_cancer"].filter(d => S.meta[d])) {
    const r = 14, c = 2 * Math.PI * r;
    const ring = svg("svg", { viewBox: "0 0 34 34", "aria-hidden": "true" });
    ring.append(
      svg("circle", { cx: 17, cy: 17, r, fill: "none", "stroke-width": 4, class: "ring-bg" }),
      svg("circle", { cx: 17, cy: 17, r, fill: "none", "stroke-width": 4, class: "ring-fg",
        "stroke-linecap": "round", transform: "rotate(-90 17 17)", "stroke-dasharray": `0 ${c}`, "data-c": c }),
    );
    const b = h("button", { class: "tube", role: "tab", type: "button", "aria-selected": String(ds === S.active),
      "data-ds": ds, onclick: () => switchTo(ds) },
      ring, h("span", {}, h("span", { class: "t-name" }, SHORT[ds] || S.meta[ds].title), h("span", { class: "t-p" }, "—")));
    nav.append(b);
  }
}
function updateTubes() {
  for (const b of $$(".tube")) {
    const ds = b.dataset.ds, r = S.results[ds];
    b.setAttribute("aria-selected", String(ds === S.active));
    const fg = $(".ring-fg", b), c = +fg.dataset.c;
    if (!r) continue;
    const entered = Object.keys(S.values[ds]).length;
    fg.setAttribute("stroke-dasharray", `${c * r.probability} ${c}`);
    fg.setAttribute("stroke", entered ? BAND_COLOR[r.band] : "var(--ink-2)");
    $(".t-p", b).textContent = !entered ? "not started"
      : r.completeness < 0.4 ? `${pct(r.probability)}% · partial data` : `${pct(r.probability)}% · ${r.band}`;
  }
}
function switchTo(ds) {
  S.active = ds; S.allDrivers = false;
  renderForm(); updateTubes();
  if (S.results[ds]) renderResult();
  renderSweepSelect(); refreshSweep();
}

// ------------------------------------------------------------------ requisition form
function zonesGradient(f) {
  if (!f.bands) return "";
  const span = f.max - f.min, stops = [];
  let from = 0;
  for (const b of f.bands) {
    const to = b.upTo == null ? 100 : Math.max(0, Math.min(100, ((b.upTo - f.min) / span) * 100));
    const col = `var(--${b.tone})`;
    stops.push(`${col} ${from}%`, `${col} ${to}%`);
    from = to;
  }
  return `background: linear-gradient(90deg, ${stops.join(",")}); opacity:.75`;
}

function renderForm() {
  const ds = S.active, m = S.meta[ds];
  $("#slipTitle").textContent = m.title;
  $("#slipEyebrow").textContent = `Requisition · ${SHORT[ds]}`;
  $("#modelNote").textContent = m.note;
  const form = $("#form");
  form.replaceChildren();
  const groups = new Map();
  for (const f of m.fields) (groups.get(f.group) || groups.set(f.group, []).get(f.group)).push(f);
  let first = true;
  for (const [name, fields] of groups) {
    const det = h("details", { class: "group", open: ds !== "breast_cancer" || first },
      h("summary", {}, name, h("span", { class: "count" }, "")));
    first = false;
    for (const f of fields) det.append(f.kind === "select" ? selectRow(ds, f) : numberRow(ds, f));
    form.append(det);
  }
  refreshFormState();
}

function labelCell(ds, f) {
  return h("div", { class: "f-label" }, f.label,
    S.sources[ds][f.key] ? h("span", { class: "src", title: "Filled from imported report" }, "report") : null,
    f.help ? h("span", { class: "f-help" }, f.help) : null);
}

function numberRow(ds, f) {
  const d = decimals(f.step);
  const val = S.values[ds][f.key];
  const num = h("input", { type: "number", step: f.step, min: f.min, max: f.max, inputmode: "decimal",
    placeholder: f.default != null ? (+f.default).toFixed(d) : "", "aria-label": f.label, value: val ?? "" });
  const range = h("input", { type: "range", min: f.min, max: f.max, step: f.step,
    value: val ?? f.default ?? f.min, "aria-label": `${f.label} slider`, tabindex: -1 });
  const [tlo, thi] = f.typical || [];
  const typ = tlo != null
    ? h("div", { class: "typical", title: "Middle 90 % of the cohort",
        style: `left:${Math.max(0, (tlo - f.min) / (f.max - f.min) * 100)}%;width:${Math.max(1, (Math.min(thi, f.max) - Math.max(tlo, f.min)) / (f.max - f.min) * 100)}%` })
    : null;
  const row = h("div", { class: "field", "data-key": f.key, title: f.description },
    labelCell(ds, f),
    h("div", { class: "num" }, num, h("span", { class: "unit" }, f.unit || ""),
      h("button", { type: "button", class: "clear-x", title: "Clear (use typical value)", "aria-label": `Clear ${f.label}`,
        onclick: () => setValue(ds, f.key, null) }, "×")),
    h("div", { class: "track" }, h("div", { class: "zones", style: zonesGradient(f) }), typ, range),
    h("span", { class: "flag" }, ""));
  num.addEventListener("input", () => {
    const v = num.value === "" ? null : +num.value;
    if (v != null) range.value = v;
    setValue(ds, f.key, v, { fromInput: true });
  });
  range.addEventListener("input", () => {
    num.value = (+range.value).toFixed(d);
    setValue(ds, f.key, +range.value, { fromInput: true });
  });
  return row;
}

function selectRow(ds, f) {
  const chips = h("div", { class: "chips", role: "group", "aria-label": f.label });
  for (const o of f.options) {
    chips.append(h("button", { type: "button", class: "chip", "data-v": o.value, "aria-pressed": "false",
      onclick: () => setValue(ds, f.key, S.values[ds][f.key] === +o.value ? null : +o.value) }, o.label));
  }
  chips.append(h("button", { type: "button", class: "clear-x", "aria-label": `Clear ${f.label}`, onclick: () => setValue(ds, f.key, null) }, "×"),
    h("span", { class: "flag" }, ""));
  return h("div", { class: "field is-select", "data-key": f.key, title: f.description }, labelCell(ds, f), chips);
}

function refreshFormState() {
  const ds = S.active, r = S.results[ds];
  for (const row of $$("#form .field")) {
    const key = row.dataset.key, f = field(ds, key), v = S.values[ds][key];
    row.classList.toggle("empty", v == null);
    if (f.kind === "select") {
      for (const c of $$(".chip", row)) {
        c.setAttribute("aria-pressed", String(v != null && +c.dataset.v === v));
        c.classList.toggle("typical-opt", v == null && +c.dataset.v === +f.default);
      }
    } else {
      const num = $(".num input", row), range = $("input[type=range]", row);
      if (document.activeElement !== num) num.value = v == null ? "" : (+v).toFixed(decimals(f.step));
      range.value = v ?? f.default ?? f.min;
    }
    const flag = $(".flag", row);
    const fl = r && r.flags && r.flags[key];
    if (v == null) { flag.className = "flag imp"; flag.textContent = `≈ ${fmtVal(ds, key, f.default)}`; }
    else if (fl) { flag.className = `flag ${fl.tone}`; flag.textContent = fl.label; }
    else { flag.className = "flag"; flag.textContent = ""; }
  }
  for (const det of $$("#form details")) {
    const rows = $$(".field", det), n = rows.filter(r => !r.classList.contains("empty")).length;
    $(".count", det).textContent = `${n}/${rows.length}`;
  }
  const total = S.meta[ds].fields.length, n = Object.keys(S.values[ds]).length;
  $("#fillBar").style.width = `${(n / total) * 100}%`;
  $("#fillText").textContent = `${n} of ${total} entered`;
}

function setValue(ds, key, v, opts = {}) {
  const targets = SHARED.includes(key) ? Object.keys(S.values).filter(d => field(d, key)) : [ds];
  for (const d of targets) {
    if (v == null || Number.isNaN(v)) delete S.values[d][key]; else S.values[d][key] = v;
    if (!opts.keepSource) delete S.sources[d][key];
  }
  if (!opts.fromInput) refreshFormState();
  else {
    const row = $(`#form .field[data-key="${key}"]`);
    row && row.classList.toggle("empty", v == null);
  }
  schedule();
}

// ------------------------------------------------------------------ prediction loop
const runScreen = async () => {
  const seq = ++S.seq;
  try {
    const res = await api("/api/screen", S.values);
    if (seq !== S.seq) return; // a newer request is in flight
    S.results = res;
    renderResult(); updateTubes(); refreshFormState();
  } catch (e) { toast(`Prediction failed: ${e.message}`); }
};
const schedule = (() => { const a = debounce(runScreen, 70), b = debounce(() => refreshSweep(), 220); return () => { a(); b(); }; })();

// ------------------------------------------------------------------ dial
function buildDial() {
  const g = $("#dial");
  g.replaceChildren();
  const cx = 120, cy = 120, R = 100;
  const pt = (p, r) => { const a = Math.PI * (1 - p); return [cx + r * Math.cos(a), cy - r * Math.sin(a)]; };
  const defs = svg("defs");
  const grad = svg("linearGradient", { id: "riskGrad", x1: "0", x2: "1", y1: "0", y2: "0" });
  [["0", "var(--ok)"], [".35", "var(--warn)"], [".7", "var(--bad)"], ["1", "var(--bad)"]].forEach(([o, c]) =>
    grad.append(svg("stop", { offset: o, "stop-color": c })));
  defs.append(grad); g.append(defs);
  const [x0, y0] = pt(0, R), [x1, y1] = pt(1, R);
  g.append(svg("path", { d: `M${x0} ${y0} A${R} ${R} 0 0 1 ${x1} ${y1}`, fill: "none", stroke: "var(--rule)", "stroke-width": 14, "stroke-linecap": "round" }));
  g.append(svg("path", { id: "dialArc", d: `M${x0} ${y0} A${R} ${R} 0 0 1 ${x1} ${y1}`, fill: "none", stroke: "url(#riskGrad)", "stroke-width": 14, "stroke-linecap": "round", "stroke-dasharray": "0 400", style: "transition: stroke-dasharray .7s cubic-bezier(.2,.9,.25,1)" }));
  for (let i = 0; i <= 10; i++) {
    const [a, b] = pt(i / 10, R - 13), [c, d] = pt(i / 10, R - (i % 5 ? 18 : 22));
    g.append(svg("line", { x1: a, y1: b, x2: c, y2: d, stroke: "var(--ink-2)", "stroke-width": i % 5 ? 1 : 1.6, opacity: .6 }));
  }
  for (const [p, t] of [[0, "0"], [0.5, "50"], [1, "100"]]) {
    const [x, y] = pt(p, R + 14);
    const tx = svg("text", { x, y: y + 4, "text-anchor": "middle", style: "font:10px var(--mono);fill:var(--ink-2)" });
    tx.textContent = t; g.append(tx);
  }
  const thr = svg("g", { id: "thrTick", class: "ghost" });
  thr.append(svg("line", { x1: cx, y1: cy - R - 10, x2: cx, y2: cy - R + 10, stroke: "var(--ink)", "stroke-width": 2 }));
  const ttl = svg("title"); ttl.textContent = "Decision cut-off"; thr.append(ttl);
  g.append(thr);
  const ghost = svg("g", { id: "ghostNeedle", class: "ghost", opacity: 0 });
  ghost.append(svg("line", { x1: cx, y1: cy, x2: cx, y2: cy - R + 22, stroke: "var(--ink-2)", "stroke-width": 2, "stroke-dasharray": "3 3" }));
  g.append(ghost);
  const needle = svg("g", { id: "needle", class: "needle", style: "transform: rotate(-90deg)" });
  needle.append(svg("path", { d: `M${cx - 4} ${cy} L${cx} ${cy - R + 20} L${cx + 4} ${cy} Z`, fill: "var(--ink)" }));
  g.append(needle, svg("circle", { cx, cy, r: 7, fill: "var(--ink)" }), svg("circle", { cx, cy, r: 2.5, fill: "var(--sheet)" }));
}
function setDial(p, thr, pinned) {
  const L = Math.PI * 100;
  $("#dialArc").setAttribute("stroke-dasharray", `${L * p} 400`);
  $("#needle").style.transform = `rotate(${-90 + 180 * p}deg)`;
  $("#thrTick").style.transform = `rotate(${-90 + 180 * thr}deg)`;
  const gh = $("#ghostNeedle");
  gh.setAttribute("opacity", pinned != null ? 1 : 0);
  if (pinned != null) gh.style.transform = `rotate(${-90 + 180 * pinned}deg)`;
}

// ------------------------------------------------------------------ result panel
function renderResult() {
  const ds = S.active, r = S.results[ds], m = S.meta[ds];
  if (!r) return;
  const entered = Object.keys(S.values[ds]).length;
  const pin = S.pinned[ds];
  setDial(entered ? r.probability : 0, r.threshold, pin ? pin.p : null);
  countTo(entered ? r.probability : null);
  const band = $("#band");
  band.className = `band ${entered ? r.band : ""}`;
  band.textContent = entered ? `${r.band[0].toUpperCase() + r.band.slice(1)} risk` : "Enter values to begin";
  $("#decision").textContent = entered
    ? `${r.positive ? "Above" : "Below"} the model's ${pct(r.threshold, 0)} % cut-off → ${r.positive ? "flag for" : "no sign of"} ${m.targetNames[1]}.`
    : `Or load an example, or import a lab report.`;
  $("#dialLabel").textContent = `Probability of ${m.targetNames[1]}: ${pct(r.probability)} percent`;
  $("#pinBtn").textContent = pin ? "Unpin" : "Pin baseline";
  $("#pinBtn").classList.toggle("on", !!pin);
  if (pin) {
    const d = (r.probability - pin.p) * 100;
    $("#pinText").replaceChildren("Baseline ", pct(pin.p), "% · now ",
      h("span", { class: d > 0.05 ? "delta-up" : d < -0.05 ? "delta-down" : "" }, `${d >= 0 ? "+" : ""}${d.toFixed(1)} pts`));
  } else $("#pinText").textContent = "";

  const top = r.contributions[0]?.feature;
  if (top && !S.sweepPicked?.[ds] && S.sweepFeature[ds] !== top) {
    S.sweepFeature[ds] = top; $("#sweepSel").value = top; refreshSweep();
  }
  renderDrivers(r);
  renderWhatIf(r);
  renderRx();
  renderModel();
  renderTrail();
}

// animated read-out of the probability
let shownP = null, countRaf = 0, countSafety = 0;
function countTo(p) {
  const el = $("#prob");
  cancelAnimationFrame(countRaf); clearTimeout(countSafety);
  // animation frames pause in background tabs: always land on the exact value
  if (p != null) countSafety = setTimeout(() => { cancelAnimationFrame(countRaf); el.textContent = pct(p); shownP = p; }, 600);
  if (p == null) { el.textContent = "–"; shownP = null; return; }
  const from = shownP ?? 0, t0 = performance.now(), dur = 520;
  const step = now => {
    const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    const v = from + (p - from) * e;
    el.textContent = pct(v, p < 0.1 ? 1 : 0);
    if (k < 1) countRaf = requestAnimationFrame(step); else shownP = p;
  };
  countRaf = requestAnimationFrame(step);
}

// linked highlight: driver row <-> form field
function highlight(key, on) {
  $(`#form .field[data-key="${key}"]`)?.classList.toggle("hl", on);
  $(`#drivers .drv[data-key="${key}"]`)?.classList.toggle("hl", on);
}
function jumpToField(key) {
  const row = $(`#form .field[data-key="${key}"]`);
  if (!row) return;
  const det = row.closest("details"); if (det) det.open = true;
  row.scrollIntoView({ behavior: "smooth", block: "center" });
  row.classList.remove("pulse"); void row.offsetWidth; row.classList.add("pulse");
  setTimeout(() => ($(".num input", row) || $(".chip", row))?.focus({ preventScroll: true }), 350);
}

const DRIVER_NOTES = {
  heart: " In this referral cohort, typical angina and high fasting sugar go with less disease on angiography than silent (asymptomatic) presentations.",
  diabetes: " Missing insulin and skin-fold values are common in this cohort, so leaving them blank costs little.",
  breast_cancer: " Size and shape irregularity of the nuclei (radius, area, concave points) carry most of the signal.",
};
function renderDrivers(r) {
  const ds = S.active, box = $("#drivers");
  $("#driverNote").textContent = DRIVER_NOTES[ds] || "";
  const list = r.contributions;
  if (!list.length) { box.replaceChildren(h("p", { class: "muted empty" }, "Nothing entered yet. Each value you enter appears here with how far it moves the risk.")); $("#moreDrivers").hidden = true; return; }
  const shown = S.allDrivers ? list : list.slice(0, 6);
  const maxAbs = Math.max(0.05, ...list.map(c => Math.abs(c.delta)));
  box.replaceChildren(...shown.map(c => {
    const f = field(ds, c.feature), w = (Math.abs(c.delta) / maxAbs) * 50, up = c.delta >= 0;
    return h("button", { type: "button", class: "drv", "data-key": c.feature,
      title: `Typical: ${fmtVal(ds, c.feature, c.typical)}. Click to edit this value.`,
      onmouseenter: () => highlight(c.feature, true), onmouseleave: () => highlight(c.feature, false),
      onfocus: () => highlight(c.feature, true), onblur: () => highlight(c.feature, false),
      onclick: () => { S.sweepFeature[ds] = c.feature; (S.sweepPicked ||= {})[ds] = true; $("#sweepSel").value = c.feature; refreshSweep(); jumpToField(c.feature); } },
      h("span", { class: "d-name" }, f.label, h("small", {}, fmtVal(ds, c.feature, c.value))),
      h("span", { class: "d-bar" }, h("i", { class: up ? "up" : "down", style: `width:${w}%` })),
      h("span", { class: `d-val ${up ? "delta-up" : "delta-down"}` }, `${up ? "+" : "−"}${Math.abs(c.delta * 100).toFixed(1)}`));
  }));
  const more = $("#moreDrivers");
  more.hidden = list.length <= 6;
  more.textContent = S.allDrivers ? "Show fewer" : `Show all ${list.length}`;
}

function renderWhatIf(r) {
  const ds = S.active, box = $("#whatIf");
  if (!r.whatIf.length) {
    const mods = { heart: "blood pressure and cholesterol", diabetes: "glucose, BMI and blood pressure" }[ds];
    box.replaceChildren(h("p", { class: "muted empty" }, mods
      ? `Suggestions appear when ${mods} are above the healthy range. Meanwhile, explore any value below.`
      : "Explore how each measurement moves the risk below."));
    return;
  }
  box.replaceChildren(...r.whatIf.map(w => {
    const d = (w.probability - r.probability) * 100;
    const changes = w.feature === "all" ? w.changes : [w];
    const title = w.feature === "all"
      ? "All of the above together"
      : `${field(ds, w.feature).label} ${fmtVal(ds, w.feature, w.from)} → ${fmtVal(ds, w.feature, w.to)}`;
    return h("div", { class: "wi" },
      h("span", { class: "wi-t" }, title),
      h("span", { class: "wi-p" }, `${pct(w.probability)}%`),
      h("span", { class: "wi-sub" },
        h("span", { class: d < 0 ? "delta-down" : "delta-up" }, `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(1)} pts`),
        h("button", { type: "button", class: "btn tiny ghost", onclick: () => {
          if (!S.pinned[ds]) S.pinned[ds] = { p: r.probability };
          for (const c of changes) setValue(ds, c.feature, c.to);
          toast("Applied. The previous result is pinned as the baseline for comparison.");
        } }, "Try it")));
  }));
}

function renderRx() {
  const ds = S.active, list = $("#rxList"), badge = $("#rxBadge");
  const rx = S.rx;
  const n = rx ? rx.medications.length + rx.context.length + (rx.conditions.length ? 1 : 0) : 0;
  badge.hidden = !n; badge.textContent = n;
  $("#rxEmpty").hidden = !!n;
  if (!n) { list.replaceChildren(); return; }
  const items = [];
  if (rx.conditions.length) items.push(h("li", {}, h("span", { class: "cond" }, h("b", {}, "Diagnoses mentioned: "), rx.conditions.join(", "))));
  for (const m of rx.medications) {
    const note = m.notes[ds];
    items.push(h("li", {}, h("span", { class: "pill" }),
      h("b", {}, m.drug, h("span", {}, [m.dose, m.frequency].filter(Boolean).join(" · ") || m.classLabel)),
      h("p", {}, note || `${m.classLabel}: no direct effect on the ${SHORT[ds].toLowerCase()} model's inputs.`)));
  }
  for (const c of rx.context) items.push(h("li", {}, h("span", { class: "ctx" }, c)));
  list.replaceChildren(...items);
}

function renderModel() {
  const m = S.meta[S.active], k = m.metrics;
  const stat = (t, v) => h("div", {}, h("dt", {}, t), h("dd", {}, v));
  $("#modelStats").replaceChildren(
    stat("ROC-AUC", k.testAuc?.toFixed(3) ?? "—"),
    stat("Sensitivity", k.recall != null ? `${pct(k.recall, 0)}%` : "—"),
    stat("Specificity", k.specificity != null ? `${pct(k.specificity, 0)}%` : "—"),
    h("div", { class: "wide" },
      `${m.model.replace("_", " ")} · cut-off ${pct(m.threshold, 0)} % · held-out test set, then refit on all ${m.nPatients} patients. `,
      `Sensitivity = share of sick patients flagged; specificity = share of healthy patients cleared.`));
}

// ------------------------------------------------------------------ sensitivity curve
function renderSweepSelect() {
  const ds = S.active, sel = $("#sweepSel");
  const fields = S.meta[ds].fields;
  if (!S.sweepFeature[ds]) {
    const top = S.results[ds]?.contributions?.[0]?.feature;
    S.sweepFeature[ds] = top || fields.find(f => f.kind === "number").key;
  }
  sel.replaceChildren(...fields.map(f => h("option", { value: f.key }, f.label)));
  sel.value = S.sweepFeature[ds];
}
async function refreshSweep() {
  const ds = S.active, feature = S.sweepFeature[ds];
  if (!feature) return;
  try {
    const res = await api("/api/sweep", { dataset: ds, values: S.values[ds], feature });
    if (ds === S.active && feature === S.sweepFeature[ds]) drawSweep(res);
  } catch (e) { /* keep last curve */ }
}
function drawSweep({ feature, x, p }) {
  const ds = S.active, f = field(ds, feature), g = $("#sweep");
  const W = 320, H = 150, L = 30, R = 10, T = 10, B = 26;
  const isSel = f.kind === "select";
  S.sweepData = { feature, x, p, isSel, box: { L, R, T, B, W, H } };
  const xmin = isSel ? 0 : x[0], xmax = isSel ? x.length - 1 : x[x.length - 1];
  const X = i => L + ((isSel ? i : x[i]) - xmin) / (xmax - xmin || 1) * (W - L - R);
  const Y = v => T + (1 - v) * (H - T - B);
  const thr = S.results[ds]?.threshold ?? 0.5;
  g.replaceChildren();
  g.append(svg("rect", { x: L, y: T, width: W - L - R, height: Y(thr) - T, fill: "var(--bad-bg)", opacity: .55 }));
  for (const v of [0, 0.5, 1]) {
    g.append(svg("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--rule)", "stroke-width": 1 }));
    const t = svg("text", { x: L - 6, y: Y(v) + 3, "text-anchor": "end" }); t.textContent = `${v * 100}%`; g.append(t);
  }
  g.append(svg("line", { x1: L, x2: W - R, y1: Y(thr), y2: Y(thr), stroke: "var(--bad)", "stroke-dasharray": "4 3", "stroke-width": 1 }));
  if (isSel) {
    x.forEach((xv, i) => {
      const cur = (S.values[ds][feature] ?? f.default) === xv;
      g.append(svg("rect", { x: X(i) - 11, y: Y(p[i]), width: 22, height: Y(0) - Y(p[i]), rx: 3, fill: "var(--accent)", opacity: cur ? 1 : .45 }));
      const pv = svg("text", { x: X(i), y: Y(p[i]) - 4, "text-anchor": "middle", style: `fill:var(--ink);font-weight:${cur ? 600 : 400}` });
      pv.textContent = `${pct(p[i])}%`; g.append(pv);
      const t = svg("text", { x: X(i), y: H - 8, "text-anchor": "middle" });
      t.textContent = (f.options[i]?.label || xv).slice(0, 12); g.append(t);
    });
  } else {
    const d = x.map((_, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(p[i]).toFixed(1)}`).join("");
    g.append(svg("path", { d: `${d}L${X(x.length - 1)} ${Y(0)}L${X(0)} ${Y(0)}Z`, fill: "var(--accent)", opacity: .12 }));
    g.append(svg("path", { d, fill: "none", stroke: "var(--accent)", "stroke-width": 2.2, "stroke-linejoin": "round" }));
    for (const v of [x[0], x[x.length - 1]]) {
      const t = svg("text", { x: v === x[0] ? L : W - R, y: H - 8, "text-anchor": v === x[0] ? "start" : "end" });
      t.textContent = fmtVal(ds, feature, v); g.append(t);
    }
    const cur = S.values[ds][feature] ?? f.default;
    if (cur != null) {
      const cx = L + (cur - xmin) / (xmax - xmin) * (W - L - R);
      let j = 0; while (j < x.length - 1 && x[j + 1] < cur) j++;
      const k = x[j + 1] != null ? (cur - x[j]) / (x[j + 1] - x[j]) : 0;
      const cp = p[j] + (p[Math.min(j + 1, p.length - 1)] - p[j]) * Math.max(0, Math.min(1, k));
      g.append(svg("line", { x1: cx, x2: cx, y1: T, y2: Y(0), stroke: "var(--ink)", "stroke-width": 1, opacity: .4 }));
      g.append(svg("circle", { cx, cy: Y(cp), r: 5, fill: "var(--sheet)", stroke: "var(--ink)", "stroke-width": 2 }));
      const lbl = svg("text", { x: cx, y: T + 9, "text-anchor": cx > W - 70 ? "end" : "start", dx: cx > W - 70 ? -5 : 5, style: "fill:var(--ink)" });
      lbl.textContent = fmtVal(ds, feature, cur); g.append(lbl);
    }
  }
  g.onclick = ev => {
    const rect = g.getBoundingClientRect();
    const sx = (ev.clientX - rect.left) / rect.width * W;
    let v;
    if (isSel) v = +f.options[Math.max(0, Math.min(x.length - 1, Math.round(xmin + (sx - L) / (W - L - R) * (xmax - xmin))))].value;
    else {
      v = xmin + (sx - L) / (W - L - R) * (xmax - xmin);
      v = Math.max(f.min, Math.min(f.max, Math.round(v / f.step) * f.step));
      v = +v.toFixed(decimals(f.step));
    }
    setValue(ds, feature, v);
    const row = $(`#form .field[data-key="${feature}"]`);
    if (row) { row.classList.remove("pulse"); void row.offsetWidth; row.classList.add("pulse"); }
  };
}

// ------------------------------------------------------------------ presets, clear, pin, history, print
function renderPresets() {
  const menu = $("#presetMenu"), ds = S.active;
  menu.replaceChildren(...S.meta[ds].presets.map(p => h("button", { type: "button", onclick: () => {
    S.values[ds] = { ...p.values }; S.sources[ds] = {};
    for (const k of SHARED) if (k in p.values) for (const d of Object.keys(S.values)) if (d !== ds && field(d, k)) S.values[d][k] = p.values[k];
    menu.hidden = true; refreshFormState(); schedule();
    toast(`Loaded: ${p.label.toLowerCase()} (median patient of that group in the dataset)`);
  } }, p.label)));
}
$("#presetBtn").addEventListener("click", e => { e.stopPropagation(); renderPresets(); $("#presetMenu").hidden = !$("#presetMenu").hidden; });
document.addEventListener("click", e => { if (!e.target.closest(".menu")) $("#presetMenu").hidden = true; });
$("#clearBtn").addEventListener("click", () => {
  S.values[S.active] = {}; S.sources[S.active] = {}; delete S.pinned[S.active];
  renderForm(); schedule();
});
$("#pinBtn").addEventListener("click", () => {
  const ds = S.active, r = S.results[ds];
  if (S.pinned[ds]) delete S.pinned[ds]; else if (r) S.pinned[ds] = { p: r.probability };
  renderResult();
});
$("#moreDrivers").addEventListener("click", () => { S.allDrivers = !S.allDrivers; renderDrivers(S.results[S.active]); });
$("#sweepSel").addEventListener("change", e => { S.sweepFeature[S.active] = e.target.value; (S.sweepPicked ||= {})[S.active] = true; refreshSweep(); renderDrivers(S.results[S.active]); });
$("#printBtn").addEventListener("click", () => window.print());

const HKEY = "prognos.history.v1";
const loadHistory = () => { try { return JSON.parse(localStorage.getItem(HKEY)) || []; } catch { return []; } };
function renderHistory() {
  const list = loadHistory(), ol = $("#history");
  if (!list.length) { ol.replaceChildren(h("li", { class: "muted empty" }, "Use the bookmark button under the dial to save an assessment.")); return; }
  ol.replaceChildren(...list.map((e, i) => h("li", {}, h("button", { type: "button", onclick: () => {
    S.values[e.dataset] = { ...e.values }; S.sources[e.dataset] = {};
    $("#patientName").value = e.name || "";
    switchTo(e.dataset); schedule(); toast(`Restored ${e.name || "assessment"} from ${new Date(e.ts).toLocaleString()}`);
  } },
    h("span", {}, h("b", {}, e.name || "Unnamed"), " · ", SHORT[e.dataset]),
    h("span", { class: "h-p", style: `color:${BAND_COLOR[e.band]}` }, `${pct(e.p)}%`),
    h("span", { class: "h-s" }, `${new Date(e.ts).toLocaleString()} · ${Object.keys(e.values).length} values · ${e.band} risk`)))));
}
$("#saveBtn").addEventListener("click", () => {
  const ds = S.active, r = S.results[ds];
  if (!r || !Object.keys(S.values[ds]).length) return toast("Enter some values first.");
  const list = loadHistory();
  list.unshift({ ts: Date.now(), name: $("#patientName").value.trim(), dataset: ds, p: r.probability, band: r.band, values: { ...S.values[ds] } });
  localStorage.setItem(HKEY, JSON.stringify(list.slice(0, 30)));
  renderHistory(); toast("Saved to history.");
});

// ------------------------------------------------------------------ import drawer
const SAMPLE = `CITY DIAGNOSTICS - LAB REPORT
Patient: Mr. Ravi K        Age: 58 Years      Sex: Male
BP: 148/94 mmHg    Weight: 84 kg    Height: 170 cm

Fasting Blood Glucose ............ 6.9 mmol/L
2 hr Post-prandial glucose ....... 196 mg/dL
HbA1c ............................ 6.8 %
Total Cholesterol ................ 262 mg/dL
HDL Cholesterol .................. 36 mg/dL
Serum Insulin (2 hr) ............. 142 uIU/mL

Treadmill test: max heart rate achieved 132 bpm, ST depression 2.1 mm, flat ST slope
Exercise induced angina: yes
ECG: ST-T wave abnormality
Chest pain: typical angina on exertion

Impression: Hypertension, Type 2 diabetes mellitus

Rx
1. Tab Metformin 500 mg 1-0-1
2. Tab Atorvastatin 20 mg HS
3. Tab Metoprolol 25 mg BD
4. Tab Isosorbide mononitrate 30 mg OD
5. Tab Ecosprin 75 mg OD`;

function openDrawer() { $("#drawer").hidden = false; $("#scrim").hidden = false; $("#pasteText").focus(); }
function closeDrawer() { $("#drawer").hidden = true; $("#scrim").hidden = true; }
$("#importBtn").addEventListener("click", openDrawer);
$("#closeDrawer").addEventListener("click", closeDrawer);
$("#scrim").addEventListener("click", closeDrawer);
document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("#drawer").hidden) closeDrawer(); });

function status(msg, err = false, busy = false) {
  const s = $("#parseStatus");
  s.hidden = !msg; s.className = `status ${err ? "err" : ""}`;
  s.replaceChildren(busy ? h("span", { class: "spinner" }) : "", msg || "");
}
async function doParse(payload, label) {
  status(label, false, true); $("#review").hidden = true;
  try {
    const res = await api("/api/parse", payload);
    S.parsed = res; showReview(res);
    status(`${res.fields.length} value${res.fields.length === 1 ? "" : "s"} and ${res.medications.length} medicine${res.medications.length === 1 ? "" : "s"} found (${res.source === "ocr" ? "read with OCR" : res.source === "pdf" ? "read from PDF" : "from text"}).`);
  } catch (e) { status(e.message, true); }
}
function showReview(res) {
  const body = $("#foundRows");
  body.replaceChildren(...res.fields.map((f, i) => {
    const fd = field(f.dataset, f.feature);
    return h("tr", {},
      h("td", {}, h("input", { type: "checkbox", checked: true, "data-i": i, "aria-label": `Apply ${fd?.label}` })),
      h("td", {}, h("span", { class: "tagm" }, SHORT[f.dataset])),
      h("td", {}, fd?.label || f.feature),
      h("td", {}, fmtVal(f.dataset, f.feature, f.value)),
      h("td", {}, f.snippet, f.note ? h("em", {}, f.note) : null));
  }));
  if (!res.fields.length) body.replaceChildren(h("tr", {}, h("td", { colspan: 5, class: "muted" }, "No lab values recognised.")));
  const meds = $("#medsFound");
  meds.replaceChildren();
  if (res.medications.length || res.conditions.length || res.context.length) {
    meds.append(h("h3", {}, "Prescription & context"));
    const ul = h("ul", { class: "rx" });
    if (res.conditions.length) ul.append(h("li", {}, h("span", { class: "cond" }, h("b", {}, "Diagnoses mentioned: "), res.conditions.join(", "))));
    for (const m of res.medications) ul.append(h("li", {}, h("span", { class: "pill" }),
      h("b", {}, m.drug, h("span", {}, [m.dose, m.frequency].filter(Boolean).join(" · "))),
      h("p", {}, `${m.classLabel}. ${Object.values(m.notes)[0]}`)));
    for (const c of res.context) ul.append(h("li", {}, h("span", { class: "ctx" }, c)));
    meds.append(ul);
  }
  $("#rawText").textContent = res.text || "(no text)";
  $("#review").hidden = false;
}
$("#parseBtn").addEventListener("click", () => {
  const text = $("#pasteText").value.trim();
  if (!text) return status("Paste some report text first, or drop a file.", true);
  doParse({ text }, "Reading text…");
});
$("#sampleBtn").addEventListener("click", () => { $("#pasteText").value = SAMPLE; doParse({ text: SAMPLE }, "Reading sample report…"); });
const handleFile = file => {
  if (!file) return;
  const fd = new FormData(); fd.append("file", file);
  doParse(fd, /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name) ? `Running OCR on ${file.name}… (first run loads the OCR model)` : `Reading ${file.name}…`);
};
$("#file").addEventListener("change", e => handleFile(e.target.files[0]));
const drop = $("#drop");
["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => handleFile(e.dataTransfer.files[0]));

$("#applyBtn").addEventListener("click", () => {
  const res = S.parsed; if (!res) return;
  const picked = $$("#foundRows input:checked").map(c => res.fields[+c.dataset.i]);
  const per = {};
  for (const f of picked) {
    S.values[f.dataset][f.feature] = f.value;
    S.sources[f.dataset][f.feature] = "report";
    per[f.dataset] = (per[f.dataset] || 0) + 1;
  }
  S.rx = { medications: res.medications, conditions: res.conditions, context: res.context };
  const best = Object.entries(per).sort((a, b) => b[1] - a[1])[0];
  closeDrawer();
  if (best && best[0] !== S.active) switchTo(best[0]); else renderForm();
  for (const f of picked.filter(f => f.dataset === S.active)) $(`#form .field[data-key="${f.feature}"]`)?.classList.add("pulse");
  schedule();
  if (res.medications.length || res.conditions.length || res.context.length) {
    showPanel("context"); const b = $("#rxBadge"); b.classList.remove("pop"); void b.offsetWidth; b.classList.add("pop");
  }
  toast(`Applied ${picked.length} value${picked.length === 1 ? "" : "s"} to ${Object.keys(per).map(d => SHORT[d]).join(", ") || "no model"}. Check the other tabs too.`);
});

// ------------------------------------------------------------------ boot
(async function boot() {
  try {
    S.meta = await api("/api/meta");
  } catch (e) {
    document.body.prepend(h("p", { class: "status err" }, `Could not reach the model server: ${e.message}`));
    return;
  }
  if (!S.meta[S.active]) S.active = Object.keys(S.meta)[0];
  buildDial();
  renderTubes();
  renderForm();
  renderModel();
  renderHistory();
  initPanels();
  await runScreen();
  renderSweepSelect();
  refreshSweep();
})();

// ------------------------------------------------------------------ v2: panels
function showPanel(name) {
  const tabs = $$(".seg button");
  tabs.forEach((t, i) => {
    const on = t.dataset.panel === name;
    t.setAttribute("aria-selected", String(on));
    if (on) $(".seg-ink").style.transform = `translateX(${i * 100}%)`;
  });
  $$(".panel").forEach(p => (p.hidden = p.dataset.panel !== name));
  if (name === "whatif") refreshSweep();
}
function initPanels() {
  $$(".seg button").forEach(t => t.addEventListener("click", () => showPanel(t.dataset.panel)));
  $(".seg").addEventListener("keydown", e => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const tabs = $$(".seg button"), i = tabs.findIndex(t => t.getAttribute("aria-selected") === "true");
    const j = (i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    showPanel(tabs[j].dataset.panel); tabs[j].focus();
  });
  // hovering a form row lights up its driver
  $("#form").addEventListener("mouseover", e => {
    const row = e.target.closest(".field");
    if (row !== S.hoverRow) {
      if (S.hoverRow) highlight(S.hoverRow.dataset.key, false);
      S.hoverRow = row; if (row) highlight(row.dataset.key, true);
    }
  });
  $("#form").addEventListener("mouseleave", () => { if (S.hoverRow) highlight(S.hoverRow.dataset.key, false); S.hoverRow = null; });
  // Enter moves to the next field
  $("#form").addEventListener("keydown", e => {
    if (e.key !== "Enter" || !e.target.matches(".num input, .chip")) return;
    e.preventDefault();
    const rows = $$("#form .field"), i = rows.indexOf(e.target.closest(".field"));
    const next = rows[i + 1];
    if (!next) return e.target.blur();
    const det = next.closest("details"); if (det) det.open = true;
    ($(".num input", next) || $('.chip[aria-pressed="true"]', next) || $(".chip", next)).focus();
  });
}

// ------------------------------------------------------------------ v2: risk trail with undo / redo
S.trail = {}; S.trailIdx = {};
const snapshot = ds => JSON.stringify(S.values[ds]);
const commitTrail = debounce(() => {
  const ds = S.active, r = S.results[ds];
  if (!r || !Object.keys(S.values[ds]).length) return;
  const t = (S.trail[ds] ||= []), key = snapshot(ds);
  let i = S.trailIdx[ds] ?? -1;
  if (t[i]?.key === key) return;
  t.splice(i + 1);
  t.push({ key, p: r.probability, values: JSON.parse(key) });
  if (t.length > 40) t.shift();
  S.trailIdx[ds] = t.length - 1;
  renderTrail();
}, 650);
function goTrail(i) {
  const ds = S.active, t = S.trail[ds] || [];
  if (i < 0 || i >= t.length) return;
  S.trailIdx[ds] = i;
  S.values[ds] = { ...t[i].values };
  for (const k of SHARED) for (const d of Object.keys(S.values)) if (d !== ds && field(d, k)) {
    if (k in t[i].values) S.values[d][k] = t[i].values[k]; else delete S.values[d][k];
  }
  refreshFormState(); schedule(); renderTrail();
}
function renderTrail() {
  const ds = S.active, t = S.trail[ds] || [], i = S.trailIdx[ds] ?? -1, g = $("#trail");
  $("#undoBtn").disabled = i <= 0;
  $("#redoBtn").disabled = i < 0 || i >= t.length - 1;
  g.replaceChildren();
  const W = 220, H = 36, pad = 5;
  const thr = S.results[ds]?.threshold ?? 0.5;
  const Y = p => pad + (1 - p) * (H - 2 * pad);
  g.append(svg("line", { x1: 0, x2: W, y1: Y(thr), y2: Y(thr), stroke: "var(--bad)", "stroke-dasharray": "3 3", "stroke-width": 1, opacity: .5, "vector-effect": "non-scaling-stroke" }));
  if (t.length < 2) {
    const tx = svg("text", { x: W / 2, y: H / 2 + 3, "text-anchor": "middle", style: "font:10px var(--mono);fill:var(--ink-2)" });
    tx.textContent = t.length ? "edit a value to start the trail" : "risk trail";
    g.append(tx); return;
  }
  const X = k => pad + k * (W - 2 * pad) / (t.length - 1);
  g.append(svg("path", { d: t.map((e, k) => `${k ? "L" : "M"}${X(k)} ${Y(e.p)}`).join(""), fill: "none", stroke: "var(--ink-2)", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke" }));
  t.forEach((e, k) => {
    const c = svg("circle", { class: "pt", cx: X(k), cy: Y(e.p), r: k === i ? 4.5 : 3,
      fill: k === i ? "var(--ink)" : "var(--sheet)", stroke: "var(--ink)", "stroke-width": 1.5 });
    const ttl = svg("title"); ttl.textContent = `Step ${k + 1}: ${pct(e.p)}%${k === i ? " (now)" : ""}`; c.append(ttl);
    c.addEventListener("click", () => goTrail(k));
    g.append(c);
  });
}
$("#undoBtn").addEventListener("click", () => goTrail((S.trailIdx[S.active] ?? 0) - 1));
$("#redoBtn").addEventListener("click", () => goTrail((S.trailIdx[S.active] ?? 0) + 1));
document.addEventListener("keydown", e => {
  if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z") return;
  if (e.target.matches?.("textarea, input[type=text]") || !$("#drawer").hidden) return;
  e.preventDefault();
  goTrail((S.trailIdx[S.active] ?? 0) + (e.shiftKey ? 1 : -1));
});
{ // commit a trail step after every settled prediction
  const orig = renderResult;
  renderResult = function () { orig(); commitTrail(); };
}

// ------------------------------------------------------------------ v2: sensitivity crosshair
$("#sweep").addEventListener("mousemove", e => {
  const d = S.sweepData, g = $("#sweep");
  if (!d || d.isSel) return;
  const rect = g.getBoundingClientRect(), sx = (e.clientX - rect.left) / rect.width * 320;
  const { L, R, T, B, W, H } = d.box, k = Math.max(0, Math.min(1, (sx - L) / (W - L - R)));
  const fi = k * (d.x.length - 1), j = Math.min(d.x.length - 2, Math.floor(fi)), f = fi - j;
  const xv = d.x[j] + (d.x[j + 1] - d.x[j]) * f, pv = d.p[j] + (d.p[j + 1] - d.p[j]) * f;
  const cx = L + k * (W - L - R), cy = T + (1 - pv) * (H - T - B);
  let x = $("#sweep .xhair");
  if (!x) { x = svg("g", { class: "xhair" }); g.append(x); }
  const right = cx > W - 110;
  x.innerHTML = `<line x1="${cx}" x2="${cx}" y1="${T}" y2="${H - B}" stroke="var(--accent)" stroke-width="1"/>
    <circle cx="${cx}" cy="${cy}" r="4" fill="var(--accent)"/>
    <rect x="${right ? cx - 104 : cx + 6}" y="${Math.max(T, cy - 22)}" width="98" height="18" rx="4" fill="var(--ink)"/>
    <text x="${right ? cx - 55 : cx + 55}" y="${Math.max(T, cy - 22) + 12.5}" text-anchor="middle" style="fill:var(--paper);font:10.5px var(--mono)">${fmtVal(S.active, d.feature, xv)} → ${pct(pv)}%</text>`;
});
$("#sweep").addEventListener("mouseleave", () => $("#sweep .xhair")?.remove());

// ------------------------------------------------------------------ v2: theme toggle
(function theme() {
  const KEY = "prognos.theme", modes = ["auto", "light", "dark"];
  const apply = m => {
    const root = document.documentElement;
    root.classList.add("no-anim");  // switch colours instantly, no half-faded frames
    root.style.colorScheme = m === "auto" ? "light dark" : m;
    setTimeout(() => root.classList.remove("no-anim"), 50);
    $("#themeBtn").title = `Theme: ${m}`;
  };
  let mode = localStorage.getItem(KEY) || "auto";
  apply(mode);
  $("#themeBtn").addEventListener("click", () => {
    mode = modes[(modes.indexOf(mode) + 1) % modes.length];
    localStorage.setItem(KEY, mode); apply(mode); toast(`Theme: ${mode}`);
  });
})();
