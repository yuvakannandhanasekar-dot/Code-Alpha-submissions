"use strict";
/* Handwriting Studio front-end: drawing, live recognition, results. */

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const state = {
  mode: "text",
  tool: "pen",
  color: "#111827",
  size: 9,
  strokes: [],        // {color, size, eraser, pts:[{x,y,p}]}  (CSS-pixel coords)
  redo: [],
  image: null,        // uploaded photo: {img, x, y, w, h}
  current: null,
  last: null,         // last server response
  liveTimer: null,
  busy: false,
  pending: false,
  challenge: null,    // {word, ok, total}
};

const paper = $("#paperWrap");
const bg = $("#bg"), ink = $("#ink"), overlay = $("#overlay");
const bgx = bg.getContext("2d"), inkx = ink.getContext("2d"), ovx = overlay.getContext("2d");
let W = 0, H = 0, DPR = 1;

/* ------------------------------------------------------------ canvas */
function fitImage() {
  if (!state.image) return;
  const img = state.image.img;
  const s = Math.min(W / img.width, H / img.height) * 0.96;
  const w = img.width * s, h = img.height * s;
  Object.assign(state.image, { x: (W - w) / 2, y: (H - h) / 2, w, h });
}

function resize() {
  const r = paper.getBoundingClientRect();
  const oldW = W;
  W = r.width; H = r.height; DPR = window.devicePixelRatio || 1;
  if (oldW && Math.abs(W - oldW) > 0.5) {  // keep drawings in place when the layout changes
    const k = W / oldW;
    for (const st of state.strokes.concat(state.redo.filter((x) => x.pts)))
      for (const p of st.pts) { p.x *= k; p.y *= k; }
  }
  fitImage();
  for (const c of [bg, ink, overlay]) {
    c.width = Math.round(W * DPR); c.height = Math.round(H * DPR);
    c.getContext("2d").setTransform(DPR, 0, 0, DPR, 0, 0);
  }
  drawPaper(); redraw(); drawOverlay();
}

function drawPaper() {
  bgx.clearRect(0, 0, W, H);
  bgx.fillStyle = "#fbfaf6"; bgx.fillRect(0, 0, W, H);
  if (state.mode === "char" || state.mode === "digit") {
    const s = Math.min(W, H) * 0.78, x = (W - s) / 2, y = (H - s) / 2;
    bgx.setLineDash([8, 8]); bgx.strokeStyle = "rgba(139,92,246,.28)"; bgx.lineWidth = 1.5;
    bgx.strokeRect(x, y, s, s); bgx.setLineDash([]);
    bgx.strokeStyle = "rgba(139,92,246,.10)";
    bgx.beginPath(); bgx.moveTo(W / 2, y); bgx.lineTo(W / 2, y + s); bgx.moveTo(x, H / 2); bgx.lineTo(x + s, H / 2); bgx.stroke();
  } else {
    const gap = Math.max(54, H / 4.2);
    for (let y = gap * 0.95; y < H - 10; y += gap) {
      bgx.strokeStyle = "rgba(59,130,246,.16)"; bgx.lineWidth = 1;
      bgx.beginPath(); bgx.moveTo(0, y); bgx.lineTo(W, y); bgx.stroke();
    }
    bgx.strokeStyle = "rgba(244,63,94,.18)";
    bgx.beginPath(); bgx.moveTo(46, 0); bgx.lineTo(46, H); bgx.stroke();
  }
}

function widthAt(s, p) {
  return $("#pressure").checked && p != null ? s.size * (0.45 + 1.1 * p) : s.size;
}

function drawStroke(ctx, s) {
  ctx.save();
  ctx.globalCompositeOperation = s.eraser ? "destination-out" : "source-over";
  ctx.strokeStyle = s.color; ctx.fillStyle = s.color;
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  const p = s.pts;
  if (p.length === 1) {
    ctx.beginPath(); ctx.arc(p[0].x, p[0].y, widthAt(s, p[0].p) / 2, 0, Math.PI * 2); ctx.fill();
  }
  for (let i = 1; i < p.length; i++) {
    const a = p[i - 1], b = p[i], m = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    const a0 = i > 1 ? { x: (p[i - 2].x + a.x) / 2, y: (p[i - 2].y + a.y) / 2 } : a;
    ctx.lineWidth = widthAt(s, (a.p + b.p) / 2);
    ctx.beginPath(); ctx.moveTo(a0.x, a0.y); ctx.quadraticCurveTo(a.x, a.y, m.x, m.y); ctx.stroke();
    if (i === p.length - 1) { ctx.beginPath(); ctx.moveTo(m.x, m.y); ctx.lineTo(b.x, b.y); ctx.stroke(); }
  }
  ctx.restore();
}

function redraw() {
  inkx.clearRect(0, 0, W, H);
  if (state.image) { const i = state.image; inkx.drawImage(i.img, i.x, i.y, i.w, i.h); }
  for (const s of state.strokes) drawStroke(inkx, s);
  updateHint(); updateButtons();
}

function hasInk() { return state.strokes.some((s) => !s.eraser) || !!state.image; }
function updateHint() { $("#hint").classList.toggle("gone", hasInk()); }
function updateButtons() {
  $("#undoBtn").disabled = !state.strokes.length && !state.image;
  $("#redoBtn").disabled = !state.redo.length;
}

/* pointer drawing */
function pos(e) {
  const r = ink.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top, p: e.pointerType === "mouse" ? 0.5 : (e.pressure || 0.5) };
}
ink.addEventListener("pointerdown", (e) => {
  try { ink.setPointerCapture(e.pointerId); } catch { /* synthetic / stale pointer */ }
  clearTimeout(state.liveTimer);
  hidePopover();
  state.current = { color: state.color, size: state.tool === "eraser" ? state.size * 3 : state.size,
                    eraser: state.tool === "eraser", pts: [pos(e)] };
  state.strokes.push(state.current); state.redo = [];
  redraw();
});
ink.addEventListener("pointermove", (e) => {
  if (!state.current) return;
  const co = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  const evs = co.length ? co : [e];
  for (const ev of evs) state.current.pts.push(pos(ev));
  redraw();
});
const endStroke = () => {
  if (!state.current) return;
  state.current = null;
  ovx.clearRect(0, 0, W, H);
  scheduleLive();
};
ink.addEventListener("pointerup", endStroke);
ink.addEventListener("pointercancel", endStroke);

function scheduleLive(delay = 700) {
  clearTimeout(state.liveTimer);
  if ($("#live").checked && hasInk()) state.liveTimer = setTimeout(recognize, delay);
}

/* ------------------------------------------------------------ tools */
function setTool(t) {
  state.tool = t;
  $("#penBtn").classList.toggle("active", t === "pen");
  $("#eraserBtn").classList.toggle("active", t === "eraser");
}
$("#penBtn").onclick = () => setTool("pen");
$("#eraserBtn").onclick = () => setTool("eraser");
$$(".ink-dot").forEach((b) => b.onclick = () => {
  $$(".ink-dot").forEach((x) => x.classList.remove("active")); b.classList.add("active");
  state.color = b.dataset.color; setTool("pen");
});
$("#size").oninput = (e) => { state.size = +e.target.value; $("#sizeVal").textContent = state.size; };
function undo() {
  if (state.strokes.length) state.redo.push(state.strokes.pop());
  else if (state.image) { state.redo.push({ image: state.image }); state.image = null; }
  redraw(); scheduleLive(300);
}
function redoFn() {
  const s = state.redo.pop(); if (!s) return;
  if (s.image) state.image = s.image; else state.strokes.push(s);
  redraw(); scheduleLive(300);
}
function clearAll() {
  state.strokes = []; state.redo = []; state.image = null;
  redraw(); ovx.clearRect(0, 0, W, H); hidePopover();
}
$("#undoBtn").onclick = undo; $("#redoBtn").onclick = redoFn; $("#clearBtn").onclick = clearAll;

/* modes */
function setMode(m) {
  state.mode = m;
  $$(".mode").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
  moveGlider();
  paper.classList.toggle("square", m === "char" || m === "digit");
  $("#hintText").textContent = { text: "Write a word or sentence here", segment: "Write letters with small gaps between them",
                                 char: "Draw one letter inside the box", digit: "Draw one digit inside the box" }[m];
  $("#metaMode").textContent = { text: "sentence (CRNN)", segment: "segment + CNN", char: "letter (EMNIST)", digit: "digit (MNIST)" }[m];
  requestAnimationFrame(() => { resize(); if (hasInk()) scheduleLive(200); });
}
function moveGlider() {
  const a = $(".mode.active"), g = $("#glider");
  g.style.left = a.offsetLeft + "px"; g.style.width = a.offsetWidth + "px";
}
$$(".mode").forEach((b) => b.onclick = () => setMode(b.dataset.mode));

/* images: upload / drop / paste */
function loadImageFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    state.image = { img };
    fitImage();
    state.strokes = []; state.redo = [];
    redraw(); toast("Image loaded - recognising"); recognize();
  };
  img.src = url;
}
$("#uploadBtn").onclick = () => $("#file").click();
$("#file").onchange = (e) => loadImageFile(e.target.files[0]);
paper.addEventListener("dragover", (e) => { e.preventDefault(); paper.classList.add("drag"); });
paper.addEventListener("dragleave", () => paper.classList.remove("drag"));
paper.addEventListener("drop", (e) => { e.preventDefault(); paper.classList.remove("drag"); loadImageFile(e.dataTransfer.files[0]); });
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) loadImageFile(item.getAsFile());
});

/* ------------------------------------------------------------ recognition */
function exportImage(maxW = 1400) {
  const scale = Math.min(DPR, maxW / W);
  const c = document.createElement("canvas");
  c.width = Math.round(W * scale); c.height = Math.round(H * scale);
  const x = c.getContext("2d");
  x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height);
  x.drawImage(ink, 0, 0, c.width, c.height);
  return c;
}

async function recognize() {
  clearTimeout(state.liveTimer);
  if (!hasInk()) return;
  if (state.busy) { state.pending = true; return; }
  state.busy = true;
  const scan = $("#scan"); scan.classList.remove("run"); void scan.offsetWidth; scan.classList.add("run");
  lightPipeline();
  const canvas = exportImage();
  try {
    const res = await fetch("/api/recognize", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: canvas.toDataURL("image/png"), mode: state.mode, dictionary: $("#dict").checked }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    if (!data.empty) {
      state.last = data;
      showResult(data);
      addHistory(canvas, data);
      checkChallenge(data);
    }
    setStatus(true);
  } catch (err) {
    toast("Recognition failed: " + err.message); setStatus(false, err.message);
  } finally {
    state.busy = false;
    if (state.pending) { state.pending = false; recognize(); }
  }
}
$("#recognizeBtn").onclick = recognize;

function lightPipeline() {
  const steps = $$(".pipeline li");
  steps.forEach((s) => s.classList.remove("lit"));
  steps.forEach((s, i) => setTimeout(() => s.classList.add("lit"), 70 * i));
}

function confClass(c) { return c == null ? "nc" : c >= 0.85 ? "" : c >= 0.6 ? "mid" : "lo"; }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

function showResult(d) {
  const box = $("#result");
  hidePopover();
  let conf = null;
  if (d.top) {
    box.innerHTML = `<div class="big-char"><div class="glyph">${esc(d.top[0][0])}</div><div class="bars">${
      d.top.map(([l, p]) => `<div class="bar"><span class="lbl">${esc(l)}</span><div class="track"><div class="fill" data-w="${(p * 100).toFixed(1)}"></div></div><span class="pct">${(p * 100).toFixed(1)}%</span></div>`).join("")
    }</div></div>`;
    requestAnimationFrame(() => $$(".bar .fill").forEach((f) => f.style.width = f.dataset.w + "%"));
    conf = d.top[0][1];
    $("#charBars").innerHTML = `<div class="empty-note">Character view is for Sentence mode.</div>`;
  } else {
    let k = 0;
    box.innerHTML = (d.lines || []).map((ln, li) => `<span class="line">${
      ln.words.map((w, wi) => `<span class="word ${confClass(w.confidence)}" data-l="${li}" data-w="${wi}" style="animation-delay:${(k++) * 55}ms">${
        esc(w.text)}${w.corrected ? '<span class="spark" title="corrected by dictionary">&#10022;</span>' : ""}</span>`).join(" ")
    }</span>`).join("") || `<div class="placeholder">Nothing recognised - try writing larger.</div>`;
    const cs = (d.lines || []).map((l) => l.confidence).filter((c) => c != null);
    conf = cs.length ? cs.reduce((a, b) => a + b, 0) / cs.length : null;
    renderCharBars(d);
  }
  const pct = conf == null ? 0 : Math.round(conf * 100);
  $("#ring").style.setProperty("--p", pct);
  $("#ringText").textContent = conf == null ? "-" : pct + "%";
  $("#metaConf").textContent = conf == null ? "n/a" : pct + "%";
  $("#metaMs").textContent = d.ms;
  $("#analysis").src = d.analysis; $("#analysisEmpty").classList.add("hidden");
  drawOverlay();
}

function currentText() {
  const d = state.last; if (!d) return "";
  return d.top ? d.top[0][0] : (d.lines || []).map((l) => l.words.map((w) => w.text).join(" ")).join("\n");
}

function renderCharBars(d) {
  const cols = [];
  (d.lines || []).forEach((ln) => ln.words.forEach((w) => {
    (w.chars || []).forEach(([c, p]) => cols.push({ c, p }));
    cols.push({ space: true });
  }));
  const el = $("#charBars");
  if (!cols.some((c) => !c.space)) { el.innerHTML = `<div class="empty-note">No per-character data in this mode.</div>`; return; }
  el.innerHTML = cols.map((c) => c.space ? `<div class="cb space"></div>` :
    `<div class="cb" title="${(c.p * 100).toFixed(1)}%"><div class="col"><i data-h="${c.p * 100}" style="height:0;background:${
      c.p >= .85 ? "var(--hi)" : c.p >= .6 ? "var(--mid)" : "var(--lo)"}"></i></div><span>${esc(c.c)}</span></div>`).join("");
  requestAnimationFrame(() => el.querySelectorAll("i").forEach((i) => i.style.height = i.dataset.h + "%"));
}

/* detection overlay on the canvas */
function drawOverlay() {
  ovx.clearRect(0, 0, W, H);
  const d = state.last;
  if (!$("#boxes").checked || !d || !d.size) return;
  const sx = W / d.size[0], sy = H / d.size[1];
  ovx.lineWidth = 2; ovx.strokeStyle = "rgba(59,130,246,.75)"; ovx.setLineDash([6, 4]);
  for (const [x, y, w, h] of d.line_boxes || []) ovx.strokeRect(x * sx - 4, y * sy - 4, w * sx + 8, h * sy + 8);
  ovx.setLineDash([]); ovx.lineWidth = 1.4; ovx.strokeStyle = "rgba(219,39,119,.7)";
  for (const [x, y, w, h] of d.char_boxes || []) ovx.strokeRect(x * sx, y * sy, w * sx, h * sy);
}
$("#boxes").onchange = drawOverlay;
$("#dict").onchange = () => { if (hasInk()) recognize(); };

/* word popover: alternatives + manual edit */
$("#result").addEventListener("click", (e) => {
  const el = e.target.closest(".word"); if (!el || el.classList.contains("nc")) return;
  const w = state.last.lines[+el.dataset.l].words[+el.dataset.w];
  const pop = $("#popover");
  const alts = w.alternatives && w.alternatives.length ? w.alternatives : [[w.text, w.confidence ?? 1]];
  pop.innerHTML = `<h3>Did you mean</h3>${alts.map(([a, p]) => `<button class="alt ${a === w.text ? "cur" : ""}" data-a="${esc(a)}"><span>${esc(a)}</span><span class="track"><i style="width:${(p * 100).toFixed(0)}%"></i></span><small>${(p * 100).toFixed(0)}%</small></button>`).join("")}
    <div class="raw">Network read: <b>${esc(w.raw ?? w.text)}</b>${w.corrected ? " &rarr; corrected" : ""}</div>
    <input id="editWord" value="${esc(w.text)}" placeholder="Type a correction, Enter to apply">`;
  const r = el.getBoundingClientRect();
  pop.style.left = Math.min(r.left, innerWidth - 260) + "px"; pop.style.top = (r.bottom + 8) + "px";
  pop.classList.remove("hidden");
  const apply = (t) => { w.text = t; w.corrected = t !== w.raw; showResult(state.last); };
  pop.querySelectorAll(".alt").forEach((b) => b.onclick = () => apply(b.dataset.a));
  const inp = $("#editWord");
  inp.onkeydown = (ev) => { if (ev.key === "Enter" && inp.value.trim()) apply(inp.value.trim()); ev.stopPropagation(); };
  e.stopPropagation();
});
function hidePopover() { $("#popover").classList.add("hidden"); }
document.addEventListener("click", (e) => { if (!e.target.closest("#popover")) hidePopover(); });

/* result actions */
$("#copyBtn").onclick = async () => { await navigator.clipboard.writeText(currentText()); toast("Copied to clipboard"); };
$("#speakBtn").onclick = () => {
  const t = currentText(); if (!t || !window.speechSynthesis) return;
  speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(t));
};
$("#saveBtn").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([currentText()], { type: "text/plain" }));
  a.download = "handwriting.txt"; a.click();
};

/* history */
function addHistory(canvas, d) {
  const h = $("#history");
  if (h.querySelector(".empty-note")) h.innerHTML = "";
  const t = document.createElement("canvas"); t.width = 300; t.height = Math.round(300 * canvas.height / canvas.width);
  t.getContext("2d").drawImage(canvas, 0, 0, t.width, t.height);
  const item = document.createElement("div"); item.className = "h-item";
  const snapshot = JSON.parse(JSON.stringify(d));
  item.innerHTML = `<img src="${t.toDataURL()}"><div>${esc(d.text?.replace(/\n/g, " / ") || "-")}</div>`;
  item.onclick = () => { state.last = JSON.parse(JSON.stringify(snapshot)); showResult(state.last); };
  h.prepend(item);
  while (h.children.length > 12) h.lastChild.remove();
}
$("#clearHistory").onclick = () => $("#history").innerHTML = `<div class="empty-note">Recognitions you make are kept here.</div>`;

/* tabs */
$$(".tab").forEach((t) => t.onclick = () => {
  $$(".tab").forEach((x) => x.classList.toggle("active", x === t));
  $$(".hood").forEach((h) => h.classList.toggle("hidden", h.id !== "hood-" + t.dataset.tab));
});

/* challenge game */
const CHALLENGE_WORDS = ["hello", "world", "python", "learning", "neural", "paper", "garden", "music", "orange",
  "river", "smile", "pencil", "Friday", "window", "coffee", "planet", "summer", "dream", "happy", "vision", "2025", "quick"];
function nextChallenge() {
  const c = state.challenge;
  let w; do { w = CHALLENGE_WORDS[Math.floor(Math.random() * CHALLENGE_WORDS.length)]; } while (w === c.word);
  c.word = w; $("#challengeWord").textContent = w;
  $("#challengeScore").textContent = `${c.ok} / ${c.total}`;
}
$("#challengeBtn").onclick = () => {
  if (state.challenge) {
    state.challenge = null; $("#challengeBanner").classList.add("hidden"); $("#challengeBtn").classList.remove("on"); return;
  }
  if (state.mode !== "text") setMode("text");
  state.challenge = { word: "", ok: 0, total: 0 };
  $("#challengeBanner").classList.remove("hidden"); $("#challengeBtn").classList.add("on");
  clearAll(); nextChallenge(); toast("Write the word shown - the model will check it");
};
function checkChallenge(d) {
  const c = state.challenge; if (!c || state.mode !== "text") return;
  const got = (d.text || "").trim().toLowerCase();
  if (got === c.word.toLowerCase()) {
    c.ok++; c.total++; confetti(); toast(`Correct: "${d.text}"`);
    setTimeout(() => { clearAll(); nextChallenge(); }, 1100);
  } else if (got.length >= c.word.length) {
    c.total++; $("#challengeScore").textContent = `${c.ok} / ${c.total}`;
    toast(`Read "${d.text}" - try again or press Esc to clear`);
  }
}
function confetti() {
  const colors = ["#a78bfa", "#22d3ee", "#f472b6", "#34d399", "#fbbf24"];
  const r = paper.getBoundingClientRect();
  for (let i = 0; i < 60; i++) {
    const c = document.createElement("div"); c.className = "confetti";
    c.style.background = colors[i % colors.length];
    c.style.left = (r.left + r.width / 2) + "px"; c.style.top = (r.top + r.height / 2) + "px";
    document.body.appendChild(c);
    const a = Math.random() * Math.PI * 2, v = 180 + Math.random() * 260;
    c.animate([{ transform: "translate(0,0) rotate(0)", opacity: 1 },
               { transform: `translate(${Math.cos(a) * v}px, ${Math.sin(a) * v + 200}px) rotate(${Math.random() * 720}deg)`, opacity: 0 }],
              { duration: 1100 + Math.random() * 500, easing: "cubic-bezier(.2,.8,.3,1)" }).onfinish = () => c.remove();
  }
}

/* keyboard */
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redoFn() : undo(); }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); redoFn(); }
  else if (e.key === "Escape") clearAll();
  else if (e.key === "Enter") recognize();
  else if (e.key === "p") setTool("pen");
  else if (e.key === "e") setTool("eraser");
  else if (e.key >= "1" && e.key <= "4") setMode(["text", "segment", "char", "digit"][+e.key - 1]);
});

/* status + model info */
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 2400);
}
function setStatus(ok, msg) {
  $("#status").className = "status " + (ok ? "ok" : "err");
  $("#statusText").textContent = ok ? "Models ready" : "Server error" + (msg ? ": " + msg : "");
}
async function loadInfo() {
  try {
    const i = await (await fetch("/api/info")).json();
    const pc = (v) => v == null ? "-" : (v * 100).toFixed(2) + "%";
    $("#models").innerHTML = `
      <div class="model"><b>${pc(i.digit?.test_acc)}</b><span>MNIST digit CNN<br>test accuracy</span></div>
      <div class="model"><b>${pc(i.cnn?.test_acc)}</b><span>EMNIST-balanced CNN<br>test accuracy (47 classes)</span></div>
      <div class="model"><b>${pc(i.crnn?.val_cer)}</b><span>CRNN character error<br>on unseen writers</span></div>`;
    setStatus(true);
  } catch { setStatus(false); setTimeout(loadInfo, 2000); }
}

window.addEventListener("resize", () => { resize(); moveGlider(); });
new ResizeObserver(() => {
  const r = paper.getBoundingClientRect();
  if (Math.abs(r.width - W) > 0.5 || Math.abs(r.height - H) > 0.5) { resize(); moveGlider(); }
}).observe(paper);
resize(); moveGlider(); loadInfo();
