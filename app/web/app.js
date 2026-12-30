import { DepthView } from "./depth-view.js";
import { renderMasked } from "./sgg-view.js";
import { confidence, el, gauge, lang, num, setLang, t, tone, values, verdict } from "./i18n.js";

const $ = id => document.getElementById(id);
const text = $("text");
let models = [], samples = [], sample = null, offline = false, unfolded = false;
let run = { text: "", results: {} };                                     // results[id] = {state, result}
let ticket = 0;                                                          // a newer run cancels an older one
const depthView = new DepthView();

// ---------------------------------------------------------------- texts and form
function chooseSample(s) {
  sample = s;
  text.value = s ? s.text : "";
  text.scrollTop = 0;
  resetRun();
}

function resetRun() {
  ticket++;
  run = { text: "", results: {} };
  depthView.reset();
  render();
}

const wordCount = () => (text.value.match(/\S+/g) || []).length;

function looksEnglish(s) {
  const words = s.toLowerCase().match(/\p{L}+/gu) || [];
  if (words.length < 12) return !/[ğşıçöü]/i.test(s);
  const common = new Set("the of and to in a is that it for was on are as with be he she they i you his her at by this had not or from but have an which we my".split(" "));
  return words.filter(w => common.has(w)).length / words.length > 0.12;
}

function renderForm() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach(n => n.textContent = t(n.dataset.t));
  document.querySelectorAll("[data-ph]").forEach(n => n.placeholder = t(n.dataset.ph));
  document.querySelectorAll("[data-lang]").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  text.setAttribute("aria-label", t("text"));
  if ($("samples").childElementCount !== samples.length)
    $("samples").replaceChildren(...samples.map(s => el("button", { type: "button", onclick: () => chooseSample(s) })));
  samples.forEach((s, i) => {
    const b = $("samples").children[i];
    b.textContent = t("topics." + s.id);
    b.setAttribute("aria-pressed", s === sample);
  });

  const n = wordCount(), busy = Object.values(run.results).some(r => r.state === "running");
  const loading = !offline && (!models.length || models.some(m => m.state === "loading"));
  $("count").textContent = n ? t("words", { n }) : "";
  $("go").disabled = busy || loading || !n || !models.some(m => m.state === "ready");
  $("go").textContent = t(busy ? "running" : loading ? "loading" : "analyze");
  const note = offline ? "offline" : n && !looksEnglish(text.value) ? "notEnglish" : n && n < 65 ? "short" : null;
  $("note").hidden = !note;
  $("note").textContent = note ? t(note) : "";
}

// ---------------------------------------------------------------- DEPTH, the main view
function renderStage() {
  const m = models.find(x => x.id === "depth"), r = run.results.depth, root = $("stage");
  root.hidden = !run.text || !m;
  if (root.hidden) return root.replaceChildren();
  const wrap = el("div", { className: "wrap" });
  root.replaceChildren(wrap);
  if (!r || r.state === "error") {
    wrap.append(el("h2", { textContent: "DEPTH" }), el("p", { textContent: r ? t("failed") : t("state." + m.state) }));
    if (m.state === "missing") wrap.append(el("p", { textContent: t("missingFiles", { f: m.missing.join(", ") }) }));
    return;
  }
  depthView.sample = sample;
  depthView.auroc = m.metrics?.mage;
  wrap.append(depthView.node);
  depthView.render();
}

// ---------------------------------------------------------------- baselines
function baselineRow(m) {
  const r = run.results[m.id], p = r?.result?.p_ai, done = r?.state === "done";
  const name = el("div", { className: "who" }, el("h3", { textContent: m.name }), el("p", { textContent: t("methods." + m.id) ?? "" }),
    m.paper ? el("a", { href: m.paper, target: "_blank", rel: "noopener", textContent: t("paper") }) : null);
  if (m.state !== "ready")
    return el("li", { className: "off" }, name, el("p", { className: "state", textContent: t("state." + m.state) }));

  const out = el("div", { className: "out" });
  if (done && p != null) out.append(el("b", { className: tone(p), textContent: t(verdict(p)) }), el("span", { textContent: `${t("confidence")} ${confidence(p)}` }));
  else out.append(el("span", { textContent: t(r?.state === "error" ? "failed" : done ? r.result?.examples_only ? "examplesOnly" : "noScore" : "running1") }));
  if (done && p != null && r.result.examples_only) out.append(el("p", { textContent: t("stored") }));
  const scores = el("div", { className: "scores" }, el("h4", { textContent: t(m.id === "magret" ? "f1" : "auroc") }),
    values(...Object.entries(m.metrics ?? {}).map(([d, v]) => [t("domains." + d) ?? "", num(v, 2)])));
  const row = el("li", {}, name, out, gauge(p, r?.state === "running"), m.metrics ? scores : null);
  if (m.id === "sgg-atd" && done && p != null) {
    const more = el("details", { open: unfolded }, el("summary", { textContent: t("sgg.open") }), ...renderMasked(run.text, r.result));
    more.ontoggle = () => { unfolded = more.open; };
    row.append(more);
  }
  return row;
}

function renderBaselines() {
  const root = $("baselines");
  root.hidden = !run.text;
  root.replaceChildren(el("div", { className: "wrap" }, el("h2", { textContent: t("baselines") }),
    el("ul", {}, ...models.filter(m => m.id !== "depth").map(baselineRow))));
}

function render() { renderForm(); renderStage(); renderBaselines(); }

// ---------------------------------------------------------------- running the models
/** Python counts code points, JavaScript UTF-16 units: shift positions in texts that contain emoji and the like. */
function positionFixer(s) {
  if (!/[\ud800-\udbff]/.test(s)) return e => e;
  const at = [0];
  for (const c of s) at.push(at.at(-1) + c.length);
  const pair = ([a, b]) => [at[a], at[b]];
  return e => {
    if (e.spans) e.spans = e.spans.map(pair);
    if (e.keywords) e.keywords = e.keywords.map(pair);
    e.masked?.forEach(m => { [m.start, m.end] = pair([m.start, m.end]); });
    return e;
  };
}

async function analyze(id, mine) {
  const slot = run.results[id], fix = positionFixer(run.text);
  const finish = (state, result) => {
    if (mine !== ticket) return;
    Object.assign(slot, { state, result });
    renderForm(); renderBaselines();
    if (id === "depth" && state === "error") renderStage();
  };
  try {
    const res = await fetch("/api/analyze", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ model: id, text: run.text }),
    });
    if (!res.ok) throw new Error(res.status);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let buffer = "", last = null; ;) {
      const { value, done } = await reader.read();
      if (mine !== ticket) return reader.cancel();
      buffer += value ?? "";
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const e of lines.map(l => fix(JSON.parse(l)))) {
        if (e.type === "error") throw new Error("model");
        // DEPTH counts as finished when its animation gets to the verdict
        if (id === "depth") depthView.push(e, run.text, () => finish("done", e));
        last = e;
      }
      if (done) { if (id !== "depth") finish("done", last); return; }
    }
  } catch (e) {
    console.error(id, e);
    if (id === "depth" && mine === ticket) depthView.reset();
    finish("error");
  }
}

$("form").onsubmit = e => {
  e.preventDefault();
  const mine = ++ticket;
  const chosen = models.filter(m => m.state === "ready").map(m => m.id);
  run = { text: text.value, results: Object.fromEntries(chosen.map(id => [id, { state: "running" }])) };
  depthView.reset();
  render();
  chosen.forEach(id => analyze(id, mine));
  $("stage").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth", block: "start" });
};
text.oninput = () => {
  if (sample && text.value !== sample.text) sample = null;
  if (run.text) resetRun(); else renderForm();
};
$("clear").onclick = () => { chooseSample(null); text.focus(); };
document.querySelectorAll("[data-lang]").forEach(b => b.onclick = () => { setLang(b.dataset.lang); render(); });

async function poll() {
  try {
    const next = await (await fetch("/api/models")).json();
    const changed = offline || JSON.stringify(next) !== JSON.stringify(models);
    offline = false; models = next;
    if (changed) render();
  } catch { offline = true; renderForm(); }
  if (offline || models.some(m => m.state === "loading")) setTimeout(poll, 1500);
}

render();
fetch("/api/samples").then(r => r.json()).then(s => { samples = s; if (!text.value) chooseSample(s[0]); else render(); }).catch(() => {});
poll();
