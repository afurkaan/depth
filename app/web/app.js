import { DepthView } from "./depth-view.js";
import { renderMasked } from "./sgg-view.js";
import { el, label, lang, num, setLang, t, tone } from "./i18n.js";

const $ = id => document.getElementById(id);
const text = $("text");
let models = [], samples = [], sample = null, open = "depth", offline = false;
const off = new Set(JSON.parse(localStorage.getItem("off") || "[]"));   // models the user unticked
let run = { text: "", results: {} };                                     // results[id] = {state, result}
let ticket = 0;                                                          // a newer run cancels an older one
const depthView = new DepthView();

// ---------------------------------------------------------------- texts and form
function chooseSample(s) {
  sample = s;
  text.value = s ? s.text : "";
  $("sample").value = s ? s.id : "";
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
  $("sample").replaceChildren(el("option", { value: "", textContent: t("ownText") }),
    ...samples.map(s => el("option", { value: s.id, textContent: t("topics." + s.id) })));
  $("sample").value = sample?.id ?? "";

  const n = wordCount(), busy = Object.values(run.results).some(r => r.state === "running");
  $("count").textContent = n ? t("words", { n }) : "";
  $("go").disabled = busy || !n || !models.some(m => m.state === "ready" && !off.has(m.id));
  $("go").textContent = t(busy ? "running" : "analyze");
  const note = offline ? "offline" : n && !looksEnglish(text.value) ? "notEnglish" : n && n < 65 ? "short" : null;
  $("note").hidden = !note;
  $("note").textContent = note ? t(note) : "";

  const finished = !busy && Object.values(run.results).some(r => r.state === "done");
  $("truth").hidden = !(sample && finished);
  if (sample && finished) {
    const kind = sample.ai ? "ai" : "human";
    $("truth").replaceChildren(t("truth") + " ", el("b", { className: "is-" + kind, textContent: t(kind) }), ". ",
      sample.generator ? t("by", { g: sample.generator }) + " " : "",
      el("span", { className: "muted", textContent: t("source", { s: sample.source }) }));
  }
}

// ---------------------------------------------------------------- model list
function renderModels() {
  $("models").replaceChildren(...models.map(m => {
    const r = run.results[m.id], ready = m.state === "ready", p = r?.result?.p_ai;
    let status = "", cls = "";
    if (!ready) status = t("state." + m.state);
    else if (r?.state === "error") status = t("failed");
    else if (r?.state === "done") { status = p == null ? t("noScore") : label(p); cls = p == null ? "" : tone(p); }

    const box = el("input", { type: "checkbox", id: "use-" + m.id, checked: ready && !off.has(m.id), disabled: !ready });
    box.setAttribute("aria-label", m.name);
    box.onchange = () => {
      box.checked ? off.delete(m.id) : off.add(m.id);
      localStorage.setItem("off", JSON.stringify([...off]));
      renderForm();
    };
    const button = el("button", { type: "button", onclick: () => { open = m.id; render(); } },
      el("div", { className: "name" }, el("span", { textContent: m.name }), el("span", { className: r?.state === "done" && p != null ? "result " + cls : "state", textContent: status })),
      el("div", { className: "what", textContent: t(`models.${m.id}.what`) }));
    button.setAttribute("aria-pressed", open === m.id);
    if (r && r.state !== "error" && !(r.state === "done" && p == null)) {
      const fill = el("div", { className: "fill " + cls });
      if (p != null) { fill.style.left = Math.min(p, .5) * 100 + "%"; fill.style.width = Math.abs(p - .5) * 100 + "%"; }
      button.append(el("div", { className: "scale" }, el("div", { className: "track " + cls }, fill, el("div", { className: "mid" })),
        el("div", { className: "ends" }, el("span", { textContent: t("human") }), el("span", { textContent: t("ai") }))));
    }
    return el("div", { className: `model${open === m.id ? " open" : ""}${ready ? "" : " off"}${r?.state === "running" ? " running" : ""}` }, box, button);
  }));
}

// ---------------------------------------------------------------- view of the opened model
function facts(m) {
  const parts = [];
  if (m.metrics) parts.push(t("metrics", { list: Object.entries(m.metrics).map(([d, v]) => `${t("domains." + d)} ${num(v, 2)}`.trim()).join(", ") }));
  const node = el("p", { className: "facts" }, parts.join(" "));
  if (m.paper) node.append(parts.length ? " " : "", el("a", { href: m.paper, target: "_blank", rel: "noopener", textContent: t("paper") }));
  return node;
}

function renderInside() {
  const m = models.find(x => x.id === open), root = $("inside");
  if (!m) return root.replaceChildren();
  root.className = "inside " + (m.id === "depth" ? "depth" : "other");
  const wrap = el("div", { className: "wrap" });
  if (m.id === "depth") {
    wrap.append(depthView.node);
  } else {
    wrap.append(el("h2", { textContent: m.name }), el("p", { className: "lead", textContent: t(`models.${m.id}.lead`) }));
    if (m.state === "planned") wrap.append(el("p", { className: "facts", textContent: t("planned") }));
    if (m.id === "sgg-atd" && m.state !== "missing") wrap.append(...renderMasked(run.text, run.results[m.id]?.result));
  }
  if (m.state === "missing") wrap.append(el("p", { className: "facts", textContent: t("missingFiles", { f: m.missing.join(", ") }) }));
  wrap.append(facts(m));
  root.replaceChildren(wrap);
  if (m.id === "depth") depthView.render();
}

function render() { renderForm(); renderModels(); renderInside(); }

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
    renderForm(); renderModels();
    if (open === id && id !== "depth") renderInside();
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
        // the verdict of DEPTH appears in the list when its animation gets there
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
  const chosen = models.filter(m => m.state === "ready" && !off.has(m.id)).map(m => m.id);
  run = { text: text.value, results: Object.fromEntries(chosen.map(id => [id, { state: "running" }])) };
  depthView.reset();
  if (!chosen.includes(open)) open = chosen[0];
  render();
  chosen.forEach(id => analyze(id, mine));
  $("inside").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth", block: "start" });
};
text.oninput = () => {
  if (sample && text.value !== sample.text) sample = null;
  if (run.text) resetRun(); else renderForm();
};
$("sample").onchange = e => chooseSample(samples.find(s => s.id === e.target.value) ?? null);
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
