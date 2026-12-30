import { DepthView } from "./depth-view.js";
import { renderMasked } from "./sgg-view.js";
import { renderAuthors, renderMagret, renderSentences } from "./more-views.js";
import { chance, el, gauge, lang, num, percent, setLang, t, tone, values, verdict } from "./i18n.js";

const $ = id => document.getElementById(id);
const text = $("text");
const DATASETS = ["mage", "fresh", "raid", "detectrlx", "ghostbuster"];
let families = [], detectors = {}, samples = [], sample = null, offline = false;
let run = { text: "", results: {} };              // results[detector] = {state: running | done | error, result, stored, progress}
let ticket = 0;                                   // a newer run cancels an older one
const chosen = {};                                // method -> version
const opened = new Set(), prompts = {};           // fold-outs the reader has opened; MAGRET prompts by task
const views = { gpt2: new DepthView("GPT-2-XL", 48), llama2: new DepthView("Llama-2-7B", 32) };

// ---------------------------------------------------------------- versions
// A version is called <detector>:<name>. One detector is one pass over the text and answers for all its versions.
const versions = f => f.groups.flatMap(g => g.options);
const current = f => versions(f).find(o => o.id === chosen[f.id]) ?? versions(f).find(o => o.default) ?? versions(f)[0];
const detectorOf = o => o.id.slice(0, o.id.indexOf(":"));
const readerOf = o => detectorOf(o).replace("-logit", "");                       // whose layers the DEPTH view draws
const answer = o => run.results[detectorOf(o)]?.result?.versions?.[o.id.slice(o.id.indexOf(":") + 1)];
const loaded = d => ["ready", "paused"].includes(detectors[d]?.state);
/** Can the detector answer without a long wait? The example texts have stored answers. */
const quick = d => loaded(d) && !detectors[d].slow || !!sample?.stored.includes(d);

/** Gets the answer of a version, unless it is there or on its way. */
function want(o) {
  for (const d of new Set([readerOf(o), detectorOf(o)]))
    if (run.text && !run.results[d] && quick(d)) analyze(d, ticket);
}
const wantAll = () => families.forEach(f => want(current(f)));

function picker(f) {
  if (versions(f).length < 2) return null;
  const now = current(f), id = "pick-" + f.id;
  const select = el("select", { id }, ...f.groups.map(g => el("optgroup", { label: g[lang] },
    ...g.options.map(o => el("option", { value: o.id, textContent: o[lang], selected: o === now })))));
  select.onchange = () => {
    chosen[f.id] = select.value;
    want(current(f));
    render();
    $(id)?.focus();
  };
  return el("label", { className: "pick" }, el("span", { textContent: t("version") }), select);
}

// ---------------------------------------------------------------- texts and form
function chooseSample(s) {
  sample = s;
  text.value = s ? s.text : "";
  text.scrollTop = 0;
  if (s?.task) {                                     // a text of MAGRET's test set: its own task and prompt
    chosen.magret = `magret-${s.task}:magret`;
    chosen.seqxgpt = `seqxgpt:${s.task}`;
    prompts[s.task] = s.prompt;
  }
  resetRun();
}

function resetRun() {
  ticket++;
  run = { text: "", results: {} };
  Object.values(views).forEach(v => v.reset());
  render();
}

const wordCount = () => (text.value.match(/\S+/g) || []).length;

function looksEnglish(s) {
  const words = s.toLowerCase().match(/\p{L}+/gu) || [];
  if (words.length < 12) return !/[ğşıçöü]/i.test(s);
  const common = new Set("the of and to in a is that it for was on are as with be he she they i you his her at by this had not or from but have an which we my".split(" "));
  return words.filter(w => common.has(w)).length / words.length > 0.12;
}

function sampleButton(s) {
  return el("button", { type: "button", onclick: () => chooseSample(s), textContent: t("topics." + s.id) ?? s.id, ariaPressed: s === sample });
}

function renderForm() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach(n => n.textContent = t(n.dataset.t));
  document.querySelectorAll("[data-ph]").forEach(n => n.placeholder = t(n.dataset.ph));
  document.querySelectorAll("[data-lang]").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  text.setAttribute("aria-label", t("text"));

  const n = wordCount(), busy = Object.entries(run.results).some(([d, r]) => r.state === "running" && !detectors[d].slow);
  const answers = families.some(f => quick(detectorOf(current(f))));
  const loading = !offline && !answers && (!families.length || Object.values(detectors).some(d => d.state === "loading"));
  $("count").textContent = n ? t("words", { n }) : "";
  $("go").disabled = busy || !n || !answers;
  $("go").textContent = t(busy ? "running" : loading ? "loading" : "analyze");
  const note = offline ? "offline" : n && !answers && !loading ? "noModel" : n && !looksEnglish(text.value) ? "notEnglish" : n && n < 65 ? "short" : null;
  $("note").hidden = !note;
  $("note").textContent = note ? t(note) : "";
}

function renderSamples() {
  const own = samples.filter(s => !s.task), magret = samples.filter(s => s.task);
  $("samples").replaceChildren(...own.map(sampleButton), ...(magret.length ? [el("h3", { textContent: t("samplesMagret") }), ...magret.map(sampleButton)] : []));
}

// ---------------------------------------------------------------- DEPTH, the main view
function renderStage() {
  const f = families.find(x => x.id === "depth"), root = $("stage");
  root.hidden = !run.text || !f;
  if (root.hidden) return root.replaceChildren();
  const o = current(f), reader = run.results[readerOf(o)], own = run.results[detectorOf(o)], view = views[readerOf(o)];
  const wrap = el("div", { className: "wrap" });
  root.replaceChildren(wrap);
  if (!reader || !own || reader.state === "error" || own.state === "error") {
    wrap.append(el("h2", { textContent: "DEPTH" }), picker(f), el("p", { className: "big wait", textContent: status(o) }), ...missingFiles(o));
    return;
  }
  Object.assign(view, { sample, picker: picker(f), stored: own.stored ? t("stored") : "",
    choice: { levels: o.levels, p: own.state === "done" ? answer(o)?.p ?? null : undefined } });
  wrap.append(view.node);
  view.render();
}

// ---------------------------------------------------------------- the other methods
/** Why a version has no result to show. */
function status(o) {
  const d = detectorOf(o), r = run.results[d];
  if (!r) return t(loaded(d) ? "notRun" : "state." + detectors[d].state);
  if (r.state === "error") return t("failed");
  if (r.state === "running") return r.progress ? t("steps", { k: r.progress.done, n: r.progress.of }) : t("running1");
  return t(r.result?.needs_prompt ? "needsPrompt" : "noScore");
}
const missingFiles = o => detectors[detectorOf(o)].state === "missing" && !run.results[detectorOf(o)]
  ? [el("p", { className: "hint", textContent: t("missingFiles", { f: detectors[detectorOf(o)].missing.join(", ") }) })] : [];

/** Test results: AUROC on the common test sets, or what the paper's method reached on its own. */
function scores(o) {
  const own = !o.auroc && o.own, of = own ? own.values : o.auroc;
  if (!of || !Object.keys(of).length) return null;
  return el("div", { className: "scores" }, el("h4", { textContent: t("metrics." + (own ? own.metric : "AUROC")) }),
    values(...Object.entries(of).map(([d, v]) => [t("domains." + d) ?? d, num(v, 3)])));
}

function fold(key, title, ...content) {
  const box = el("details", { open: opened.has(key) }, el("summary", { textContent: title }), ...content);
  box.ontoggle = () => { box.open ? opened.add(key) : opened.delete(key); };
  return box;
}

/** A detector that takes minutes starts only on request; MAGRET also needs the prompt behind the text. */
function liveForm(o) {
  const d = detectorOf(o), task = d.startsWith("magret-") ? d.slice(7) : null, ask = task && task !== "squad";
  if (!detectors[d].slow || !loaded(d) || run.results[d]?.state === "running") return null;
  const field = ask ? el("textarea", { rows: 3, maxLength: 2000, value: prompts[task] ?? "", oninput: () => { prompts[task] = field.value; } }) : null;
  return el("form", { className: "live", onsubmit: e => {
    e.preventDefault();
    analyze(d, ticket, { live: true, prompt: ask ? field.value : "" });
    render();
  } }, ask ? el("label", {}, el("span", { textContent: t("prompt." + task) }), field) : null,
  el("button", { type: "submit", textContent: t("live") }), el("span", { textContent: [task === "squad" ? t("prompt.squad") : "", t("liveTime", { m: detectors[d].slow })].join(" ") }));
}

function row(f) {
  const o = current(f), d = detectorOf(o), r = run.results[d], a = answer(o), p = r?.state === "done" ? a?.p : null, link = o.link ?? f.link;
  const who = el("div", { className: "who" }, el("h3", { textContent: f.name[lang] ?? f.name }), el("p", { textContent: t("methods." + f.id) ?? "" }),
    link ? el("a", { href: link, target: "_blank", rel: "noopener", textContent: t("paper") }) : null, picker(f));
  const out = el("div", { className: "out" });
  if (p == null) out.append(el("span", { textContent: status(o) }));
  else if (a.sentences) out.append(el("b", { textContent: t("sentences.count", { n: a.sentences.length, k: a.sentences.filter(s => s.marked).length }) }));
  else out.append(el("b", { className: tone(p, o.levels), textContent: t(verdict(p, o.levels)) }), el("span", { textContent: chance(p) }));
  if (r?.stored) out.append(el("span", { className: "stored", textContent: t("stored") }));

  const li = el("li", { className: r || quick(d) ? "" : "off" }, who, out, a?.sentences ? el("span") : gauge(p, o.levels, r?.state === "running"), scores(o));
  if (p != null) {
    if (f.id === "sgg-atd") li.append(fold(f.id, t("sgg.open"), ...renderMasked(run.text, r.result)));
    if (a.sentences) li.append(fold(f.id, t("sentences.open"), ...renderSentences(run.text, a.sentences)));
    if (a.authors) li.append(f.id === "magret" ? fold(f.id, t(r.result.rewrites ? "magret.open" : "magret.openAuthors"), ...renderMagret(a, r.result))
      : fold(f.id, t("magret.openAuthors"), renderAuthors(a.authors)));
  }
  const extra = [liveForm(o), ...(r ? [] : missingFiles(o))].filter(Boolean);
  if (extra.length) li.append(el("div", { className: "extra" }, ...extra));
  return li;
}

/** Every version with its result for this text and its test results. */
function allVersions() {
  const all = families.flatMap(versions), show = opened.has("all");
  const box = el("details", { className: "all", open: show }, el("summary", {}, el("h2", { textContent: t("all.open") }), el("span", { textContent: t("all.count", { n: all.length }) })));
  box.ontoggle = () => { if (box.open !== opened.has("all")) { box.open ? opened.add("all") : opened.delete("all"); renderMethods(); } };
  if (!show) return box;
  const best = Object.fromEntries(DATASETS.map(d => [d, Math.max(...all.map(o => o.auroc?.[d] ?? 0))]));
  const line = o => {
    const a = answer(o), p = run.results[detectorOf(o)]?.state === "done" ? a?.p : null, bar = el("i");
    if (p != null) bar.style.width = p * 100 + "%";
    return el("tr", {}, el("th", { scope: "row", textContent: o[lang] }),
      el("td", { className: "p" }, p == null ? el("span", { textContent: status(o) }) : el("span", { className: "track" }, bar), p == null ? null : el("b", { textContent: percent(p) })),
      el("td", {}, p == null || a.sentences ? "" : el("b", { className: tone(p, o.levels), textContent: t(verdict(p, o.levels)) })),
      ...DATASETS.map(d => el("td", { className: "n" + (o.auroc?.[d] === best[d] ? " best" : ""), textContent: o.auroc?.[d] == null ? "" : num(o.auroc[d], 3) })),
      el("td", { className: "n", textContent: o.own ? Object.values(o.own.values).map(v => num(v, 3)).join(" / ") : "", title: o.own ? `${t("metrics." + o.own.metric)}: ${Object.keys(o.own.values).map(d => t("domains." + d)).join(" / ")}` : "" }));
  };
  const heads = [t("version"), t("all.chance"), t("all.verdict"), ...DATASETS.map(d => t("domains." + d)), t("all.own")];
  box.append(el("p", { className: "hint", textContent: t("all.note") }),
    el("button", { type: "button", className: "second", textContent: t("all.run"), onclick: () => { all.forEach(want); render(); } }),
    el("div", { className: "scroll" }, el("table", { className: "versions" },
      el("thead", {}, el("tr", {}, ...heads.map(h => el("th", { scope: "col", textContent: h })))),
      ...families.flatMap(f => f.groups.map(g => el("tbody", {},
        el("tr", { className: "group" }, el("th", { colSpan: heads.length, scope: "colgroup" }, el("b", { textContent: f.name[lang] ?? f.name }), g[lang] ? ` ${g[lang]}` : "")),
        ...g.options.map(line)))))));
  return box;
}

function renderMethods() {
  const root = $("methods");
  root.hidden = !run.text;
  if (root.hidden) return root.replaceChildren();
  root.replaceChildren(el("div", { className: "wrap" }, el("h2", { textContent: t("baselines") }), el("p", { className: "hint", textContent: t("rule") }),
    el("ul", {}, ...families.filter(f => f.id !== "depth").map(row)), allVersions()));
}

function render() { renderForm(); renderSamples(); renderStage(); renderMethods(); }

// ---------------------------------------------------------------- running the models
/** Python counts code points, JavaScript UTF-16 units: shift positions in texts that contain emoji and the like. */
function positionFixer(s) {
  if (!/[\ud800-\udbff]/.test(s)) return e => e;
  const at = [0];
  for (const c of s) at.push(at.at(-1) + c.length);
  const pair = ([a, b]) => [at[a], at[b]], move = m => { [m.start, m.end] = pair([m.start, m.end]); };
  return e => {
    if (e.spans) e.spans = e.spans.map(pair);
    if (e.keywords) e.keywords = e.keywords.map(pair);
    e.masked?.forEach(move);
    Object.values(e.versions ?? {}).forEach(v => v.sentences?.forEach(move));
    return e;
  };
}

async function analyze(d, mine, request = {}) {
  const slot = run.results[d] = { state: "running" }, fix = positionFixer(run.text), view = views[d];
  const show = change => {
    if (mine !== ticket) return;
    Object.assign(slot, change);
    renderForm(); renderMethods();
    const depth = families.find(f => f.id === "depth"), o = depth && current(depth);
    if (o && change.state && [detectorOf(o), readerOf(o)].includes(d)) renderStage();
  };
  view?.reset();
  try {
    const res = await fetch("/api/analyze", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ model: d, text: run.text, ...request }),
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
        if (e.type === "error") throw new Error(e.message);
        if (e.type === "stored") slot.stored = true;
        else if (e.type === "progress") show({ progress: e });
        else view?.push(e, run.text);
        last = e;
      }
      if (done) return show({ state: "done", result: last });
    }
  } catch (e) {
    console.error(d, e);
    if (mine === ticket) view?.reset();
    show({ state: "error" });
  }
}

$("form").onsubmit = e => {
  e.preventDefault();
  ticket++;
  Object.values(views).forEach(v => v.reset());
  run = { text: text.value, results: {} };
  wantAll();
  render();
  $("stage").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth", block: "start" });
};
text.oninput = () => {
  const edited = sample && text.value !== sample.text;
  if (edited) sample = null;
  if (run.text) resetRun(); else { renderForm(); if (edited) renderSamples(); }
};
$("clear").onclick = () => { chooseSample(null); text.focus(); };
document.querySelectorAll("[data-lang]").forEach(b => b.onclick = () => { setLang(b.dataset.lang); render(); });

async function poll() {
  try {
    const next = await (await fetch("/api/models")).json();
    const changed = offline || JSON.stringify(next) !== JSON.stringify({ families, detectors });
    offline = false;
    if (changed) { ({ families, detectors } = next); wantAll(); render(); }
  } catch { offline = true; renderForm(); }
  if (offline || Object.values(detectors).some(d => ["loading", "paused"].includes(d.state)) || Object.entries(run.results).some(([d, r]) => r.state === "running" && detectors[d].slow)) setTimeout(poll, 1500);
}

render();
fetch("/api/samples").then(r => r.json()).then(s => { samples = s; if (!text.value) chooseSample(s[0]); else render(); }).catch(() => {});
poll();
