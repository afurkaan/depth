// Fold-out details of the other methods: predicted author, similarity to rewritten texts, marked sentences.
import { el, lang, num, share, t } from "./i18n.js";

const WRITERS = { llama: "Llama-2-7B", wizard: "WizardLM-2-7B", qwen: "Qwen2-7B", glm: "GLM-4-9B" };
const MEASURES = {
  jaccard1: { tr: "Ortak kelimeler", en: "Shared words" }, jaccard2: { tr: "Ortak kelime ikilileri", en: "Shared word pairs" }, bleu: { tr: "BLEU", en: "BLEU" },
  rougeL: { tr: "ROUGE-L", en: "ROUGE-L" }, cosine: { tr: "Kosinüs", en: "Cosine" }, levenshtein: { tr: "Levenshtein", en: "Levenshtein" },
};
export const writer = name => name === "human" ? t("human") : name === "machine" ? t("ai") : WRITERS[name] ?? name;

/** One bar per possible author, the likeliest first; the human is always in the list. */
export function renderAuthors(authors) {
  const all = Object.entries(authors).sort((a, b) => b[1] - a[1]);
  const shown = all.filter(([name], i) => i < 6 || name === "human");
  return el("div", { className: "authors" }, el("h4", { textContent: t("magret.authors") }),
    ...shown.map(([name, p]) => {
      const bar = el("i"); bar.style.width = p * 100 + "%";
      return el("div", { className: name === "human" ? "human" : "" }, el("span", { textContent: writer(name) }), el("span", { className: "track" }, bar), el("b", { textContent: share(p) }));
    }));
}

/** Six measures and the encoder's cosine against every rewrite. Shading compares the models within a row. */
function renderSimilarity(r) {
  const rows = r.metrics.map((m, k) => [MEASURES[m]?.[lang] ?? m, r.similarity.map(s => s[k])]);
  rows.push([t("magret.cosine"), r.encoder_cosine]);
  return el("div", { className: "scroll" }, el("table", { className: "similar" }, el("caption", { textContent: t("magret.similarity") }),
    el("thead", {}, el("tr", {}, el("th", { scope: "col", textContent: t("magret.metric") }), ...r.models.map(m => el("th", { scope: "col", textContent: writer(m) })))),
    el("tbody", {}, ...rows.map(([name, v]) => {
      const low = Math.min(...v), span = Math.max(...v) - low || 1;
      return el("tr", {}, el("th", { scope: "row", textContent: name }), ...v.map(x => {
        const cell = el("td", { textContent: num(x, 2) });
        cell.style.background = `rgb(20 88 108 / ${(.04 + .3 * (x - low) / span).toFixed(2)})`;
        return cell;
      }));
    }))));
}

export function renderMagret(version, result) {
  const parts = [renderAuthors(version.authors)];
  if (!result.rewrites) return parts;
  return [el("div", { className: "two" }, parts[0], renderSimilarity(result)), el("p", { className: "hint", textContent: t("magret.note") }),
    el("p", { className: "given" }, el("b", { textContent: t("magret.given") + ": " }), result.prompt),
    el("h4", { textContent: t("magret.rewrites") }),
    el("div", { className: "rewrites" }, ...result.models.map(m => el("article", {}, el("h5", { textContent: writer(m) }), el("p", { textContent: result.rewrites[m] }))))];
}

/** The text with its sentences; marked ones are more AI-like than 95 % of the sentences in human texts. */
export function renderSentences(text, sentences) {
  const node = el("div", { className: "masked" });
  let at = 0;
  for (const s of sentences) {
    node.append(text.slice(at, s.start), s.marked ? el("mark", { textContent: text.slice(s.start, s.end) }) : text.slice(s.start, s.end));
    at = s.end;
  }
  const rest = text.slice(at);
  if (rest.trim()) node.append(el("span", { className: "faint", textContent: rest }));
  return [node, el("p", { className: "keys" }, el("span", {}, el("i", { className: "box marked" }), t("sentences.mark")),
    rest.trim() ? el("span", { className: "faint", textContent: t("sentences.unread") }) : null)];
}
