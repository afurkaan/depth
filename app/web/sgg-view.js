import { el, t } from "./i18n.js";

/** The text with its keywords, the hidden ones shown together with ALBERT's guess. */
export function renderMasked(text, result) {
  if (!result) return [el("p", { className: "facts", textContent: t("sgg.idle") })];
  const hidden = new Map(result.masked.map(m => [m.start, m]));
  const node = el("div", { className: "masked" });
  let at = 0;
  for (const [start, end] of result.keywords) {
    node.append(text.slice(at, start));
    const m = hidden.get(start), word = text.slice(start, end);
    if (m) {
      const hit = m.guess === word.toLowerCase();
      node.append(el("span", { className: "gap" + (hit ? " hit" : "") }, el("b", { textContent: word }), hit ? null : el("em", { textContent: m.guess })));
    } else node.append(el("span", { className: "kw", textContent: word }));
    at = end;
  }
  node.append(text.slice(at));
  const right = result.masked.filter(m => m.guess === m.word.toLowerCase()).length;
  return [node,
    el("p", { className: "lead", textContent: t("sgg.count", { k: result.keywords.length, m: result.masked.length, c: right }) }),
    el("p", { className: "facts", textContent: t("sgg.legend") })];
}
