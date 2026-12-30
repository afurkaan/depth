import { el, t, values } from "./i18n.js";

/** The text with its masked words, each with ALBERT's prediction where that was wrong. */
export function renderMasked(text, result) {
  const node = el("div", { className: "masked" });
  let at = 0, right = 0;
  for (const m of [...result.masked].sort((a, b) => a.start - b.start)) {
    const word = text.slice(m.start, m.end), hit = m.guess === word.toLowerCase();
    right += hit;
    node.append(text.slice(at, m.start),
      el("span", { className: "gap" + (hit ? " hit" : "") }, el("b", { textContent: word }), hit ? null : el("em", { textContent: m.guess })));
    at = m.end;
  }
  node.append(text.slice(at));
  return [values([t("sgg.count"), `${result.masked.length} / ${result.keywords.length}`], [t("sgg.right"), `${right} / ${result.masked.length}`]), node,
    el("p", { className: "keys" }, el("span", {}, el("i", { className: "box hit" }), t("sgg.hit")), el("span", {}, el("i", { className: "box" }), t("sgg.miss")))];
}
