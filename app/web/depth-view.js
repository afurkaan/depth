// The DEPTH view. Every value drawn here comes from the running model: the server sends one readout per
// layer as soon as that layer has finished, and the page shows them at a pace the eye can follow.
// A text longer than the model reads at once arrives in parts, which are shown one after the other.
import { chance, confidence, el, gauge, num, t, tone, values, verdict } from "./i18n.js";

const ROW = 8, MIN_COLUMN = 6, LAYER_MS = 130;
const MAX_S = 14;                                   // surprisal (nats) drawn as full brightness
const RAMP = [[13, 61, 80], [35, 102, 120], [104, 168, 173], [196, 220, 200], [250, 243, 210]];
const AI = "#ff9f94", HUMAN = "#9adcb0";
const still = () => matchMedia("(prefers-reduced-motion:reduce)").matches;

function light(s) {
  const x = Math.min(1, Math.sqrt(Math.max(0, s) / MAX_S)) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(x));
  return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * (x - i)));
}
const bare = w => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "") || w;      // without punctuation around it
const css = c => `rgb(${c})`;
const svg = (tag, attrs, text) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text != null) n.textContent = text;
  return n;
};

export class DepthView {
  constructor() {
    this.node = el("div");
    this.resize = new ResizeObserver(() => { if (this.canvas) this.draw(); });
    this.reset();
  }

  reset() {
    cancelAnimationFrame(this.frame);
    Object.assign(this, { parts: [], k: 0, final: null, finished: false, text: "", playing: false, hot: null, onEnd: null });
    if (this.node.isConnected) this.render();
  }

  // -------------------------------------------------------------- the part on screen
  get part() { return this.parts[this.k]; }
  get info() { return this.part?.info ?? null; }
  get layers() { return this.part?.layers ?? []; }
  get result() { return this.part?.result ?? null; }
  get words() { return this.part?.words ?? []; }
  get clock() { return this.part?.clock ?? 0; }
  set clock(v) { if (this.part) this.part.clock = v; }
  get L() { return this.info?.layers ?? 32; }

  // -------------------------------------------------------------- data from the server
  push(e, text, onEnd) {
    const part = this.parts[e.part];
    if (e.type === "parts") {
      this.text = text; this.read = e;
      this.parts = e.spans.map(span => ({ span, info: null, layers: [], words: [], result: null, clock: 0, picked: null, auto: true }));
      this.playing = true; this.last = null;
      this.render();
      this.frame = requestAnimationFrame(n => this.tick(n));
    } else if (e.type === "words") {
      part.info = e;
      part.words = e.spans.map(([a, b]) => text.slice(a, b));
      part.picked = this.firstExample(part);
      if (part === this.part) this.render();
    } else if (e.type === "layer") {
      part.layers[e.layer] = e;
    } else if (e.type === "part") {
      part.result = e;
      // keep the word chosen at the start unless a clearer one exists and the reader has not got far yet
      if (part.auto && (part !== this.part || this.shown < 12)) part.picked = this.goodExample(part) ?? part.picked;
    } else if (e.type === "result") {
      this.final = e; this.onEnd = onEnd;
    }
  }

  // -------------------------------------------------------------- time
  /** The first part is shown slowly, later ones only as fast as they can be followed. */
  get intro() { return this.k && !this.finished ? 200 : 1100; }
  get outro() { return this.k && !this.finished ? 500 : 1700; }
  get end() { return this.intro + (this.L + 1) * LAYER_MS + this.outro; }
  /** Last layer shown, -1 before the first one. */
  get shown() { return Math.min(this.L, this.layers.length - 1, Math.floor((this.clock - this.intro) / LAYER_MS)); }
  /** The text was too short for the model to run at all. */
  get nothing() { return !!this.result && this.layers.length <= this.L; }
  get step() {
    if (this.nothing) return 3;
    if (this.clock < this.intro) return 0;
    if (this.shown < this.L) return 1;
    return this.clock >= this.end && this.result ? 3 : 2;
  }
  /** The verdict is on the page: after the last part, and not while a single text is played again. */
  get decided() { return this.finished && !(this.parts.length === 1 && this.playing); }

  tick(now) {
    const dt = this.last ? Math.min(300, now - this.last) : 0;
    this.last = now;
    if (this.playing && this.info) {
      if ((still() && !this.finished && this.result) || this.nothing) this.clock = this.end;
      // never run ahead of the model
      let next = Math.min(this.clock + dt, this.intro + this.layers.length * LAYER_MS + (this.layers.length > this.L ? this.outro + LAYER_MS : 0));
      if (!this.result) next = Math.min(next, this.end - 1);
      this.clock = Math.max(this.clock, Math.min(next, this.end));
      if (this.clock >= this.end && this.result) {
        if (this.finished) { this.playing = false; return this.render(); }
        if (this.k < this.parts.length - 1) { this.k++; this.hot = null; this.render(); }
        else if (this.final) return this.finish();
      }
      this.draw();
    }
    this.frame = requestAnimationFrame(n => this.tick(n));
  }

  finish() {
    this.playing = false; this.finished = true;
    this.k = 0;
    for (const p of this.parts) p.clock = 1e9;
    const done = this.onEnd; this.onEnd = null;
    done?.();
    this.render();
  }

  play() {
    cancelAnimationFrame(this.frame);
    this.last = null; this.playing = true;
    this.frame = requestAnimationFrame(n => this.tick(n));
  }
  replay() { this.clock = 0; this.play(); this.render(); }

  show(k) {
    cancelAnimationFrame(this.frame);
    this.playing = false; this.k = k; this.hot = null; this.clock = 1e9;
    this.render();
  }

  /** Before the model has finished: a long word seen earlier in the text is likely to be guessed in the end. */
  firstExample({ words, info }) {
    const plain = words.map(w => w.replace(/\W+$/, "").toLowerCase());
    const ok = plain.map((w, i) => i).filter(i => info.scored[i] && /^[a-z]{4,}$/.test(plain[i]));
    const long = l => l.reduce((a, b) => a == null || plain[b].length > plain[a].length ? b : a, null);
    return long(ok.filter(i => plain.indexOf(plain[i]) < i)) ?? long(ok);
  }

  /** A word the model misses at first and gets right at the end; the latest one to settle. */
  goodExample({ words, info, layers, result }) {
    let best = null;
    words.forEach((w, i) => {
      const guess = layers.at(-1)?.guesses[i]?.trim(), d = result.depth[i];
      if (guess && d != null && info.scored[i] && guess.length > 3 && bare(w) === guess && (best == null || d > result.depth[best])) best = i;
    });
    return best;
  }

  // -------------------------------------------------------------- page structure
  render() {
    const idle = !this.info, over = this.decided;
    this.node.className = "analysis" + (idle ? " idle" : "");
    this.steps = t("depth.steps").map(s => el("li", { textContent: s }));
    this.big = el("p", { className: "big" });
    this.reading = el("div", { className: "reading", onscroll: () => this.fade() });
    this.canvas = el("canvas");
    this.tag = el("span", { className: "tag" });
    this.heat = el("div", { className: "heat" }, this.tag, this.canvas);
    this.axis = el("div", { className: "axis" });
    this.axis.style.height = (this.L + 1) * ROW + "px";
    this.profile = el("div", { className: "prof" });
    this.wordTitle = el("h3");
    this.ladder = el("div", { className: "ladder" });
    this.revealed = null;

    const head = el("div", { className: "head" },
      el("div", {}, el("h2", { textContent: t("depth.prediction") }), this.big),
      el("div", {}, gauge(over ? this.final.p_ai : null, !over), over ? this.facts() : null));

    const stops = Array.from({ length: 9 }, (_, i) => css(light(MAX_S * i / 8))).join(",");
    const ramp = el("i", { className: "ramp" }); ramp.style.background = `linear-gradient(90deg,${stops})`;
    const all = this.result?.sentences ?? [];
    this.marksKey = el("p", { className: "marks-key" }, el("mark", { textContent: t("depth.sentence") }),
      t("depth.marked", { a: all.filter(s => s.marked).length, b: all.length }));

    this.slider = el("input", { type: "range", min: 0, max: this.L, id: "layer", value: 0 });
    this.layerLabel = el("label", { htmlFor: "layer" });
    this.slider.oninput = () => {
      this.playing = false;
      this.clock = +this.slider.value >= this.L && this.result ? 1e9 : this.intro + (+this.slider.value + .5) * LAYER_MS;
      this.draw();
    };
    this.toggle = el("button", { type: "button", onclick: () => {
      if (this.clock >= this.end) return this.replay();
      if (this.playing) { this.playing = false; this.draw(); } else this.play();
    } });

    const line = (colour, key, style) => { const i = el("i"); i.style.borderTop = `3px ${style} ${colour}`; return el("span", {}, i, t("depth." + key)); };
    const m = this.result, layer = d => d == null ? null : t("depth.atLayer", { l: num(d * this.L, 1) });
    this.node.replaceChildren(head, el("ol", { className: "steps" }, ...this.steps),
      ...this.parts.length > 1 ? [this.partBar()] : [], this.reading, this.marksKey,
      el("div", { className: "row" }, el("h3", { textContent: t("depth.heat") }), el("div", { className: "keys" }, t("depth.low"), ramp, t("depth.high"))),
      el("div", { className: "map" }, this.axis, this.heat),
      el("div", { className: "controls" }, this.toggle, this.slider, this.layerLabel),
      el("div", { className: "panels" },
        el("section", {}, this.wordTitle, this.ladder),
        el("section", {}, el("h3", { textContent: t("depth.profile") }), el("div", { className: "keys lines" }, line("#fff", "thisText", "solid"), line(HUMAN, "humanAvg", "dashed"), line(AI, "aiAvg", "dashed")), this.profile,
          this.step === 3 && m ? values([t("depth.meanDepth"), layer(m.mean_depth)], [t("depth.humanDepth"), layer(this.info.depths.human)]) : null)));
    if (!idle) this.buildReading();
    this.canvas.onmousemove = e => this.hover(this.wordAt(e), "map");
    this.canvas.onmouseleave = () => this.hover(null);
    this.canvas.onclick = e => this.pick(this.wordAt(e));
    this.resize.disconnect(); this.resize.observe(this.node);
    this.draw();
  }

  /** Values next to the verdict: about the whole text, then what is known about the example. */
  facts() {
    const s = this.sample;
    return values([`${t("auroc")} (MAGE)`, this.auroc == null ? null : num(this.auroc, 2)],
      ...(s ? [[t("truth"), s.ai && s.generator ? `${t("ai")}, ${s.generator}` : t(s.ai ? "ai" : "human")], [t("source"), s.source]] : []));
  }

  partBar() {
    const { words_read: read, words } = this.read, p = this.result?.p_ai;
    return el("div", { className: "parts" }, el("span", { textContent: t("depth.part") }),
      ...this.parts.map((part, i) => {
        const p = part.result?.p_ai;
        const b = el("button", { type: "button", textContent: i + 1, disabled: !this.finished, onclick: () => this.show(i),
          className: p != null && (this.finished || i < this.k) ? tone(p) : "" });
        b.setAttribute("aria-pressed", i === this.k);
        return b;
      }),
      this.finished ? el("strong", { textContent: p == null ? t("noScore") : `${t(verdict(p))}, ${confidence(p)}`, className: p == null ? "" : tone(p) }) : null,
      read < words ? el("span", { className: "cut", textContent: t("depth.cut", { a: num(read, 0), b: num(words, 0) }) }) : null);
  }

  buildReading() {
    const marked = (this.result?.sentences ?? []).filter(s => s.marked);
    const starts = new Set(marked.map(s => s.start)), ends = new Set(marked.map(s => s.end));
    let at = this.part.span[0], box = this.reading;
    this.spans = this.info.spans.map(([a, b], i) => {
      box.append(this.text.slice(at, a)); at = b;
      if (starts.has(a)) this.reading.append(box = el("mark"));
      const s = el("span", { textContent: this.text.slice(a, b), onmouseenter: () => this.hover(i, "text"), onmouseleave: () => this.hover(null), onclick: () => this.pick(i) });
      box.append(s);
      if (ends.has(b)) box = this.reading;
      return s;
    });
  }

  wordAt(e) {
    const b = this.canvas.getBoundingClientRect();
    return this.words.length ? Math.max(0, Math.min(this.words.length - 1, Math.floor((e.clientX - b.left) / b.width * this.words.length))) : null;
  }
  hover(i, from) {
    if (this.hot === i) return;
    this.hot = i;
    this.draw();
    if (i != null) this.reveal(i, from);
  }
  pick(i) { this.part.picked = i; this.part.auto = false; this.draw(); }

  /** Bring a word into view in the text and in the map, without moving the page. */
  reveal(i, from) {
    const s = this.spans?.[i];
    if (!s) return;
    if (from !== "text") {
      const box = this.reading, y = s.getBoundingClientRect().top - box.getBoundingClientRect().top;
      if (y < 6 || y > box.clientHeight - 38) box.scrollTop += y - box.clientHeight / 2 + 14;
    }
    if (from !== "map" && this.column) {
      const x = (i + .5) * this.column, box = this.heat;
      if (x < box.scrollLeft + 30 || x > box.scrollLeft + box.clientWidth - 30) box.scrollLeft = x - box.clientWidth / 2;
    }
  }

  /** Soften the lower edge of the text while there is more to scroll to. */
  fade() { const b = this.reading; b.classList.toggle("more", b.scrollHeight - b.clientHeight - b.scrollTop > 4); }

  // -------------------------------------------------------------- drawing one moment
  draw() {
    const idle = !this.info, step = idle ? -1 : this.step, shown = idle ? -1 : this.shown, over = this.decided;
    this.steps.forEach((li, i) => li.className = over ? i === 3 ? "on" : "past" : i === step ? "on" : i < step ? "past" : "");
    const p = this.final?.p_ai;
    this.big.className = "big" + (over && p != null ? " " + tone(p) : " wait");
    if (over && p != null) this.big.replaceChildren(t(verdict(p)), el("span", { textContent: `${t("confidence")} ${confidence(p)}` }));
    else this.big.textContent = over ? t("depth.tooShort") : step < 1 ? t("depth.reading") : step === 1 ? t("depth.layer", { l: Math.max(0, shown) }) : t("depth.deciding");
    const l = Math.max(0, shown);
    this.slider.value = l;
    this.layerLabel.textContent = t("depth.layer", { l });
    this.toggle.textContent = t(!idle && this.clock >= this.end ? "depth.replay" : this.playing || idle ? "depth.pause" : "depth.play");

    const picked = this.part?.picked, focus = this.hot ?? picked;
    this.drawReading(shown, step, focus);
    this.fade();
    this.drawMap(shown, step, focus);
    this.drawAxis(shown, step);
    this.drawProfile(shown);
    this.drawWord(shown, step, focus);
    if (picked != null && this.hot == null && this.revealed !== this.spans?.[picked] && this.column) {
      this.revealed = this.spans[picked];
      this.reveal(picked);
    }
  }

  /** While the layers run, words are coloured by their surprisal; at the end the marked sentences are shown. */
  drawReading(shown, step, focus) {
    const atEnd = step === 3, found = this.result?.sentences.some(s => s.marked);
    this.reading.classList.toggle("marks", atEnd);
    this.marksKey.style.visibility = atEnd && found ? "" : "hidden";
    if (!this.info) return;
    const read = shown >= 0 || atEnd ? this.words.length : Math.ceil(this.clock / (this.intro * .85) * this.words.length);
    const row = atEnd ? null : this.layers[shown]?.surprisal;
    this.spans.forEach((s, i) => {
      const v = row?.[i], c = v == null ? null : light(v);
      s.style.background = c ? css(c) : "";
      s.style.color = c && c[0] + c[1] + c[2] > 380 ? "#0c2a38" : "";
      s.className = (i === focus ? "hot" : "") + (i >= read ? " unread" : "");
    });
  }

  drawMap(shown, step, focus) {
    const n = this.words.length, L = this.L, room = this.heat.clientWidth, h = (L + 1) * ROW, dpr = devicePixelRatio || 1;
    if (!room) return;
    const w = Math.max(room, n * MIN_COLUMN), cw = this.column = n ? w / n : 0, c = this.canvas;
    c.width = w * dpr; c.height = h * dpr; c.style.width = w + "px"; c.style.height = h + "px";
    const g = c.getContext("2d");
    g.scale(dpr, dpr);
    g.fillStyle = "#082a39"; g.fillRect(0, 0, w, h);
    this.tag.hidden = !n || focus == null;
    if (!n) return;
    for (let l = 0; l <= shown; l++) {
      const row = this.layers[l].surprisal;
      for (let i = 0; i < n; i++) {
        if (row[i] == null) continue;
        g.globalAlpha = this.info.scored[i] ? 1 : .45;
        g.fillStyle = css(light(row[i]));
        g.fillRect(i * cw, l * ROW, cw - 1, ROW);
      }
    }
    g.globalAlpha = 1;
    if (step === 1 && shown >= 0) { g.fillStyle = "#fff"; g.fillRect(0, (shown + 1) * ROW - 2, w, 2); }
    if (focus == null) return;
    const x = focus * cw - .5, wide = Math.max(cw, 5);
    g.strokeStyle = "#04202b"; g.lineWidth = 6; g.strokeRect(x, 1, wide, h - 2);
    g.strokeStyle = "#fff"; g.lineWidth = 2.5; g.strokeRect(x, 1.25, wide, h - 2.5);
    this.tag.textContent = bare(this.words[focus]);
    const half = this.tag.offsetWidth / 2, mid = x + wide / 2, left = Math.max(0, Math.min(w - 2 * half, mid - half));
    this.tag.style.left = left + "px";
    this.tag.style.setProperty("--tip", Math.max(9, Math.min(2 * half - 9, mid - left)) + "px");
  }

  drawAxis(shown, step) {
    const place = (l, cls) => { const s = el("span", { textContent: l, className: cls }); s.style.top = (l + .5) * ROW + "px"; return s; };
    const now = step === 1 && shown >= 0 ? shown : null;
    this.axis.replaceChildren(...[0, 1, 2, 3, 4].map(k => k * this.L / 4).filter(l => now == null || Math.abs(l - now) > 2).map(l => place(l, "")),
      ...(now == null ? [] : [place(now, "now")]));
  }

  drawProfile(shown) {
    const L = this.L, w = this.profile.clientWidth, h = 250, left = 26, bottom = 40;
    if (!w) return;
    const root = svg("svg", { viewBox: `0 0 ${w} ${h}`, height: h, role: "img", "aria-label": t("depth.profile") });
    this.profile.replaceChildren(root);
    if (!this.info) return;
    const own = this.layers.slice(0, shown + 1).map(e => {
      const v = e.surprisal.filter((s, i) => s != null && this.info.scored[i]);
      return v.reduce((a, b) => a + b, 0) / Math.max(1, v.length);
    });
    // before the result arrives only word means are known; the averages are per token, so scale them alike
    const { human, machine } = this.info.profiles, exact = this.result?.profile;
    const mine = exact?.[0] != null ? exact.slice(0, shown + 1) : own.map(v => v * this.info.scored.filter(Boolean).length / Math.max(1, this.info.tokens - 6));
    const max = Math.max(...human, ...machine, ...mine) * 1.04;
    const x = l => left + 6 + l / L * (w - left - 14), y = v => 8 + (1 - v / max) * (h - bottom - 8);
    const label = { fill: "#a6c6cb", "font-size": 14 };
    for (let v = 0; v < max; v += 2)
      root.append(svg("line", { x1: left, x2: w, y1: y(v), y2: y(v), stroke: v ? "#1d485b" : "#3b6a7c" }), svg("text", { ...label, x: left - 8, y: y(v) + 5, "text-anchor": "end" }, v));
    for (let l = 0; l <= L; l += L / 4) root.append(svg("text", { ...label, x: x(l), y: h - bottom + 19, "text-anchor": "middle" }, l));
    root.append(svg("text", { ...label, x: x(L / 2), y: h - 3, "text-anchor": "middle" }, t("depth.layerAxis")));
    const path = v => v.map((s, l) => `${l ? "L" : "M"}${x(l).toFixed(1)},${y(s).toFixed(1)}`).join("");
    for (const [v, colour] of [[human, HUMAN], [machine, AI]])
      root.append(svg("path", { d: path(v), fill: "none", stroke: colour, "stroke-width": 2, "stroke-dasharray": "5 4" }));
    if (mine.length) {
      root.append(svg("path", { d: path(mine), fill: "none", stroke: "#fff", "stroke-width": 3, "stroke-linejoin": "round" }));
      root.append(svg("circle", { cx: x(mine.length - 1), cy: y(mine.at(-1)), r: 4.5, fill: "#fff" }));
    }
  }

  /** What the model expects in place of the word at every fourth layer, and where the word's depth lies between them. */
  drawWord(shown, step, focus) {
    const word = this.words[focus], L = this.L;
    this.wordTitle.textContent = word ? t("depth.wordTitle", { w: bare(word) }) : t("depth.wordTitleEmpty");
    const rows = [el("div", { className: "names" }, el("span", { textContent: t("depth.layerAxis") }), el("span", { textContent: t("depth.guess") }), el("span", { textContent: t("depth.chance") }))];
    const d = step === 3 && this.info?.scored[focus] ? this.result?.depth[focus] : null, at = d == null ? null : d * L;
    for (let l = 0; l <= L; l += L / 8) {
      const e = l <= shown && word != null ? this.layers[l] : null, guess = e?.guesses[focus], s = e?.surprisal[focus];
      const bar = el("span", { className: "chance" });
      if (s != null) {
        const p = Math.exp(-s), fill = el("i"), track = el("span", { className: "track" }, fill);
        fill.style.width = p * 100 + "%";
        bar.append(track, el("b", { textContent: chance(p) }));
      }
      const hit = guess?.trim() && bare(word).startsWith(guess.trim());
      rows.push(el("div", { className: e ? "" : "later" }, el("span", { textContent: l }),
        el("span", { className: "guess" + (hit ? " hit" : ""), textContent: guess == null ? "" : guess.trim() || t("depth.blank") }), bar));
      if (at != null && at >= l && at < l + L / 8)
        rows.push(el("div", { className: "settled" }, el("span", { textContent: num(at, 1) }), el("span", { textContent: t("depth.wordDepth") }),
          el("span", { textContent: `${t("depth.humanAvg")} ${num(this.info.depths.human * L, 1)}` })));
    }
    if (at == null) rows.push(el("div", { className: "settled none" }, el("span"), el("span", { textContent: step === 3 && word ? t("depth.notScored") : "" })));
    this.ladder.replaceChildren(...rows);
  }
}
