// The DEPTH view. Every value drawn here comes from the running model: the server sends one readout per
// layer as soon as that layer has finished, and the page shows them at a pace the eye can follow.
import { confidence, el, gauge, num, t, tone, values, verdict } from "./i18n.js";

const ROW = 10, LAYER_MS = 130, WORDS_MS = 1100, PROFILE_MS = 1900;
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
  if (text) n.textContent = text;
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
    Object.assign(this, { info: null, layers: [], result: null, text: "", words: [], clock: 0, playing: false, picked: null, hot: null, onEnd: null });
    if (this.node.isConnected) this.render();
  }

  // -------------------------------------------------------------- data from the server
  push(e, text, onEnd) {
    if (e.type === "words") {
      this.info = e; this.text = text;
      this.words = e.spans.map(([a, b]) => text.slice(a, b));
      this.L = e.layers;
      this.picked = this.firstExample(); this.auto = true;
      this.clock = 0; this.playing = true; this.last = null;
      this.render();
      this.frame = requestAnimationFrame(n => this.tick(n));
    } else if (e.type === "layer") {
      this.layers[e.layer] = e;
    } else if (e.type === "result") {
      this.result = e; this.onEnd = onEnd;
      // keep the word chosen at the start unless a clearer one exists and the reader has not got far yet
      if (this.auto && this.shown < 12) this.picked = this.goodExample() ?? this.picked;
      if (still() || this.nothing) this.clock = this.end;
    }
  }

  // -------------------------------------------------------------- time
  get end() { return WORDS_MS + (this.L + 1) * LAYER_MS + PROFILE_MS; }
  /** Last layer shown, -1 before the first one. */
  get shown() { return Math.min(this.L, this.layers.length - 1, Math.floor((this.clock - WORDS_MS) / LAYER_MS)); }
  /** The text was too short for the model to run at all. */
  get nothing() { return !!this.result && this.layers.length <= this.L; }
  get step() {
    if (this.nothing) return 3;
    if (this.clock < WORDS_MS) return 0;
    if (this.shown < this.L) return 1;
    return this.clock >= this.end && this.result ? 3 : 2;
  }

  tick(now) {
    const dt = this.last ? Math.min(300, now - this.last) : 0;
    this.last = now;
    if (this.nothing) return this.finish();
    if (this.playing) {
      let next = this.clock + dt;
      // never run ahead of the model
      next = Math.min(next, WORDS_MS + this.layers.length * LAYER_MS + (this.layers.length > this.L ? PROFILE_MS + LAYER_MS : 0));
      if (!this.result) next = Math.min(next, this.end - 1);
      this.clock = Math.min(next, this.end);
      this.draw();
      if (this.clock >= this.end && this.result) return this.finish();
    }
    this.frame = requestAnimationFrame(n => this.tick(n));
  }

  finish() {
    this.playing = false;
    const done = this.onEnd; this.onEnd = null;
    done?.();
    this.render();
  }

  /** Layers named on the axis. */
  get marks() { return [0, 1, 2, 3, 4].map(k => k * (this.L ?? 32) / 4); }

  replay() { cancelAnimationFrame(this.frame); this.clock = 0; this.last = null; this.playing = true; this.render(); this.frame = requestAnimationFrame(n => this.tick(n)); }

  /** Before the model has finished: a long word seen earlier in the text is likely to be guessed in the end. */
  firstExample() {
    const plain = this.words.map(w => w.replace(/\W+$/, "").toLowerCase());
    const ok = plain.map((w, i) => i).filter(i => this.info.scored[i] && /^[a-z]{4,}$/.test(plain[i]));
    const long = l => l.reduce((a, b) => a == null || plain[b].length > plain[a].length ? b : a, null);
    return long(ok.filter(i => plain.indexOf(plain[i]) < i)) ?? long(ok);
  }

  /** A word the model misses at first and gets right at the end; the latest one to settle. */
  goodExample() {
    let best = null;
    this.words.forEach((w, i) => {
      const guess = this.layers[this.L]?.guesses[i]?.trim(), d = this.result.depth[i];
      if (guess && d != null && this.info.scored[i] && guess.length > 3 && bare(w) === guess && (best == null || d > this.result.depth[best])) best = i;
    });
    return best;
  }

  // -------------------------------------------------------------- page structure
  render() {
    const idle = !this.info, r = this.result, over = this.step === 3 && !idle;
    this.node.className = "analysis" + (idle ? " idle" : "");
    this.steps = t("depth.steps").map(s => el("li", { textContent: s }));
    this.big = el("p", { className: "big" });
    this.reading = el("div", { className: "reading" });
    this.canvas = el("canvas");
    this.heat = el("div", { className: "heat" }, this.canvas);
    this.axis = el("div", { className: "axis" });
    this.profile = el("div", { className: "prof" });
    this.guesses = el("div", { className: "guesses" });
    this.guessTitle = el("h3", { className: "h-guess" });
    this.wordInfo = el("div", { className: "word" });
    for (const n of [this.axis, this.guesses]) n.style.height = ((this.L ?? 32) + 1) * ROW + "px";

    const p = over ? r.p_ai : null;
    const head = el("div", { className: "head" },
      el("div", {}, el("h2", { textContent: t("depth.prediction") }), this.big),
      el("div", {}, gauge(p, !over), over ? this.facts() : null));

    const water = el("div", { className: "water" }, el("span"),
      el("h3", { className: "h-heat", textContent: t("depth.heat") }), el("h3", { className: "h-prof", textContent: t("depth.profile") }), this.guessTitle,
      this.axis, this.heat, this.profile, this.guesses);

    const stops = Array.from({ length: 9 }, (_, i) => css(light(MAX_S * i / 8))).join(",");
    const ramp = el("i", { className: "ramp" }); ramp.style.background = `linear-gradient(90deg,${stops})`;
    const tick = c => { const i = el("i", { className: "tick" }); i.style.background = c; return i; };
    const keys = el("div", { className: "keys" }, el("span", {}, t("depth.low"), ramp, t("depth.high")),
      over ? el("span", {}, tick(AI), t("depth.early")) : null, over ? el("span", {}, tick(HUMAN), t("depth.late")) : null);

    this.slider = el("input", { type: "range", min: 0, max: this.L ?? 32, id: "layer", value: 0 });
    this.layerLabel = el("label", { htmlFor: "layer" });
    this.slider.oninput = () => {
      this.playing = false;
      this.clock = +this.slider.value >= this.L && r ? this.end : WORDS_MS + (+this.slider.value + .5) * LAYER_MS;
      this.draw();
    };
    this.toggle = el("button", { type: "button", onclick: () => {
      if (this.clock >= this.end) return this.replay();
      this.playing = !this.playing; this.last = null;
      cancelAnimationFrame(this.frame);
      this.frame = requestAnimationFrame(n => this.tick(n));
      this.draw();
    } });

    this.node.replaceChildren(head, el("ol", { className: "steps" }, ...this.steps),
      el("h2", { textContent: t("depth.title") }), el("p", { className: "caption", textContent: t("depth.caption") }), this.reading, water,
      el("div", { className: "under" }, keys, this.wordInfo),
      el("div", { className: "controls" }, this.toggle, this.slider, this.layerLabel),
      ...(this.info?.truncated ? [el("p", { className: "caption", textContent: t("depth.truncated") })] : []));
    if (!idle) this.buildReading();
    this.heat.onmousemove = e => this.hover(this.wordAt(e));
    this.heat.onmouseleave = () => this.hover(null);
    this.heat.onclick = e => this.pick(this.wordAt(e));
    this.resize.disconnect(); this.resize.observe(this.heat);
    this.draw();
  }

  /** Values next to the verdict: the text as a whole, then what is known about the example. */
  facts() {
    const s = this.sample, at = d => d == null ? null : t("depth.atLayer", { l: num(d * this.L, 1) });
    return values([t("depth.meanDepth"), at(this.result.mean_depth)], [t("depth.humanDepth"), at(this.info.depths.human)],
      [`${t("auroc")} (MAGE)`, this.auroc == null ? null : num(this.auroc, 2)],
      ...(s ? [[t("truth"), s.ai && s.generator ? `${t("ai")}, ${s.generator}` : t(s.ai ? "ai" : "human")], [t("source"), s.source]] : []));
  }

  buildReading() {
    let at = 0;
    this.spans = this.info.spans.map(([a, b], i) => {
      this.reading.append(this.text.slice(at, a)); at = b;
      const s = el("span", { textContent: this.text.slice(a, b), onmouseenter: () => this.hover(i), onmouseleave: () => this.hover(null), onclick: () => this.pick(i) });
      this.reading.append(s);
      return s;
    });
    this.reading.append(el("span", { className: "unread", textContent: this.text.slice(at) }));
  }

  /** Bring the picked word into view inside the text box, without moving the page. */
  reveal() {
    const s = this.spans?.[this.picked], box = this.reading;
    if (!s || this.revealed === s) return;
    this.revealed = s;
    const y = s.getBoundingClientRect().top - box.getBoundingClientRect().top;
    if (y < 0 || y > box.clientHeight - 32) box.scrollTop += y - box.clientHeight / 2;
  }

  wordAt(e) {
    const b = this.canvas.getBoundingClientRect();
    return this.words.length ? Math.max(0, Math.min(this.words.length - 1, Math.floor((e.clientX - b.left) / b.width * this.words.length))) : null;
  }
  hover(i) { if (this.hot !== i) { this.hot = i; this.draw(); } }
  pick(i) { this.picked = i; this.auto = false; this.draw(); }

  // -------------------------------------------------------------- drawing one moment
  draw() {
    const idle = !this.info, step = idle ? -1 : this.step, shown = idle ? -1 : this.shown;
    this.steps.forEach((li, i) => li.className = i === step ? "on" : i < step ? "past" : "");
    const p = this.result?.p_ai;
    this.big.className = "big" + (step === 3 && p != null ? " " + tone(p) : " wait");
    if (step === 3 && p != null) this.big.replaceChildren(t(verdict(p)), el("span", { textContent: `${t("confidence")} ${confidence(p)}` }));
    else this.big.textContent = step === 3 ? t("depth.tooShort") : step < 1 ? t("depth.reading") : step === 1 ? t("depth.layer", { l: Math.max(0, shown) }) : t("depth.deciding");
    const l = Math.max(0, shown);
    this.slider.value = l;
    this.layerLabel.textContent = t("depth.layer", { l });
    this.toggle.textContent = t(!idle && this.clock >= this.end ? "depth.replay" : this.playing || idle ? "depth.pause" : "depth.play");

    const focus = this.hot ?? this.picked;
    this.drawReading(shown, focus);
    this.drawHeat(shown, step, focus);
    this.drawAxis(shown, step);
    this.drawProfile(shown);
    this.drawGuesses(shown, focus);
    this.drawWordInfo(focus);
    this.reveal();
  }

  drawReading(shown, focus) {
    if (!this.spans || !this.info) return;
    const read = shown >= 0 ? this.words.length : Math.ceil(this.clock / (WORDS_MS * .85) * this.words.length);
    const row = this.layers[shown]?.surprisal;
    this.spans.forEach((s, i) => {
      const v = row?.[i], c = v == null ? null : light(v);
      s.style.background = c ? css(c) : "";
      s.style.color = c && c[0] + c[1] + c[2] > 380 ? "#0c2a38" : "";
      s.className = (i === focus ? "hot" : "") + (i >= read ? " unread" : "");
    });
  }

  drawHeat(shown, step, focus) {
    const n = this.words.length, L = this.L ?? 32, w = this.heat.clientWidth, h = (L + 1) * ROW, dpr = devicePixelRatio || 1;
    if (!w) return;
    const c = this.canvas;
    c.width = w * dpr; c.height = h * dpr; c.style.height = h + "px";
    const g = c.getContext("2d");
    g.scale(dpr, dpr);
    g.fillStyle = "#082a39"; g.fillRect(0, 0, w, h);
    if (!n) return;
    const cw = w / n, gap = cw >= 5 ? 1 : 0;
    for (let l = 0; l <= shown; l++) {
      const row = this.layers[l].surprisal;
      for (let i = 0; i < n; i++) {
        if (row[i] == null) continue;
        g.globalAlpha = this.info.scored[i] ? 1 : .45;
        g.fillStyle = css(light(row[i]));
        g.fillRect(i * cw, l * ROW, cw - gap, ROW);
      }
    }
    g.globalAlpha = 1;
    if (step === 1 && shown >= 0) { g.fillStyle = "#fff"; g.fillRect(0, (shown + 1) * ROW - 2, w, 2); }
    if (step === 3) {                                       // where each word settled
      this.result.depth.forEach((d, i) => {
        if (d == null || !this.info.scored[i]) return;
        const y = d * L * ROW + ROW / 2;
        g.fillStyle = "#0a2d3d"; g.fillRect(i * cw, y - 3, cw - gap, 6);
        g.fillStyle = d < this.info.depths.human ? AI : HUMAN; g.fillRect(i * cw, y - 1.75, cw - gap, 3.5);
      });
    }
    if (focus != null) { g.strokeStyle = "#fff"; g.lineWidth = 2; g.strokeRect(focus * cw - 1, 1, Math.max(cw, 3) + 1, h - 2); }
  }

  drawAxis(shown, step) {
    const y = l => (l + .5) * ROW + "px";
    const marks = this.marks.filter(l => !(step === 1 && Math.abs(l - shown) < 3)).map(l => { const s = el("span", { textContent: l }); s.style.top = y(l); return s; });
    if (shown >= 0 && step === 1) { const s = el("span", { className: "now", textContent: shown }); s.style.top = y(shown); marks.push(s); }
    this.axis.replaceChildren(...marks);
  }

  drawProfile(shown) {
    const L = this.L ?? 32, w = this.profile.clientWidth, h = (L + 1) * ROW;
    if (!w) return;
    const root = svg("svg", { viewBox: `0 0 ${w} ${h}`, height: h, role: "img", "aria-label": t("depth.profile") });
    this.profile.replaceChildren(root);
    for (const l of this.marks) root.append(svg("line", { x1: 0, x2: w, y1: (l + .5) * ROW, y2: (l + .5) * ROW, stroke: "#1d485b" }));
    if (!this.info) return;
    const own = this.layers.slice(0, shown + 1).map(e => {
      const v = e.surprisal.filter((s, i) => s != null && this.info.scored[i]);
      return v.reduce((a, b) => a + b, 0) / Math.max(1, v.length);
    });
    // before the result arrives only word means are known; the averages are per token, so scale them alike
    const { human, machine } = this.info.profiles, exact = this.result?.profile;
    const mine = exact?.[0] != null ? exact.slice(0, shown + 1) : own.map(v => v * this.info.scored.filter(Boolean).length / Math.max(1, this.info.tokens - 6));
    const max = Math.max(...human, ...machine, ...mine) * 1.04, min = Math.min(...human, ...machine, ...mine) * .8;
    const x = v => 6 + (v - min) / (max - min) * (w - 12);
    const path = v => v.map((s, l) => `${l ? "L" : "M"}${x(s).toFixed(1)},${(l + .5) * ROW}`).join("");
    for (const [v, colour] of [[human, HUMAN], [machine, AI]])
      root.append(svg("path", { d: path(v), fill: "none", stroke: colour, "stroke-width": 2, "stroke-dasharray": "5 4" }));
    if (mine.length) {
      root.append(svg("path", { d: path(mine), fill: "none", stroke: "#fff", "stroke-width": 3, "stroke-linejoin": "round" }));
      root.append(svg("circle", { cx: x(mine.at(-1)), cy: (mine.length - .5) * ROW, r: 4.5, fill: "#fff" }));
    }
    // legend in the empty corner: surprise falls with depth, so the lower right is free
    [["#fff", "thisText"], [HUMAN, "humanAvg"], [AI, "aiAvg"]].forEach(([colour, key], i) => {
      const y = h - 58 + i * 22;
      root.append(svg("line", { x1: w - 26, x2: w - 4, y1: y, y2: y, stroke: colour, "stroke-width": i ? 2 : 3, "stroke-dasharray": i ? "5 4" : "none" }),
        svg("text", { x: w - 34, y: y + 5, fill: colour, "font-size": 15, "text-anchor": "end" }, t("depth." + key)));
    });
  }

  drawGuesses(shown, focus) {
    const word = this.words[focus];
    this.guessTitle.textContent = word ? t("depth.guessFor", { w: bare(word) }) : t("depth.guess");
    if (word == null) return this.guesses.replaceChildren();
    const out = [], d = this.step === 3 && this.info.scored[focus] ? this.result.depth?.[focus] : null, at = d == null ? null : d * this.L;
    for (let l = 0; l <= shown; l += 3) {
      const g = this.layers[l].guesses[focus];
      if (g == null) continue;
      const s = el("span", { textContent: g.trim() || "␣", className: g.trim() && bare(word).startsWith(g.trim()) ? "hit" : "" });
      s.style.top = (l + .5) * ROW + "px";
      if (at != null && Math.abs(l - at) < 2.2) s.classList.add("beside");
      out.push(s);
    }
    if (at != null) {                                      // the depth of the word, at its place among the layers
      const mark = el("span", { className: "depth", textContent: `${t("depth.wordDepth")} ${num(at, 1)}` });
      mark.style.top = (at + .5) * ROW + "px";
      mark.style.color = d < this.info.depths.human ? AI : HUMAN;
      out.push(mark);
    }
    this.guesses.replaceChildren(...out);
  }

  drawWordInfo(focus) {
    if (this.step !== 3 || !this.words[focus]) return this.wordInfo.replaceChildren();
    const w = bare(this.words[focus]), d = this.info.scored[focus] ? this.result.depth?.[focus] : null;
    this.wordInfo.replaceChildren(values([t("depth.word"), w], d == null ? [t("depth.wordDepth"), t("depth.notScored")]
      : [t("depth.wordDepth"), t("depth.atLayer", { l: num(d * this.L, 1) }), d < this.info.depths.human ? "is-ai" : "is-human"]));
  }
}
