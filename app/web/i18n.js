// Every visible string of the page, in both languages.
const TEXT = {
  tr: {
    text: "Metin", samples: "Örnek metinler", placeholder: "İngilizce bir metin yapıştırın veya yazın",
    analyze: "Analiz et", running: "Analiz ediliyor", loading: "Modeller yükleniyor", clear: "Temizle", words: "{n} kelime",
    human: "İnsan", ai: "Yapay zekâ", unsure: "Kararsız", percent: "%{p}", confidence: "Güven",
    truth: "Gerçek etiket", source: "Kaynak",
    state: { loading: "Yükleniyor", missing: "Model dosyaları eksik", error: "Model açılamadı" },
    running1: "Hesaplanıyor", failed: "Analiz tamamlanamadı", noScore: "Metin çok kısa", examplesOnly: "Yalnızca örnek metinlerde", stored: "Kayıtlı sonuç",
    offline: "Sunucuya bağlanılamıyor.",
    notEnglish: "Modeller yalnızca İngilizce metinlerle eğitildi.",
    short: "65 kelimeden kısa metinlerde doğruluk düşüktür.",
    missingFiles: "Eksik dosyalar: {f}",
    baselines: "Baseline sonuçları", model: "Model", prediction: "Tahmin", auroc: "Test AUROC", f1: "Test makro F1", paper: "Makale",
    domains: { essay: "Öğrenci yazısı", cw: "Hikâye", news: "Haber", ghostbuster: "Ghostbuster", mage: "MAGE", squad: "SQuAD" },
    methods: {
      "sgg-atd": "Kelime maskeleme, benzerlik grafiği ve GCN",
      "m-range": "Llama 3.2 1B üzerinde dört dikkat maskesi",
      magret: "Yeniden yazılan metinlerle benzerlik ölçümü",
    },
    sgg: {
      open: "Maskelenen kelimeler",
      count: "{k} anahtar kelimenin {m} tanesi maskelendi, ALBERT bunların {c} tanesini doğru tahmin etti.",
      hit: "doğru tahmin", miss: "yanlış tahmin (gri: ALBERT'in tahmini)",
    },
    depth: {
      prediction: "DEPTH tahmini", title: "Katman analizi",
      caption: "Satırlar Llama-2-7B'nin katmanları, sütunlar metindeki kelimeler. Açık renk, kelimenin o katmanda düşük olasılıkla tahmin edildiğini gösterir.",
      steps: ["Metin", "Llama-2-7B katmanları", "Katman profili", "Sınıflandırıcı"],
      heat: "Kelime surprisal değerleri", profile: "Ortalama surprisal",
      guessFor: "“{w}” tahminleri", guess: "Tahminler",
      low: "düşük", high: "yüksek", early: "insan ortalamasından sığ", late: "insan ortalamasından derin",
      layer: "Katman {l}", reading: "Metin okunuyor", deciding: "Sınıflandırılıyor",
      replay: "Yeniden oynat", pause: "Duraklat", play: "Devam et",
      thisText: "bu metin", humanAvg: "insan ort.", aiAvg: "yapay zekâ ort.",
      meanDepth: "Ortalama derinlik", humanDepth: "İnsan ortalaması", atLayer: "{l}. katman",
      word: "Kelime", wordDepth: "Derinlik", notScored: "Puanlamaya dahil değil",
      truncated: "Metnin ilk 512 token'ı analiz edildi.",
      tooShort: "Analiz için en az 25 kelime gerekir.",
    },
    topics: {
      wrestling: "Güreş belgeselleri", piano: "Alışveriş merkezinde piyano", computers: "Bilgisayarların sınırları",
      tensor: "Tensör tamamlama", stars: "Yıldızlara bakmak", striker: "Hearts'ın forveti", nonsense: "Anlamsız şiir",
      hci: "İnsan-bilgisayar etkileşimi", sandy: "Sandy'nin cihazı", sandiego: "San Diego merkezi",
    },
  },
  en: {
    text: "Text", samples: "Example texts", placeholder: "Paste or type an English text",
    analyze: "Analyze", running: "Analyzing", loading: "Loading models", clear: "Clear", words: "{n} words",
    human: "Human", ai: "AI", unsure: "Uncertain", percent: "{p}%", confidence: "Confidence",
    truth: "True label", source: "Source",
    state: { loading: "Loading", missing: "Model files missing", error: "Model failed to load" },
    running1: "Running", failed: "Analysis failed", noScore: "Text too short", examplesOnly: "Example texts only", stored: "Stored result",
    offline: "Cannot connect to the server.",
    notEnglish: "The models were trained on English text only.",
    short: "Accuracy is low for texts under 65 words.",
    missingFiles: "Missing files: {f}",
    baselines: "Baseline results", model: "Model", prediction: "Prediction", auroc: "Test AUROC", f1: "Test macro-F1", paper: "Paper",
    domains: { essay: "Student essays", cw: "Stories", news: "News", ghostbuster: "Ghostbuster", mage: "MAGE", squad: "SQuAD" },
    methods: {
      "sgg-atd": "Word masking, similarity graph and GCN",
      "m-range": "Four attention masks on top of Llama 3.2 1B",
      magret: "Similarity to rewritten versions of the text",
    },
    sgg: {
      open: "Masked words",
      count: "{m} of {k} keywords were masked. ALBERT predicted {c} of them correctly.",
      hit: "correct prediction", miss: "wrong prediction (grey: ALBERT's prediction)",
    },
    depth: {
      prediction: "DEPTH prediction", title: "Layer analysis",
      caption: "Rows are the layers of Llama-2-7B, columns are the words of the text. Light colours mark words that are predicted with low probability at that layer.",
      steps: ["Text", "Llama-2-7B layers", "Layer profile", "Classifier"],
      heat: "Word surprisal", profile: "Mean surprisal",
      guessFor: "“{w}” predictions", guess: "Predictions",
      low: "low", high: "high", early: "shallower than the human average", late: "deeper than the human average",
      layer: "Layer {l}", reading: "Reading text", deciding: "Classifying",
      replay: "Replay", pause: "Pause", play: "Resume",
      thisText: "this text", humanAvg: "human avg.", aiAvg: "AI avg.",
      meanDepth: "Mean depth", humanDepth: "Human average", atLayer: "layer {l}",
      word: "Word", wordDepth: "Depth", notScored: "Not scored",
      truncated: "The first 512 tokens of the text were analyzed.",
      tooShort: "The analysis needs at least 25 words.",
    },
    topics: {
      wrestling: "Wrestling documentaries", piano: "Piano in a shopping centre", computers: "Limits of computers",
      tensor: "Tensor completion", stars: "Looking at the stars", striker: "The Hearts striker", nonsense: "Nonsense poetry",
      hci: "Human-computer interaction", sandy: "Sandy's device", sandiego: "Downtown San Diego",
    },
  },
};

export let lang = localStorage.getItem("lang") || (navigator.language.startsWith("tr") ? "tr" : "en");
export function setLang(l) { lang = l; localStorage.setItem("lang", l); }

export function t(path, values = {}) {
  const s = path.split(".").reduce((o, k) => o?.[k], TEXT[lang]);
  return typeof s === "string" ? s.replace(/\{(\w+)\}/g, (_, k) => values[k] ?? "") : s;
}
export const num = (x, digits) => x.toLocaleString(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const verdict = p => p > 0.45 && p < 0.55 ? "unsure" : p >= 0.5 ? "ai" : "human";
export const tone = p => ({ ai: "is-ai", human: "is-human", unsure: "" })[verdict(p)];
/** Probability of the likelier class, as "72%". */
export const confidence = p => t("percent", { p: Math.min(99, Math.round(Math.max(p, 1 - p) * 100)) });

export function el(tag, props = {}, ...children) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...children.filter(c => c != null));
  return n;
}

/** Human on the left, AI on the right, a marker at the probability. */
export function gauge(p, running = false) {
  const bar = el("div", { className: "bar" });
  if (p != null) { const dot = el("i"); dot.style.left = p * 100 + "%"; bar.append(dot); }
  const ends = el("div", { className: "ends" }, el("span", { textContent: t("human") }), el("span", { textContent: t("ai") }));
  return el("div", { className: "gauge" + (p == null ? " empty" : "") + (running ? " running" : "") }, bar, ends);
}

/** A row of labelled values; pairs with an empty value are left out. */
export const values = (...pairs) => el("dl", { className: "values" },
  ...pairs.filter(([, v]) => v != null && v !== "").map(([k, v, cls]) => el("div", {}, el("dt", { textContent: k }), el("dd", { className: cls ?? "", textContent: v }))));
