// Every visible string of the page, in both languages.
const TEXT = {
  tr: {
    text: "Metin", samples: "Örnek metinler", placeholder: "İngilizce metninizi buraya yazın, yapıştırın ya da PDF, Word veya TXT dosyası bırakın",
    own: "Kendi metnim", upload: "Dosya yükle", restore: "Örneği geri yükle",
    analyze: "Analiz et", running: "Analiz ediliyor", loading: "Modeller yükleniyor", clear: "Temizle", words: "{n} kelime",
    human: "İnsan", ai: "Yapay zekâ", unsure: "Kararsız", percent: "%{p}", confidence: "Güven",
    truth: "Gerçek etiket", source: "Kaynak",
    state: { loading: "Yükleniyor", missing: "Model dosyaları eksik", error: "Model açılamadı" },
    running1: "Hesaplanıyor", failed: "Analiz tamamlanamadı", noScore: "Metin çok kısa", examplesOnly: "Yalnızca örnek metinlerde", stored: "Kayıtlı sonuç",
    offline: "Sunucuya bağlanılamıyor.",
    notEnglish: "Modeller yalnızca İngilizce metinlerle eğitildi.",
    short: "65 kelimeden kısa metinlerde doğruluk düşüktür.",
    firstTokens: "SGG-ATD ve M-RangeDetector metnin ilk 512 token'ını okur.",
    file: {
      type: "Yalnızca PDF, Word (.docx) ve TXT dosyaları açılabilir.", size: "Dosya 20 MB'tan büyük.", locked: "PDF parola korumalı.",
      broken: "Dosya okunamadı.", empty: "Dosyada metin bulunamadı.",
    },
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
      count: "Maskelenen", right: "ALBERT'in doğru tahmini",
      hit: "doğru tahmin", miss: "yanlış tahmin, yanında ALBERT'in önerisi",
    },
    depth: {
      prediction: "DEPTH tahmini",
      steps: ["Metin", "Llama-2-7B katmanları", "Katman profili", "Sınıflandırıcı"],
      heat: "Kelimelerin her katmandaki surprisal değeri", profile: "Ortalama surprisal",
      low: "düşük", high: "yüksek",
      layer: "Katman {l}", layerAxis: "Katman", reading: "Metin okunuyor", deciding: "Sınıflandırılıyor",
      replay: "Yeniden oynat", pause: "Duraklat", play: "Devam et",
      thisText: "bu metin", humanAvg: "insan ort.", aiAvg: "yapay zekâ ort.",
      meanDepth: "Ortalama derinlik", humanDepth: "İnsan ortalaması", atLayer: "{l}. katman",
      wordTitle: "“{w}” için katman tahminleri", wordTitleEmpty: "Katman tahminleri",
      guess: "Tahmin edilen kelime", chance: "Doğru kelimenin olasılığı", blank: "(boşluk)", tiny: "<%1",
      wordDepth: "Kelimenin derinliği", notScored: "İlk kelimeler puanlanmaz",
      sentence: "cümle", marked: "yapay zekâya benzeyen cümleler, {a} / {b}",
      part: "Bölüm", cut: "Metnin ilk {a} kelimesi analiz edildi, toplam {b}.",
      tooShort: "Analiz için en az 25 kelime gerekir.",
    },
    topics: {
      wrestling: "Güreş belgeselleri", piano: "Alışveriş merkezinde piyano", computers: "Bilgisayarların sınırları",
      tensor: "Tensör tamamlama", stars: "Yıldızlara bakmak", striker: "Hearts'ın forveti", nonsense: "Anlamsız şiir",
      hci: "İnsan-bilgisayar etkileşimi", sandy: "Sandy'nin cihazı", sandiego: "San Diego merkezi",
    },
  },
  en: {
    text: "Text", samples: "Example texts", placeholder: "Type or paste your English text here, or drop a PDF, Word or TXT file",
    own: "My text", upload: "Upload file", restore: "Restore example",
    analyze: "Analyze", running: "Analyzing", loading: "Loading models", clear: "Clear", words: "{n} words",
    human: "Human", ai: "AI", unsure: "Uncertain", percent: "{p}%", confidence: "Confidence",
    truth: "True label", source: "Source",
    state: { loading: "Loading", missing: "Model files missing", error: "Model failed to load" },
    running1: "Running", failed: "Analysis failed", noScore: "Text too short", examplesOnly: "Example texts only", stored: "Stored result",
    offline: "Cannot connect to the server.",
    notEnglish: "The models were trained on English text only.",
    short: "Accuracy is low for texts under 65 words.",
    firstTokens: "SGG-ATD and M-RangeDetector read the first 512 tokens of the text.",
    file: {
      type: "Only PDF, Word (.docx) and TXT files can be opened.", size: "The file is larger than 20 MB.", locked: "The PDF is password-protected.",
      broken: "The file could not be read.", empty: "No text was found in the file.",
    },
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
      count: "Masked", right: "Predicted correctly by ALBERT",
      hit: "correct prediction", miss: "wrong prediction, next to it the word ALBERT chose",
    },
    depth: {
      prediction: "DEPTH prediction",
      steps: ["Text", "Llama-2-7B layers", "Layer profile", "Classifier"],
      heat: "Surprisal of every word at every layer", profile: "Mean surprisal",
      low: "low", high: "high",
      layer: "Layer {l}", layerAxis: "Layer", reading: "Reading text", deciding: "Classifying",
      replay: "Replay", pause: "Pause", play: "Resume",
      thisText: "this text", humanAvg: "human avg.", aiAvg: "AI avg.",
      meanDepth: "Mean depth", humanDepth: "Human average", atLayer: "layer {l}",
      wordTitle: "Layer predictions for “{w}”", wordTitleEmpty: "Layer predictions",
      guess: "Predicted word", chance: "Probability of the actual word", blank: "(space)", tiny: "<1%",
      wordDepth: "Depth of the word", notScored: "The first words are not scored",
      sentence: "sentence", marked: "sentences that resemble AI text, {a} of {b}",
      part: "Part", cut: "The first {a} of {b} words were analyzed.",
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

/** Probability of one word, as "72%"; small ones as "<1%". */
export const chance = p => p < .005 ? t("depth.tiny") : t("percent", { p: Math.round(p * 100) });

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
