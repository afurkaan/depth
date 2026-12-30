// Every visible string of the page, in both languages. The names of the versions are in app/options.json.
const TEXT = {
  tr: {
    text: "Metin", samples: "Örnek metinler", samplesMagret: "MAGRET testinden", placeholder: "İngilizce bir metin yapıştırın veya yazın",
    analyze: "Analiz et", running: "Analiz ediliyor", loading: "Modeller yükleniyor", clear: "Temizle", words: "{n} kelime",
    human: "İnsan", ai: "Yapay zekâ", unsure: "Kararsız", percent: "%{p}", chance: "Yapay zekâ olasılığı {p}",
    truth: "Gerçek etiket", source: "Kaynak", version: "Sürüm",
    state: {
      loading: "Yükleniyor", missing: "Model dosyaları eksik", error: "Model açılamadı", gpu: "NVIDIA ekran kartı gerekiyor",
      memory: "Ekran kartında yeterli bellek yok", paused: "Yeniden yükleniyor", off: "Bu oturumda kapalı",
    },
    running1: "Hesaplanıyor", failed: "Analiz tamamlanamadı", noScore: "Metin çok kısa", notRun: "Çalıştırılmadı",
    stored: "Bu örnek için önceden hesaplandı", steps: "{k} / {n} model tamamlandı",
    offline: "Sunucuya bağlanılamıyor.",
    noModel: "Bu bilgisayarda kendi metninizi analiz edecek bir model yok. Kurulum adımları README dosyasında. Örnek metinlerin sonuçları kayıtlıdır.",
    notEnglish: "Modeller yalnızca İngilizce metinlerle eğitildi.",
    short: "65 kelimeden kısa metinlerde doğruluk düşüktür.",
    missingFiles: "Eksik dosyalar: {f}",
    baselines: "Diğer yöntemler", auroc: "Test AUROC", paper: "Makale",
    rule: "“Yapay zekâ” kararı, insan metinlerinin yalnızca %5'inin aştığı puanın üstünde verilir. Sınırda kalan metinler “Kararsız” olur. SGG-ATD, M-RangeDetector, MAGRET ve SeqXGPT için sınır 0,5'tir.",
    metrics: { AUROC: "Test AUROC", accuracy: "Test doğruluğu", "macro-F1": "Test makro F1" },
    domains: {
      essay: "Öğrenci yazısı", cw: "Hikâye", news: "Haber", ghostbuster: "Ghostbuster", mage: "MAGE", raid: "RAID", detectrlx: "DetectRL-X", fresh: "FRESH",
      m4: "M4 İngilizce", m4multi: "M4 çok dilli", outfox: "OUTFOX", turingbench: "TuringBench", squad: "SQuAD", eli5: "ELI5", yelp: "Yelp", mix2: "MIX2 cümleleri",
    },
    methods: {
      "sgg-atd": "Kelime maskeleme, benzerlik grafiği ve GCN",
      "m-range": "Dondurulmuş dil modeli üzerinde dört dikkat maskesi",
      magret: "Yeniden yazılan metinlerle benzerlik ölçümü",
      seqxgpt: "Dört dil modelinin kelime olasılıkları",
      zeroshot: "Eğitim gerektirmeyen olasılık ölçüleri",
      encoder: "Etiketli metinlerle ince ayar",
      combined: "Birden çok yöntemin ortak puanı",
      sentences: "Hangi cümleler yapay zekâ metnine benziyor",
    },
    live: "Şimdi çalıştır", liveTime: "Yaklaşık {m} dk sürer.",
    prompt: { eli5: "Metnin yanıtladığı soru", yelp: "Yorumlanan yer ve anahtar kelimeler", squad: "Metnin ilk 30 kelimesi istem olarak kullanılır." },
    needsPrompt: "Bu görev için metnin istemi gerekiyor.",
    sgg: {
      open: "Maskelenen kelimeler",
      count: "{k} anahtar kelimenin {m} tanesi maskelendi, ALBERT bunların {c} tanesini doğru tahmin etti.",
      hit: "doğru tahmin", miss: "yanlış tahmin (gri: ALBERT'in tahmini)",
    },
    magret: {
      open: "Yazar tahmini ve yeniden yazılan metinler", openAuthors: "Yazar tahmini", authors: "Metni kim yazdı?", similarity: "Yeniden yazılan metinlerle benzerlik",
      rewrites: "Yeniden yazılan metinler", given: "İstem", cosine: "BERT", metric: "Ölçü",
      note: "Dört model aynı istemle bir metin yazar. Metnin bir modele benzerliği, onu yazanın o model olduğuna işaret eder.",
    },
    sentences: {
      open: "Cümleler", count: "{n} cümlenin {k} tanesi işaretlendi", mark: "insan metinlerindeki cümlelerin %95'inden daha çok yapay zekâya benziyor", rest: "işaretlenmedi", unread: "okunmadı",
    },
    all: {
      open: "Tüm sürümler", count: "{n} sürüm", run: "Bu metinde hepsini çalıştır", method: "Yöntem", chance: "Yapay zekâ olasılığı", verdict: "Karar",
      note: "AUROC değerleri her veri kümesinin 500 insan ve 500 yapay zekâ metninde ölçüldü (FRESH: 429 yapay zekâ metni); bir yöntemin eğitiminde kullanılan metinler ölçüme katılmadı. “Kendi testi”, yöntemin kendi test metinlerindeki sonucudur: MAGRET ve SeqXGPT için makro F1, diğerleri için AUROC veya doğruluk.", own: "Kendi testi",
    },
    depth: {
      prediction: "DEPTH tahmini", title: "Katman analizi",
      caption: "Satırlar {m} modelinin katmanları, sütunlar metindeki kelimeler. Açık renk, kelimenin o katmanda düşük olasılıkla tahmin edildiğini gösterir.",
      steps: ["Metin", "{m} katmanları", "Katman profili", "Karar"],
      heat: "Kelime surprisal değerleri", profile: "Ortalama surprisal",
      guessFor: "“{w}” tahminleri", guess: "Tahminler",
      low: "düşük", high: "yüksek", early: "insan ortalamasından sığ", late: "insan ortalamasından derin",
      layer: "Katman {l}", reading: "Metin okunuyor", deciding: "Karar veriliyor",
      replay: "Yeniden oynat", pause: "Duraklat", play: "Devam et",
      thisText: "bu metin", humanAvg: "insan ort.", aiAvg: "yapay zekâ ort.",
      meanDepth: "Ortalama derinlik", atLayer: "{l}. katman", humanDepth: "İnsan ortalaması", aiDepth: "Yapay zekâ ortalaması",
      word: "Kelime", wordDepth: "Derinlik", notScored: "Puanlamaya dahil değil",
      truncated: "Metnin ilk 512 token'ı analiz edildi.",
      tooShort: "Analiz için en az 10 kelimelik bağlam gerekir.",
    },
    topics: {
      wrestling: "Güreş belgeselleri", piano: "Alışveriş merkezinde piyano", computers: "Bilgisayarların sınırları",
      tensor: "Tensör tamamlama", stars: "Yıldızlara bakmak", striker: "Hearts'ın forveti", nonsense: "Anlamsız şiir",
      hci: "İnsan-bilgisayar etkileşimi", sandy: "Sandy'nin cihazı", sandiego: "San Diego merkezi",
      saipan: "Saipan için savaş", heat: "Kayıpsız ısı depolama", steak: "Ilık biftek", animals: "Hayvanların evcilleştirilmesi",
      hockey: "İlk buz hokeyi maçı", helium: "Helyum ve ses", icecream: "Dondurmacı yorumu",
    },
  },
  en: {
    text: "Text", samples: "Example texts", samplesMagret: "From MAGRET's test set", placeholder: "Paste or type an English text",
    analyze: "Analyze", running: "Analyzing", loading: "Loading models", clear: "Clear", words: "{n} words",
    human: "Human", ai: "AI", unsure: "Uncertain", percent: "{p}%", chance: "AI probability {p}",
    truth: "True label", source: "Source", version: "Version",
    state: {
      loading: "Loading", missing: "Model files missing", error: "Model failed to load", gpu: "Needs an NVIDIA graphics card",
      memory: "Not enough memory on the graphics card", paused: "Loading again", off: "Switched off in this session",
    },
    running1: "Running", failed: "Analysis failed", noScore: "Text too short", notRun: "Not run",
    stored: "Computed earlier for this example", steps: "{k} of {n} models done",
    offline: "Cannot connect to the server.",
    noModel: "No model on this computer can analyse your own text. The README explains the installation. The example texts have stored results.",
    notEnglish: "The models were trained on English text only.",
    short: "Accuracy is low for texts under 65 words.",
    missingFiles: "Missing files: {f}",
    baselines: "Other methods", auroc: "Test AUROC", paper: "Paper",
    rule: "A text is called AI above the score that only 5% of human texts exceed. Borderline texts are “Uncertain”. For SGG-ATD, M-RangeDetector, MAGRET and SeqXGPT the threshold is 0.5.",
    metrics: { AUROC: "Test AUROC", accuracy: "Test accuracy", "macro-F1": "Test macro-F1" },
    domains: {
      essay: "Student essays", cw: "Stories", news: "News", ghostbuster: "Ghostbuster", mage: "MAGE", raid: "RAID", detectrlx: "DetectRL-X", fresh: "FRESH",
      m4: "M4 English", m4multi: "M4 multilingual", outfox: "OUTFOX", turingbench: "TuringBench", squad: "SQuAD", eli5: "ELI5", yelp: "Yelp", mix2: "MIX2 sentences",
    },
    methods: {
      "sgg-atd": "Word masking, similarity graph and GCN",
      "m-range": "Four attention masks on a frozen language model",
      magret: "Similarity to rewritten versions of the text",
      seqxgpt: "Word probabilities under four language models",
      zeroshot: "Likelihood measures that need no training",
      encoder: "Fine-tuned on labelled texts",
      combined: "Joint score of several methods",
      sentences: "Which sentences look like AI text",
    },
    live: "Run now", liveTime: "Takes about {m} min.",
    prompt: { eli5: "The question the text answers", yelp: "The place under review and key words", squad: "The first 30 words of the text serve as the prompt." },
    needsPrompt: "This task needs the prompt behind the text.",
    sgg: {
      open: "Masked words",
      count: "{m} of {k} keywords were masked. ALBERT predicted {c} of them correctly.",
      hit: "correct prediction", miss: "wrong prediction (grey: ALBERT's prediction)",
    },
    magret: {
      open: "Predicted author and rewritten texts", openAuthors: "Predicted author", authors: "Who wrote the text?", similarity: "Similarity to the rewritten texts",
      rewrites: "Rewritten texts", given: "Prompt", cosine: "BERT", metric: "Measure",
      note: "Four models write a text from the same prompt. If the text resembles one model's version, that model is likely to have written it.",
    },
    sentences: {
      open: "Sentences", count: "{k} of {n} sentences marked", mark: "more like AI text than 95% of the sentences in human texts", rest: "not marked", unread: "not read",
    },
    all: {
      open: "All versions", count: "{n} versions", run: "Run all of them on this text", method: "Method", chance: "AI probability", verdict: "Verdict",
      note: "AUROC was measured on 500 human and 500 AI texts of each dataset (FRESH: 429 AI texts); texts a method was trained on were left out. “Own test” is the result on the method's own test texts: macro-F1 for MAGRET and SeqXGPT, AUROC or accuracy for the others.", own: "Own test",
    },
    depth: {
      prediction: "DEPTH prediction", title: "Layer analysis",
      caption: "Rows are the layers of {m}, columns are the words of the text. Light colours mark words that are predicted with low probability at that layer.",
      steps: ["Text", "{m} layers", "Layer profile", "Verdict"],
      heat: "Word surprisal", profile: "Mean surprisal",
      guessFor: "“{w}” predictions", guess: "Predictions",
      low: "low", high: "high", early: "shallower than the human average", late: "deeper than the human average",
      layer: "Layer {l}", reading: "Reading text", deciding: "Deciding",
      replay: "Replay", pause: "Pause", play: "Resume",
      thisText: "this text", humanAvg: "human avg.", aiAvg: "AI avg.",
      meanDepth: "Mean depth", atLayer: "layer {l}", humanDepth: "Human average", aiDepth: "AI average",
      word: "Word", wordDepth: "Depth", notScored: "Not scored",
      truncated: "The first 512 tokens of the text were analyzed.",
      tooShort: "The analysis needs at least 10 words of context.",
    },
    topics: {
      wrestling: "Wrestling documentaries", piano: "Piano in a shopping centre", computers: "Limits of computers",
      tensor: "Tensor completion", stars: "Looking at the stars", striker: "The Hearts striker", nonsense: "Nonsense poetry",
      hci: "Human-computer interaction", sandy: "Sandy's device", sandiego: "Downtown San Diego",
      saipan: "Battle for Saipan", heat: "Storing without heat loss", steak: "Lukewarm steak", animals: "Domestication of animals",
      hockey: "First ice hockey game", helium: "Helium and the voice", icecream: "Ice cream shop review",
    },
  },
};

export let lang = localStorage.getItem("lang") || (navigator.language.startsWith("tr") ? "tr" : "en");
export function setLang(l) { lang = l; localStorage.setItem("lang", l); }

const fill = (s, values) => s.replace(/\{(\w+)\}/g, (_, k) => values[k] ?? "");
export function t(path, values = {}) {
  const s = path.split(".").reduce((o, k) => o?.[k], TEXT[lang]);
  return typeof s === "string" ? fill(s, values) : Array.isArray(s) ? s.map(x => fill(x, values)) : s;
}
export const num = (x, digits) => x.toLocaleString(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits });

/** levels: [human up to here, AI from here]; every version has its own. */
export const verdict = (p, [low, high]) => p >= high ? "ai" : p <= low ? "human" : "unsure";
export const tone = (p, levels) => ({ ai: "is-ai", human: "is-human", unsure: "" })[verdict(p, levels)];
export const percent = p => t("percent", { p: Math.min(99, Math.max(1, Math.round(p * 100))) });
export const chance = p => t("chance", { p: percent(p) });
/** A share of a whole, such as one author among several: small ones must not add up to more than 100. */
export const share = p => p < .005 ? "<" + percent(p) : p > .995 ? ">" + percent(p) : t("percent", { p: Math.round(p * 100) });

export function el(tag, props = {}, ...children) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...children.filter(c => c != null));
  return n;
}

/** Human on the left, AI on the right, a marker at the probability and a notch at each level. */
export function gauge(p, levels, running = false) {
  const bar = el("div", { className: "bar" });
  if (p != null) {
    for (const l of levels) { const notch = el("u"); notch.style.left = l * 100 + "%"; bar.append(notch); }
    const dot = el("i"); dot.style.left = p * 100 + "%"; bar.append(dot);
  }
  const ends = el("div", { className: "ends" }, el("span", { textContent: t("human") }), el("span", { textContent: t("ai") }));
  return el("div", { className: "gauge" + (p == null ? " empty" : "") + (running ? " running" : "") }, bar, ends);
}

/** A row of labelled values; pairs with an empty value are left out. */
export const values = (...pairs) => el("dl", { className: "values" },
  ...pairs.filter(([, v]) => v != null && v !== "").map(([k, v, cls]) => el("div", {}, el("dt", { textContent: k }), el("dd", { className: cls ?? "", textContent: v }))));
