# Makale ve sonuçlarımız

Kaynak: [M-RangeDetector, ACL Findings 2025](https://aclanthology.org/2025.findings-acl.469.pdf). Yalnızca tamamlanan test sonuçları kullanılır; validation skorları buraya alınmaz.

## Ghostbuster: domain dışı deneyler — Tablo 1

| Test domain’i | Makale F1 (%) | Bizim F1 (%) | Fark (puan) | Durum |
|---|---:|---:|---:|---|
| News / Reuters | 98.6 | 97.04 | -1.56 | Tamamlandı (n=418) |
| Creative writing / WP | 99.0 | 96.09 | -2.91 | Tamamlandı (n=385) |
| Student essays | 97.7 | 80.46 | -17.24 | Tamamlandı (n=396) |
| Üç domain ortalaması | 98.4 | 91.20 | -7.20 | Tamamlandı |

Makale değerleri yüzde, farklar yüzde puanıdır. Bizim F1 değerimiz makine sınıfı pozitif alınarak hesaplanır; makalenin kullandığı F1 tanımının ilgili protokolle doğrulanması gerekir.

Bölünme birebir aynı kabul edilemez: kaynak kod bazı dosyaları sırasız okur; biz sıralı dosyalarla seed 0 kullanıyoruz. Eğitim bölümünün %10’u validation için ayrıldı ve altı boş insan metni çıkarıldı. Birebir metin kontrolü prompt veya kaynak ilişkili veri sızıntısını kanıtlamaz. Ayrıntılar `data/ghostbuster-processed/manifest.json`, ilgili `assumptions.json` ve README içindedir.

## Diğer deneyler

| Deney | Makale kaynağı | Bizim durum |
|---|---|---|
| Ghostbuster in-domain ve ek genelleme testleri | Tablo 1 ve 3 | In-domain sonuçları aşağıda; ek testlerin durumu aşağıda |
| M4 mono/multilingual | Tablo 2 | İki test de tamamlandı |
| OUTFOX ve paraphrase | Tablo 4 | Üç test de tamamlandı |
| M4 ablation | Tablo 5 | Yedi varyant kullanıcı isteğiyle atlandı |
| Proxy boyutu / attention analizi | Şekil 3 ve 4 | Küçük proxy sonuçları aşağıda; attention analizi dejenere, doğrulama gerekli |
| TuringBench | Appendix D | 20 sınıflı test tamamlandı |
| GenAI | Appendix D | Kullanıcı isteğiyle atlandı |

M4 multilingual için makalenin Tablo 2 ve Appendix C metrikleri tutarsızdır: Tablo 2 96,98’i F1 olarak, Appendix C ise 97,03 F1 ve 96,98 accuracy olarak verir. Doğru protokol teyit edilmeden tek bir değerle eşleşme iddia edilmez.

Güncellemek için: `python scripts/compare_paper.py`. Dosya yalnızca mevcut sonuçlardan yeniden oluşturulur.


## Ghostbuster in-domain — Tablo 1

| Test | Makale F1 (%) | Bizim machine-F1 (%) |
|---|---:|---:|
| Tüm domainler | 99.8 | 99.59 |
| News | 100.0 | 99.76 |
| Creative writing | 99.5 | 99.19 |
| Student essays | 100.0 | 99.28 |


## M4 monolingual — Tablo 2

| Metrik | Makale (%) | Bizim test (%) |
|---|---:|---:|
| Machine F1 | 98.41 | 79.63 |
| AvgRec | 98.42 | 72.08 |

Test kümesi n=34272; kullanılan SemEval aynasının resmi değerlendirme protokolüyle birebir eşleşmesi ve F1 tanımı henüz doğrulanmadı.


## M4 multilingual — Tablo 2

Bizim machine-F1: %83.73; AvgRec: %78.89. Makaledeki F1/accuracy tutarsızlığı yukarıda açıklanmıştır.


## OUTFOX — Tablo 4

| Koşul | Makale F1 (%) | Bizim machine-F1 (%) |
|---|---:|---:|
| test | 99.4 | 99.90 |
| dipper | 99.2 | 72.12 |
| outfox | 99.1 | 100.00 |

Bizim koşumuz ChatGPT eğitim bölümü ve aynı insan test metinleri kullanılarak hazırlanmıştır; makaledeki veri protokolünün birebir eşleşmesi doğrulanmamıştır.


## TuringBench authorship attribution — Tablo 10

| Metrik | Makale (%) | Bizim test (%) |
|---|---:|---:|
| Accuracy | 86.08 | 80.67 |
| F1 | 85.41 | 79.69 |

Bizim F1 macro ortalamadır; makalenin F1 ortalaması ve Tablo 10 ile ek metindeki uyuşmazlık doğrulanmalıdır.


## Proxy karşılaştırması — Şekil 3

| Proxy | News F1 (%) | Creative F1 (%) | Student F1 (%) | Ortalama (%) |
|---|---:|---:|---:|---:|
| Llama 3.2 1B | 97.04 | 96.09 | 80.46 | 91.20 |
| Llama 3.2 3B | 97.55 | 94.32 | 98.13 | 96.67 |
| Qwen 2.5 1.5B | 97.31 | 87.61 | 91.11 | 92.01 |

Llama 8B, Qwen 7B ve 14B çalıştırılmadı. Veri bölünmesi ve model detayları makaledeki özgün kodla birebir doğrulanmamıştır.


## Attention analizi — Şekil 4

İlk uygulamada son token bütün dallarda tüm konumlara açıldı; 1.000 örnekte tüm θ değerleri sayısal hassasiyet içinde 1 çıktı. Bu dejenere sonuç Şekil 4 reprodüksiyonu olarak değerlendirilmemelidir. Global tokenın diğer maskelerle ilişkisi ve skor tanımı doğrulanmalıdır.


## Hata analizi ve eksikler

Aşağıdaki oranlar test karışıklık matrislerinden hesaplanır. İlk sütun insan metinlerinin ne kadarının yanlışlıkla makine olarak etiketlendiğini gösterir. İkincisi makine metinlerinin ne kadarının kaçırıldığını gösterir.

| Koşul | İnsan → makine | Makine → insan |
|---|---:|---:|
| Student essays OOD | 102/186 (%54.84) | 0/210 (%0.00) |
| M4 mono | 8901/16272 (%54.70) | 205/18000 (%1.14) |
| M4 multi | 8434/20238 (%41.67) | 122/22140 (%0.55) |
| DIPPER | 0/500 (%0.00) | 218/500 (%43.60) |

### Yorumlama sınırları

- Ghostbuster OOD koşuları 900–920 optimizer adımı sürdü. 2.000 adımlık warmup bitmediği için cosine decay başlamadı. Makaledeki adım tanımı doğrulanmalı.
- Ek B için sınırlı duyarlılık koşulları aşağıda. Ana koşulda αf=0,5 ve her yardımcı ağırlık 0,125 kullanıldı.
- Şekil 4 için son sorguya tüm konumları açtık. Bu satırda maskeler aynı, dalların öğrenilmiş Q/K parametreleri ayrı. Eşik altındaki skorların dağılımı incelenmeli.
- TuringBench için karışıklık matrisi test JSON dosyasında var. Şekil 5 ve ek metrikler aşağıda.

Ghostbuster in-domain birleşik eğitim ve test kümelerinde insan/GPT klasörü çıkarıldığında 865 ortak dosya yolu var. Bu bulgu olası prompt eşleşmelerini incelemek için bir işarettir. Tek başına veri sızıntısını kanıtlamaz.


## TuringBench ek metrikler

| Metrik | Tablo 10 (%) | Bizim makro ortalama (%) |
|---|---:|---:|
| Precision | 85.39 | 79.49 |
| Recall | 85.77 | 80.05 |

[Şekil 5 için satır bazında normalize edilmiş karışıklık matrisi](outputs/turingbench/aa/confusion.png)

## Ghostbuster ek testleri — Tablo 3

Tüm alanlarla eğitilen Llama 1B checkpoint’i kullanılır. Her üretici için aynı insan test metinleri eklenir. Prompts değeri dört farklı prompt F1 skorunun aritmetik ortalamasıdır. ETS klasörü TOEFL-11 kabul edildi.

| Koşul | Metrik | Makale (%) | Bizim (%) |
|---|---|---:|---:|
| Prompts | f1_machine | 99.7 | 99.74 |
| Claude | f1_machine | 96.5 | 87.37 |
| Lang8 | accuracy | 99.9 | 100.00 |
| TOEFL-11 | accuracy | 100.0 | 100.00 |
| TOEFL-91 | accuracy | 100.0 | 100.00 |

Şekil 4 kontrolünde en küçük global sorgu olasılığı 0.0000420, eşik 0,00003. [Ek kontrol grafiği](outputs/attention_analysis/diagnostics.png) son sorguyu global yapmadan özgün maskeleri kullanır. Bu kontrol makalenin Şekil 4 sonucu olarak yorumlanamaz.

## Student Essays OOD — kısa duyarlılık deneyleri

Seed 42, 20 epoch, etkin batch 64. Warmup alternatifi toplam adımın %10’u. Her yardımcı ağırlık (1−αf)/4. Deneyler tek alan ve tek seed ile sınırlı. Checkpoint yalnızca validation F1 ile seçilir. Daha önce test sonucu görüldüğünden bu analiz keşif amaçlıdır.

| Koşul | Warmup | αf | F1 (%) | İnsan → makine | Makine → insan |
|---|---:|---:|---:|---:|---:|
| baseline | 2000 | 0.5 | 80.46 | 102/186 | 0/210 |
| warmup90 | 90 | 0.5 | 81.55 | 95/186 | 0/210 |
| alpha40 | 2000 | 0.4 | 80.15 | 104/186 | 0/210 |
| alpha60 | 2000 | 0.6 | 81.40 | 96/186 | 0/210 |
| alpha30 | 2000 | 0.3 | 79.85 | 106/186 | 0/210 |
