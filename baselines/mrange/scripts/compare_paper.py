#!/usr/bin/env python3
"""Build a report from completed test results only (never validation metrics)."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--results', type=Path, default=Path('outputs/ghostbuster'))
p.add_argument('--output', type=Path, default=Path('PAPER_KARSILASTIRMA.md'))
a = p.parse_args()
rows = [('News / Reuters', 'reuter', 98.6), ('Creative writing / WP', 'wp', 99.0), ('Student essays', 'essay', 97.7)]
lines = ['# Makale ve sonuçlarımız', '',
         'Kaynak: [M-RangeDetector, ACL Findings 2025](https://aclanthology.org/2025.findings-acl.469.pdf). '
         'Yalnızca tamamlanan test sonuçları kullanılır; validation skorları buraya alınmaz.', '',
         '## Ghostbuster: domain dışı deneyler — Tablo 1', '',
         '| Test domain’i | Makale F1 (%) | Bizim F1 (%) | Fark (puan) | Durum |',
         '|---|---:|---:|---:|---|']
values = []
for name, code, reported in rows:
    path = a.results / ('ood_' + code) / 'test.json'
    if path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
        f1 = float(result['f1_machine']) * 100
        values.append(f1)
        lines.append(f'| {name} | {reported:.1f} | {f1:.2f} | {f1-reported:+.2f} | Tamamlandı (n={result["count"]}) |')
    else:
        lines.append(f'| {name} | {reported:.1f} | — | — | Test sonucu bekleniyor |')
if len(values) == 3:
    avg = sum(values)/3
    lines.append(f'| Üç domain ortalaması | 98.4 | {avg:.2f} | {avg-98.4:+.2f} | Tamamlandı |')
else:
    lines.append('| Üç domain ortalaması | 98.4 | — | — | Üç test sonucu bekleniyor |')
lines += ['', 'Makale değerleri yüzde, farklar yüzde puanıdır. Bizim F1 değerimiz makine sınıfı pozitif alınarak hesaplanır; makalenin kullandığı F1 tanımının ilgili protokolle doğrulanması gerekir.', '',
          'Bölünme birebir aynı kabul edilemez: kaynak kod bazı dosyaları sırasız okur; biz sıralı dosyalarla seed 0 kullanıyoruz. Eğitim bölümünün %10’u validation için ayrıldı ve altı boş insan metni çıkarıldı. Birebir metin kontrolü prompt veya kaynak ilişkili veri sızıntısını kanıtlamaz. Ayrıntılar `data/ghostbuster-processed/manifest.json`, ilgili `assumptions.json` ve README içindedir.', '',
          '## Diğer deneyler', '',
          '| Deney | Makale kaynağı | Bizim durum |', '|---|---|---|',
          '| Ghostbuster in-domain ve ek genelleme testleri | Tablo 1 ve 3 | In-domain sonuçları aşağıda; ek testlerin durumu aşağıda |',
          '| M4 mono/multilingual | Tablo 2 | İki test de tamamlandı |',
          '| OUTFOX ve paraphrase | Tablo 4 | Üç test de tamamlandı |',
          '| M4 ablation | Tablo 5 | Yedi varyant kullanıcı isteğiyle atlandı |',
          '| Proxy boyutu / attention analizi | Şekil 3 ve 4 | Küçük proxy sonuçları aşağıda; attention analizi dejenere, doğrulama gerekli |',
          '| TuringBench | Appendix D | 20 sınıflı test tamamlandı |',
          '| GenAI | Appendix D | Kullanıcı isteğiyle atlandı |', '',
          'M4 multilingual için makalenin Tablo 2 ve Appendix C metrikleri tutarsızdır: Tablo 2 96,98’i F1 olarak, Appendix C ise 97,03 F1 ve 96,98 accuracy olarak verir. Doğru protokol teyit edilmeden tek bir değerle eşleşme iddia edilmez.', '',
          'Güncellemek için: `python scripts/compare_paper.py`. Dosya yalnızca mevcut sonuçlardan yeniden oluşturulur.', '']
indomain = [('all', 'Tüm domainler', 99.8), ('reuter', 'News', 100.0), ('wp', 'Creative writing', 99.5), ('essay', 'Student essays', 100.0)]
if any(Path(f'outputs/ghostbuster/indomain_{code}/test.json').is_file() for code, _, _ in indomain):
    lines.extend(['', '## Ghostbuster in-domain — Tablo 1', '', '| Test | Makale F1 (%) | Bizim machine-F1 (%) |', '|---|---:|---:|'])
    for code, title, paper in indomain:
        path = Path(f'outputs/ghostbuster/indomain_{code}/test.json')
        score = f"{100*json.loads(path.read_text(encoding='utf-8'))['f1_machine']:.2f}" if path.is_file() else '—'
        lines.append(f'| {title} | {paper:.1f} | {score} |')
    lines.append('')
m4path = Path('outputs/m4/monolingual_none/test.json')
if m4path.is_file():
    m4 = json.loads(m4path.read_text(encoding='utf-8'))
    lines.extend(['', '## M4 monolingual — Tablo 2', '',
                  '| Metrik | Makale (%) | Bizim test (%) |', '|---|---:|---:|',
                  f"| Machine F1 | 98.41 | {100*m4['f1_machine']:.2f} |",
                  f"| AvgRec | 98.42 | {100*m4['avg_recall']:.2f} |", '',
                  f"Test kümesi n={m4['count']}; kullanılan SemEval aynasının resmi değerlendirme protokolüyle birebir eşleşmesi ve F1 tanımı henüz doğrulanmadı.", ''])
multi = Path('outputs/m4/multilingual_none/test.json')
if multi.is_file():
    v = json.loads(multi.read_text(encoding='utf-8'))
    lines.extend(['', '## M4 multilingual — Tablo 2', '', f"Bizim machine-F1: %{100*v['f1_machine']:.2f}; AvgRec: %{100*v['avg_recall']:.2f}. Makaledeki F1/accuracy tutarsızlığı yukarıda açıklanmıştır.", ''])
outfox_rows = [('test',99.4),('dipper',99.2),('outfox',99.1)]
if any((Path('outputs/outfox/chatgpt') / (name+'.json')).is_file() for name,_ in outfox_rows):
    lines.extend(['', '## OUTFOX — Tablo 4', '', '| Koşul | Makale F1 (%) | Bizim machine-F1 (%) |', '|---|---:|---:|'])
    for name, paper in outfox_rows:
        path=Path('outputs/outfox/chatgpt') / (name+'.json')
        value=f"{100*json.loads(path.read_text(encoding='utf-8'))['f1_machine']:.2f}" if path.is_file() else '—'
        lines.append(f'| {name} | {paper:.1f} | {value} |')
    lines.extend(['', 'Bizim koşumuz ChatGPT eğitim bölümü ve aynı insan test metinleri kullanılarak hazırlanmıştır; makaledeki veri protokolünün birebir eşleşmesi doğrulanmamıştır.', ''])
turing = Path('outputs/turingbench/aa/test.json')
if turing.is_file():
    r=json.loads(turing.read_text(encoding='utf-8'))
    lines.extend(['', '## TuringBench authorship attribution — Tablo 10', '', '| Metrik | Makale (%) | Bizim test (%) |', '|---|---:|---:|',
                  f"| Accuracy | 86.08 | {100*r['accuracy']:.2f} |",
                  f"| F1 | 85.41 | {100*r['f1_macro']:.2f} |", '',
                  'Bizim F1 macro ortalamadır; makalenin F1 ortalaması ve Tablo 10 ile ek metindeki uyuşmazlık doğrulanmalıdır.', ''])
genai = Path('outputs/genai/en/test.json')
if genai.is_file():
    r=json.loads(genai.read_text(encoding='utf-8')); tn,fp=r['confusion_matrix'][0]; fn,tp=r['confusion_matrix'][1]
    f0=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0
    macro=(f0+r['f1_machine'])/2
    lines.extend(['', '## GenAI English — Appendix D Tablo 8', '', '| Metrik | Makale (%) | Bizim test (%) |', '|---|---:|---:|',
                  f"| Accuracy | 86.34 | {100*r['accuracy']:.2f} |", f'| Macro F1 | 86.10 | {100*macro:.2f} |', '',
                  'Resmî test dosyası kullanılmıştır; ayrıntılar data/genai-processed/manifest.json dosyasındadır.', ''])
proxy_models = [('Llama 3.2 1B', None), ('Llama 3.2 3B', 'Llama-3.2-3B'), ('Qwen 2.5 1.5B', 'Qwen2.5-1.5B')]
lines.extend(['', '## Proxy karşılaştırması — Şekil 3', '', '| Proxy | News F1 (%) | Creative F1 (%) | Student F1 (%) | Ortalama (%) |', '|---|---:|---:|---:|---:|'])
for title, model in proxy_models:
    paths = [(Path('outputs/ghostbuster') / f'ood_{domain}' / 'test.json') if model is None else (Path('outputs/proxy') / model / f'ood_{domain}' / 'test.json') for domain in ('reuter','wp','essay')]
    values = [100*json.loads(path.read_text(encoding='utf-8'))['f1_machine'] if path.is_file() else None for path in paths]
    cells = [f'{v:.2f}' if v is not None else '—' for v in values]
    mean = f'{sum(values)/len(values):.2f}' if all(v is not None for v in values) else '—'
    lines.append(f"| {title} | {' | '.join(cells)} | {mean} |")
lines.extend(['', 'Llama 8B, Qwen 7B ve 14B çalıştırılmadı. Veri bölünmesi ve model detayları makaledeki özgün kodla birebir doğrulanmamıştır.', ''])
if Path('outputs/attention_analysis/values.json').is_file():
    lines.extend(['', '## Attention analizi — Şekil 4', '', 'İlk uygulamada son token bütün dallarda tüm konumlara açıldı; 1.000 örnekte tüm θ değerleri sayısal hassasiyet içinde 1 çıktı. Bu dejenere sonuç Şekil 4 reprodüksiyonu olarak değerlendirilmemelidir. Global tokenın diğer maskelerle ilişkisi ve skor tanımı doğrulanmalıdır.', ''])
lines.extend(['', '## Hata analizi ve eksikler', '',
    'Aşağıdaki oranlar test karışıklık matrislerinden hesaplanır. İlk sütun insan metinlerinin ne kadarının yanlışlıkla makine olarak etiketlendiğini gösterir. İkincisi makine metinlerinin ne kadarının kaçırıldığını gösterir.', '',
    '| Koşul | İnsan → makine | Makine → insan |', '|---|---:|---:|'])
for title, path in [('Student essays OOD', a.results / 'ood_essay/test.json'),
                    ('M4 mono', m4path), ('M4 multi', multi),
                    ('DIPPER', Path('outputs/outfox/chatgpt/dipper.json'))]:
    if path.is_file():
        (tn, fp), (fn, tp) = json.loads(path.read_text())['confusion_matrix']
        lines.append(f'| {title} | {fp}/{tn+fp} (%{100*fp/(tn+fp):.2f}) | {fn}/{tp+fn} (%{100*fn/(tp+fn):.2f}) |')
lines.extend(['', '### Yorumlama sınırları', '',
    '- Ghostbuster OOD koşuları 900–920 optimizer adımı sürdü. 2.000 adımlık warmup bitmediği için cosine decay başlamadı. Makaledeki adım tanımı doğrulanmalı.',
    '- Ek B için sınırlı duyarlılık koşulları aşağıda. Ana koşulda αf=0,5 ve her yardımcı ağırlık 0,125 kullanıldı.',
    '- Şekil 4 için son sorguya tüm konumları açtık. Bu satırda maskeler aynı, dalların öğrenilmiş Q/K parametreleri ayrı. Eşik altındaki skorların dağılımı incelenmeli.',
    '- TuringBench için karışıklık matrisi test JSON dosyasında var. Şekil 5 ve ek metrikler aşağıda.', ''])
base = Path('data/ghostbuster-indomain/all')
if all((base / f'{split}.jsonl').exists() for split in ('train', 'test')):
    def pairs(split):
        with (base / f'{split}.jsonl').open() as stream:
            return {json.loads(line)['source'].replace('/human/', '/').replace('/gpt/', '/') for line in stream}
    lines.append(f"Ghostbuster in-domain birleşik eğitim ve test kümelerinde insan/GPT klasörü çıkarıldığında {len(pairs('train') & pairs('test'))} ortak dosya yolu var. Bu bulgu olası prompt eşleşmelerini incelemek için bir işarettir. Tek başına veri sızıntısını kanıtlamaz.")
    lines.append('')
def read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}

tb = read_json('outputs/turingbench/aa/metrics.json')
if tb:
    lines.extend(['', '## TuringBench ek metrikler', '',
        '| Metrik | Tablo 10 (%) | Bizim makro ortalama (%) |', '|---|---:|---:|',
        f"| Precision | 85.39 | {100*tb['precision_macro']:.2f} |",
        f"| Recall | 85.77 | {100*tb['recall_macro']:.2f} |", '',
        '[Şekil 5 için satır bazında normalize edilmiş karışıklık matrisi](outputs/turingbench/aa/confusion.png)'])
extra = read_json('outputs/table3/test.json')
lines.extend(['', '## Ghostbuster ek testleri — Tablo 3', '',
    'Tüm alanlarla eğitilen Llama 1B checkpoint’i kullanılır. Her üretici için aynı insan test metinleri eklenir. Prompts değeri dört farklı prompt F1 skorunun aritmetik ortalamasıdır. ETS klasörü TOEFL-11 kabul edildi.', '',
    '| Koşul | Metrik | Makale (%) | Bizim (%) |', '|---|---|---:|---:|'])
for key, title, ref in [('prompts','Prompts',99.7),('claude','Claude',96.5),('lang8','Lang8',99.9),('ets','TOEFL-11',100),('toefl91','TOEFL-91',100)]:
    metric = 'f1_machine' if key in ('prompts','claude') else 'accuracy'
    score = f"{100*extra[key][metric]:.2f}" if key in extra else 'Bekleniyor'
    lines.append(f'| {title} | {metric} | {ref:.1f} | {score} |')
diag = read_json('outputs/attention_analysis/diagnostics.json')
if diag:
    low = min(min(x['minimum']) for x in diag['values'])
    lines.extend(['',f'Şekil 4 kontrolünde en küçük global sorgu olasılığı {low:.7f}, eşik 0,00003. [Ek kontrol grafiği](outputs/attention_analysis/diagnostics.png) son sorguyu global yapmadan özgün maskeleri kullanır. Bu kontrol makalenin Şekil 4 sonucu olarak yorumlanamaz.'])
lines.extend(['', '## Student Essays OOD — kısa duyarlılık deneyleri', '',
    'Seed 42, 20 epoch, etkin batch 64. Warmup alternatifi toplam adımın %10’u. Her yardımcı ağırlık (1−αf)/4. Deneyler tek alan ve tek seed ile sınırlı. Checkpoint yalnızca validation F1 ile seçilir. Daha önce test sonucu görüldüğünden bu analiz keşif amaçlıdır.', '',
    '| Koşul | Warmup | αf | F1 (%) | İnsan → makine | Makine → insan |','|---|---:|---:|---:|---:|---:|'])
for tag, warm, alpha in [('baseline',2000,.5),('warmup90',90,.5),('alpha40',2000,.4),('alpha60',2000,.6),('alpha30',2000,.3)]:
    result=read_json(a.results/'ood_essay/test.json' if tag=='baseline' else Path('outputs/short')/tag/'test.json')
    cells='Bekleniyor | — | —'
    if result:
        (tn,fp),(fn,tp)=result['confusion_matrix']
        cells=f"{100*result['f1_machine']:.2f} | {fp}/{tn+fp} | {fn}/{tp+fn}"
    lines.append(f'| {tag} | {warm} | {alpha} | {cells} |')
lines.append('')
a.output.write_text('\n'.join(lines), encoding='utf-8')
print(a.output)
