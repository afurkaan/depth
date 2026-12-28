# M-RangeDetector baseline

[Jiao ve diğerleri, ACL Findings 2025](https://aclanthology.org/2025.findings-acl.469.pdf) için bağımsız uygulama. Built with Llama. [Deney sonuçları ve makaleyle farklar](PAPER_KARSILASTIRMA.md).

## Kurulum ve değerlendirme

Komutları bu klasörde Python 3.11 veya 3.12 ile çalıştırın. GPU için donanımınıza uygun CUDA destekli PyTorch kullanın. Llama için Hugging Face hesabınızda ilgili modele erişim gerekir.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python restore.py
sha256sum -c models.sha256
hf auth login
python fetch_proxy.py Llama-3.2-1B
python -m mrange.cli evaluate --checkpoint outputs/ghostbuster/indomain_all/best.pt --data data/ghostbuster-indomain/all/test.jsonl
```

`datasets/` içindeki parçalar birlikte açılır. `restore.py` 43 JSONL dosyasını SHA-256 ile doğrular. Açılan veriler ve indirilen modeller Git dışında kalır.

`outputs/` içindeki 21 best.pt dosyası eğitilmiş attention ve sınıflandırıcı ağırlıklarını, ayarları ve eğitim argümanlarını içerir. Dondurulmuş model ayrıca gerekir. `outputs/proxy/` deneylerinde klasör adına göre `python fetch_proxy.py Qwen2.5-1.5B` veya `python fetch_proxy.py Llama-3.2-3B` kullanın. Sürümler proxies.json dosyasında sabittir.

## Yeniden eğitim ve analiz

```bash
python -m mrange.cli train --proxy data/models/Llama-3.2-1B --train data/ghostbuster-indomain/all/train.jsonl --validation data/ghostbuster-indomain/all/validation.jsonl --output-dir runs/indomain_all
python scripts/compare_paper.py
```

Eğitim örneği ayrı bir dizine yazar. Rapor mevcut outputs sonuçlarını okur. Tablo 3 için `python -m scripts.table3`, attention için `python -m scripts.attention_analysis` ve `python -m scripts.attention_diagnostics` kullanılır. Bunlar CUDA gerektirir ve ilgili analiz sonuçlarını günceller. TuringBench AA sınıf sırası data/turingbench-processed/manifest.json içindedir.

## Veri kaynakları

- [Ghostbuster](https://github.com/vivek3141/ghostbuster-data) ve Tablo 3 testleri
- [M4 / SemEval Task 8 A](https://huggingface.co/datasets/anyangsong/SemEval2024-Task8-SubtaskA)
- [OUTFOX](https://github.com/ryuryukke/OUTFOX)
- [TuringBench AA](https://huggingface.co/datasets/HYUKI5/turingbench__TuringBench)

Veriler deneylerde kullanılan bölümlere dönüştürülmüştür. Kaynak lisanslarının yerel kopyaları licenses/ altında bulunur. Paylaşmadan önce her veri kümesi ve alt kaynağın yeniden dağıtım koşullarını kontrol edin. Özellikle öğrenci metinlerini yalnızca yetkili kişilerle paylaşın.

## Yöntem ve sadakat

- Nedensel proxy LLM dondurulur; son katmanın token temsilleri kullanılır. Dört bağımsız attention dalında makalenin Algoritma 1'deki global, band, dilated ve random maskeleri uygulanır. Padding token'ları attention ve ortalama havuzlama dışında tutulur.
- Ham token temsillerinin ortalaması ve dört dalın çıktıları birleştirilerek sınıflandırılır. Dallardaki dört bağımsız yardımcı sınıflandırıcının çapraz entropileri dahil edilir: `0.5 * Lf + 0.125 * (L1 + L2 + L3 + L4)`.
- Makaledeki varsayılanlar: 20 epoch, etkin batch 64, AdamW, öğrenme hızı 3e-5, weight decay 1e-5, 2000 optimizer adımı lineer warmup, ardından cosine decay, en fazla 512 token.
- Makale 1B Llama 3 der, tam Hugging Face model kimliği vermez. Burada varsayılan **base** model `meta-llama/Llama-3.2-1B` seçilmiştir; bu seçim doğrulanmış bir yazar checkpoint'i değildir.
- Makale global token seçimini/sayısını, `w`, `d`, `r` sayılarını, Q/K/V için aktivasyon ve boyutu, classifier mimarisini, random maskenin değerlendirmede nasıl sabitleneceğini ve checkpoint seçim kuralını belirtmez. Bu uygulamada açık varsayımlar sırasıyla ilk token, `w=16`, `d=4`, `r=0.25`, bağımsız `Linear + tanh` Q/K/V (256 boyutlu, tek başlı attention) ve doğrusal sınıflandırıcılardır. Bunlar CLI ile değiştirilebilir (aktivasyon ve sınıflandırıcı hariç). Global mask, açıklamada geçen tam bağlantı yerine açık Algoritma 1'deki `i ∈ G veya j ∈ G` kuralını uygular.
- Random mask her eğitim geçişinde yeniden örneklenir; değerlendirmede metnin hash değerinden seed alınır ve sonuç batch sırasından bağımsız olur. Her geçerli satırda `max(1, floor(r*n))` farklı geçerli key seçilir. Padding içeren örneklerde 0 olasılıklı attention satırı oluşmaması için padding query'lerine bir geçerli key verilir; bu query'ler havuzlanmaz.
- Validation machine-F1 en iyi checkpoint'i seçer; paper seçimin ayrıntısını vermez. BF16 proxy, gradient accumulation, padding ve örnek sayısına göre normalize edilen son batch uygulama tercihleridir. Bütün bunlar birebir sonuç garantisi sağlamaz.
