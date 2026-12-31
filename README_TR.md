# Odak

**Bir dil modeli yanıtını nasıl oluşturuyor?** Odak, Türkçe öncelikli dil modeli [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base)'in sıradaki kelimeye ilişkin tahmininin katmandan katmana nasıl değiştiğini gösterir.

[**Demoyu aç**](https://huggingface.co/spaces/ysfztp/odak) | [Hugging Face'teki mercekler](https://huggingface.co/ysfztp/odak-bilge-lenses) | [English](README.md)

[![Odak sayfası: yarım bırakılmış bir cümle, modelin tamamladığı kelime ve 36 katman için 36 sütun](assets/odak-tr.png)](https://huggingface.co/spaces/ysfztp/odak)

47 saniyelik tanıtım videosu:

https://github.com/user-attachments/assets/90afe58d-9dc2-45ca-a910-c13032cb768d

## Bu depoda neler var?

| | |
|---|---|
| `lens_loader.py` | Merceği yükler ve her katmanın tahminlerini verir. Tek dosya. |
| `example.py` | Kendi cümleniz için bu tahminleri yazdırır |
| `train_lens.py` | 16 GB'lık tek bir GPU'da 36 katmanın tamamı için ayarlı mercek eğitir |
| `evaluate_lens.py` | Her merceğin modelin son tahminine ne kadar yaklaştığını ölçer |
| `evaluation/` | Ölçülen sayılar |
| `live/` | Demodaki cümle kutusunun arkasındaki sunucu |

Ağırlıklar Hugging Face'te: Türkçe, İngilizce ve iki dilin metinleriyle eğitilmiş üç ayarlı mercek.

## Kullanım

Önce [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) lisansını kabul edin. Model 8-bit yüklendiğinde 16 GB'lık bir GPU yeterlidir.

```bash
pip install -r requirements.txt
hf auth login
python example.py "Karnım çok"
```

## Nelere dikkat etmeli?

- Mercek, bir katmandan hangi tahminin okunabildiğini gösterir; modelin o tahmini gerçekten kullandığını göstermez.
- Ayarlı mercek modelin son tahminine yaklaşmak üzere eğitilir. Bu yüzden ara katmanlardaki başka bir dilin izini azaltabilir. Logit merceğiyle de kontrol edin (`logit_lens=True`).
- Gösterilen tahminler model çıktısıdır; hatalı olabilir.

Yöntem, bütün ölçümler ve sınırlılıklar [model sayfasında](https://huggingface.co/ysfztp/odak-bilge-lenses). Atıf: [CITATION.cff](CITATION.cff), DOI [10.5281/zenodo.25833097](https://doi.org/10.5281/zenodo.25833097).

## Lisans

**Kod:** [Apache 2.0](LICENSE). Kullanabilir ve değiştirebilirsiniz. Başkalarıyla paylaşırsanız telif satırını, lisansı ve [NOTICE](NOTICE) dosyasını korumanız, değiştirdiğiniz dosyaları belirtmeniz gerekir.

**Mercek ağırlıkları** (Hugging Face'te): Bilge Community License 1.0.

**Bu lisansların kapsamadıkları:** Odak adı, logosu, demo sayfasının tasarımı ve metinleri ile `assets/` klasöründeki görseller. © 2026 Yusuf Öztop, tüm hakları saklıdır.

**Built with Bilge — https://bilge.gov.tr/license**. Bilge ile geliştirilmiştir. Odak bağımsız bir projedir; TÜBİTAK veya TÜBİTAK BİLGEM ile bağlantısı yoktur, onların onayını taşımaz.

[Yusuf Öztop](https://www.linkedin.com/in/yusufoztop)
