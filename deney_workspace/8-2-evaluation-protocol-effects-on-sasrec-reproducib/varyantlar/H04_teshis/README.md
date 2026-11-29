# H04_teshis

**Ebeveynden farkı (tek cümle):** Varyant değil. H04 replikasyon kapısı KIRMIZI (üst uç) çıktığı için yapılan teşhisin
betikleri burada. Eğitim yok, test yok, yalnız mühürlü checkpoint'lerle valid yeniden puanlanıyor.

Kart: `hipotezler/H04.md` §Replikasyon kapısı (KIRMIZI üst uç → K11 İNCELE). Rapor: `sonuclar/h04-teshis.md`.

## Betikler
- `teshis_puanla.py`: run başına yerel CPU'da şunları yapar. (1) Valid kimliği: RecBole `evaluate` sonucunu `metrics.json` ile,
  örnek başına sırayı `valid_per_sample.csv` / `preds_valid.csv` ile karşılaştırır. (2) Girdi yolu: hedefin girdide olup
  olmadığına, `item_seq_len`'e, son-L eşleşmesine ve sağ dolguya bakar. (3) `gather_indexes(len−1)`'i iki yoldan sınar:
  dolguya hedef yazma (nedensellik) ve GRU4Rec'te paketli GRU ile eşdeğerlik. (4) Maskeli yeniden puanlama: K3.5 tanımı,
  `sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py`'nin `egitim_gecmisi` fonksiyonuyla. Kısıtlı unpickler kullanır:
  izin listesi aynı, yalnız `GRU4Rec` sınıfı eklendi.
- `analiz_teshis.py`: özetleri çıkarır. Bunlar K1 hedef eşliği, seed tablosu, h10, G−S farkı (betimsel kullanıcı GA'sı,
  B=10,000, rng 20261014), geçmiş uzunluğu kovaları ve öğrenme eğrileri. Bulgu kuralları (B-a, B-b, B-c) **hesaplanmaz**.

## Nasıl koşulur
```bash
V=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
$V -I varyantlar/H04_teshis/teshis_puanla.py --tmp <scratch> --run H04_gru4rec_tam_s42 H04_gru4rec_tam_s1234 \
   H04_gru4rec_tam_s2020 baseline_L50_tam_s42 baseline_L50_tam_s1234 baseline_L50_tam_s2020
$V -I varyantlar/H04_teshis/analiz_teshis.py
$V -I varyantlar/H04_gru4rec/k2_config_farki.py --ws . --run runs/H04_gru4rec_tam_s42 --json-out varyantlar/H04_teshis/cikti/k2_tam_s42.json
```
Çıktılar `cikti/` altında: `puan_<run>.csv`, `ozet_<run>.json`, `teshis_ozet.json`, `k2_tam_s*.json`, `log.txt`.
Süre: 6 run için yerel CPU'da yaklaşık 1 dakika.
