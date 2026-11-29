# Replikasyon Kapısı — KIRMIZI
*2026-10-15 00:08* · metrik `val_ndcg@10` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.0671 – 0.1648 |
| Kaynak | GRU4Rec ML-1M LOO full NDCG@10. Alt: Qiu vd. WSDM 2022 (DuoRec) T2, RecBole-tabanli, L50, 5-core = 0.0671. Ust: Klenitskiy&Vasilev RecSys 2023 T2, CE, L200 = 0.1648. Destek: Liu vd. 2024 (Mamba4Rec) T1 0.1642 (RecBole, L200, dropout 0.2); Chang vd. 2023 (arXiv:2310.14079) T2 0.1605 (RecBole); Yue vd. WSDM 2024 (LRURec) T3 0.15943 |
| Tolerans (mutlak) | ±0.007 → kabul aralığı [0.0601, 0.1718] |
| Bizim baseline (H04_gru4rec) | **0.1822 ± 0.00593** (n=3 seed: 1234, 2020, 42) |
| Seed değerleri | 0.1833, 0.1875, 0.1758 |

**Karar:** KIRMIZI — Baseline literatürden BELİRGİN İYİ: test sızıntısı, yanlış split, yanlış metrik veya farklı değerlendirme protokolü şüphesi. Bu bir başarı değil, kırmızı bayraktır (sonuc-tahlili I-grubu).

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).

---
**H04 kart kaydı (deney-yürütücü, içe aktarım 2026-10-15):** Kapı kartın komutuyla, yalnız `H04_gru4rec_tam_s{42,1234,2020}`
kopyalarını içeren scratch kökte koşuldu (rc=2); `sonuclar/replikasyon.md` (SASRec kaydı) sha256'sı koşumdan önce ve sonra aynı.
Kartın SARI bandı [0.0531, 0.1788] betikte yok; ort 0.1822 > 0.1788 → kart sınıfı **KIRMIZI, üst uç** (K11 İNCELE de tetiklendi:
G − S = 0.1822 − 0.1421 = +0.0401 > +0.015). Seed bazında: s42 0.1758 SARI bandında, s1234 0.1833 ve s2020 0.1875 bant dışında.
Kart gereği (b)/(a)/(c) yorumlanmaz, test açılmaz; teşhis: `sonuclar/h04-teshis.md`.
