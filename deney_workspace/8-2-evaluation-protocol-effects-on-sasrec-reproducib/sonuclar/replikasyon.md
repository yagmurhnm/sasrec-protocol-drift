# Replikasyon Kapısı — YEŞİL
*2026-10-09 11:53* · metrik `val_ndcg@10` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.091 – 0.1687 |
| Kaynak | Alt: Qiu vd. WSDM 2022 (DuoRec) T2, RecBole-tabanli, ML-1M 5-core, LOO, full, max_len 50, SASRec NDCG@10=0.0910; Ust: Liu vd. arXiv:2403.03900 (Mamba4Rec) T1, RecBole, CE, LOO, full, max_len 200, dropout 0.2, SASRec NDCG@10=0.1687; destek: Petrov&Macdonald RecSys22 T5a 0.1078, Klenitskiy&Vasilev RecSys23 s.4 0.1135 (len50) / T2 0.1821 (CE, len200), Petrov&Macdonald RecSys23 T3 0.169 (Softmax, len200) |
| Tolerans (mutlak) | ±0.007 → kabul aralığı [0.084, 0.1757] |
| Bizim baseline (baseline) | **0.1426 ± 0.00118** (n=3 seed: 1234, 2020, 42) |
| Seed değerleri | 0.144, 0.142, 0.1419 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
