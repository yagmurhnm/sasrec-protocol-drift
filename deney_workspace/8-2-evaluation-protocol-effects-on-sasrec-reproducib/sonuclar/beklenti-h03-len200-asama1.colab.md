# Beklenti Kapısı — kuyruk `h03-len200` aşama 1 → **GEÇTİ**
*2026-10-12 11:27* · metrik `val_ndcg@10` (max) · beklenti: `h03-len200.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_L50 | 1 | 0.0716 | 0.0716 | 94.2 |
| H03_len200 | 1 | 0.0691 | 0.0691 | 125.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | baseline_L50: ort 0.0716 ∈ [0.068, 0.073] (önceki çalışma SUREC-RAPORU §1: yerel CPU epoch 0 valid NDCG@10 = 0.0706 (iki paralel koşum birebir aynı); T4 duman 0.0682 (sonuclar/duman-h03-t4.json)) |
| 🟢 OK | aralik | H03_len200: ort 0.0691 ∈ [0.035, 0.145] (türetilmiş: alt = baseline epoch0 0.0706 × 0.5; üst = tam eğitilmiş baseline valid 0.1426 + pay) |
| 🟢 OK | sure_orani | H03_len200/baseline_L50 süre oranı 1.34 ≤ 6.0 |
