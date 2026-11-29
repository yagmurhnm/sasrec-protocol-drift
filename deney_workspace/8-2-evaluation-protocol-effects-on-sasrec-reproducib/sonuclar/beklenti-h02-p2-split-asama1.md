# Beklenti Kapısı — kuyruk `h02-p2-split` aşama 1 → **GEÇTİ**
*2026-10-09 12:23* · metrik `val_ndcg@10` (max) · beklenti: `h02-p2-split.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline | 1 | 0.0706 | 0.0706 | 534.3 |
| H02_P2 | 1 | 0.0645 | 0.0645 | 437.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | baseline: ort 0.0706 ∈ [0.068, 0.073] (önceki çalışma SUREC-RAPORU §1: 3 Eki 21:27 ve 4 Eki 17:32 yerel CPU, epoch 0 valid NDCG@10 = 0.0706 (iki paralel koşum birebir aynı)) |
| 🟢 OK | aralik | H02_P2: ort 0.0645 ∈ [0.01, 0.15] (türetilmiş akıl sağlığı aralığı: alt = şans düzeyinin (HR 10/3706) birkaç katı; üst = tam eğitilmiş P1 valid 0.1426 + pay (1 epoch'ta bunun üstü şüpheli)) |
