# Beklenti Kapısı — kuyruk `h04-gru4rec` aşama 1 → **GEÇTİ**
*2026-10-14 22:37* · metrik `val_ndcg@10` (max) · beklenti: `h04-gru4rec.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H04_gru4rec | 1 | 0.0223 | 0.0223 | 205.2 |
| H04ref_SASRec | 1 | 0.0706 | 0.0706 | 506.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | H04ref_SASRec: ort 0.0706 ∈ [0.068, 0.073] (önceki çalışma SUREC-RAPORU §1 ve H02/H03 dumanları: yerel CPU epoch 0 valid NDCG@10 = 0.0706) |
| 🟢 OK | aralik | H04_gru4rec: ort 0.0223 ∈ [0.02, 0.13] (türetilmiş akıl sağlığı: alt = şans düzeyinin (HR 10/3706) ~7 katı; üst = 1 epoch'ta beklenen GRU4Rec tam değerinin (≤0.142) altı) |
| 🟢 OK | sure_orani | H04_gru4rec/H04ref_SASRec süre oranı 0.41 ≤ 3.0 |
