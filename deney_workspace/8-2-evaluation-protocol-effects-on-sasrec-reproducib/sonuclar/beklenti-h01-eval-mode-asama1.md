# Beklenti Kapısı — kuyruk `h01-eval-mode` aşama 1 → **GEÇTİ**
*2026-10-09 12:11* · metrik `val_ndcg@10` (max) · beklenti: `h01-eval-mode.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_full_reeval | 1 | 0.1419 | 0.1419 | 11.3 |
| H01_pop100 | 1 | 0.4799 | 0.4799 | 65.1 |
| H01_uni100 | 1 | 0.6088 | 0.6088 | 64.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | baseline_full_reeval: ort 0.1419 ∈ [0.1414, 0.1424] (önceki çalışma RAPOR.md §1: seed 42 valid NDCG@10 0.1419 (yeniden üretim, ±0.0005)) |
| 🟢 OK | aralik | H01_uni100: ort 0.6088 ∈ [0.6078, 0.6098] (RETROSPEKTİF yeniden üretim: sampled100_3seed.json seed 42 valid 0.6088 (±0.0010)) |
| 🟢 OK | aralik | H01_pop100: ort 0.4799 ∈ [0.36, 0.64] (ön-kayıtlı: Petrov&Macdonald RecSys22 T5a pop100/full ×3.7; Dallmann RecSys21 T3 HR oranı ×3.5; aralık ×2.5–×4.5 × ebeveyn val 0.1426) |
| 🟢 OK | yon_vs | H01_pop100 vs H01_uni100: yönlü fark -0.1289, beklenen - (en az 0.0) |
