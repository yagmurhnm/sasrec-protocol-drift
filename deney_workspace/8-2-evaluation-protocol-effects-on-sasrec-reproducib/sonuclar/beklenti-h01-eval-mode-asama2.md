# Beklenti Kapısı — kuyruk `h01-eval-mode` aşama 2 → **GEÇTİ**
*2026-10-09 12:20* · metrik `val_ndcg@10` (max) · beklenti: `h01-eval-mode.beklenti.json` · 9 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H01_uni100 | 3 | 0.6105 | 0.6088, 0.6111, 0.6117 | 64.2 |
| H01_pop100 | 3 | 0.4832 | 0.4799, 0.4837, 0.4859 | 66.0 |
| baseline_full_reeval | 3 | 0.1426 | 0.144, 0.142, 0.1419 | 10.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | H01_uni100: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H01_pop100: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline_full_reeval: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | baseline_full_reeval: ort 0.1426 ∈ [0.1421, 0.1431] (RAPOR.md §1 valid ort 0.1426 (seed 0.1419/0.1440/0.1420)) |
| 🟢 OK | aralik | H01_uni100: ort 0.6105 ∈ [0.6095, 0.6115] (RETROSPEKTİF yeniden üretim: valid ort 0.6105±0.0015 (RAPOR.md §2.1)) |
| 🟢 OK | aralik | H01_pop100: ort 0.4832 ∈ [0.36, 0.64] (ön-kayıtlı: Petrov T5a ×3.7, Dallmann T3 ×3.5; ×2.5–×4.5 × 0.1426) |
| 🟢 OK | yon_vs | H01_pop100 vs H01_uni100: yönlü fark -0.1274, beklenen - (en az 0.0) |
| 🟢 OK | min_kosum | 9 başarılı koşum (en az 9) |
