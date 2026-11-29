# Beklenti Kapısı — kuyruk `h01-eval-mode` aşama 3 → **GEÇTİ**
*2026-10-09 12:28* · metrik `val_ndcg@10` (max) · beklenti: `h01-eval-mode.beklenti.json` · 9 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_full_reeval | 3 | 0.1426 | 0.144, 0.142, 0.1419 | 9.7 |
| H01_uni100 | 3 | 0.6105 | 0.6088, 0.6111, 0.6117 | 60.0 |
| H01_pop100 | 3 | 0.4832 | 0.4837, 0.4859, 0.4799 | 58.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | baseline_full_reeval: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H01_uni100: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H01_pop100: seed'ler farklı |
| 🟢 OK | min_kosum | 9 başarılı koşum (en az 9) |
