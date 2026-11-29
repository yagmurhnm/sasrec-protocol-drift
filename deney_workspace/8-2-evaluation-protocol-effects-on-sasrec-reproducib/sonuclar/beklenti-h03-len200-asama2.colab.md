# Beklenti Kapısı — kuyruk `h03-len200` aşama 2 → **GEÇTİ**
*2026-10-12 11:27* · metrik `val_ndcg@10` (max) · beklenti: `h03-len200.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H03_len200 | 2 | 0.1062 | 0.107, 0.1055 | 298.6 |
| baseline_kisa | 2 | 0.1095 | 0.1092, 0.1097 | 193.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | H03_len200: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline_kisa: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | baseline_kisa: ort 0.1095 ∈ [0.09, 0.146] (önceki çalışma: epoch 1 valid 0.0995 (CPU); tam eğitim en iyi valid 0.1426±0.0012 (RAPOR §1), üst = ort + 3 std) |
| 🟢 OK | aralik | H03_len200: ort 0.1062 ∈ [0.05, 0.1776] (alt türetilmiş (kısa eğitim); üst = 0.1426 + 0.035 (literatur-cipa §5b İNCELE eşiği)) |
| 🟢 OK | tavan | H03_len200 vs baseline_kisa: kazanç -0.0032 ≤ tavan 0.035  |
| 🟢 OK | ikincil_aralik | H03_len200/s42 epoch_sure_sn=86.08 ∈ [1,252] |
| 🟢 OK | ikincil_aralik | baseline_kisa/s42 epoch_sure_sn=51.73 ∈ [1,252] |
| 🟢 OK | ikincil_aralik | H03_len200/s1234 epoch_sure_sn=85.7 ∈ [1,252] |
| 🟢 OK | ikincil_aralik | baseline_kisa/s1234 epoch_sure_sn=52.05 ∈ [1,252] |
| 🟢 OK | sure_orani | H03_len200/baseline_kisa süre oranı 1.54 ≤ 6.0 |
