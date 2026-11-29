# Beklenti Kapısı — kuyruk `h02-p2-split` aşama 2 → **GEÇTİ**
*2026-10-12 19:55* · metrik `val_ndcg@10` (max) · beklenti: `h02-p2-split.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H02_P2 | 2 | 0.1083 | 0.1077, 0.1089 | 286.3 |
| baseline_kisa | 2 | 0.1091 | 0.1083, 0.1099 | 322.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | H02_P2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline_kisa: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | baseline_kisa: ort 0.1091 ∈ [0.09, 0.146] (önceki çalışma: epoch 1 valid 0.0995 (CPU); tam eğitim en iyi valid 0.1426±0.0012 (RAPOR §1), üst = ort + 3 std) |
| 🟢 OK | aralik | H02_P2: ort 0.1083 ∈ [0.02, 0.1726] (alt: eğitim başarısızlığı sınırı (kart); üst: P1 valid 0.1426 + 0.03 (literatur-cipa §5c İNCELE eşiği)) |
| 🟢 OK | tavan | H02_P2 vs baseline_kisa: kazanç -0.0008 ≤ tavan 0.03  |
| 🟢 OK | sure_orani | H02_P2/baseline_kisa süre oranı 0.89 ≤ 1.5 |
| 🟢 OK | ikincil_aralik | H02_P2/s1234 egitim_sure_sn=237.3 ∈ [60,1800] |
| 🟢 OK | ikincil_aralik | baseline_kisa/s1234 egitim_sure_sn=282.4 ∈ [60,1800] |
| 🟢 OK | ikincil_aralik | H02_P2/s42 egitim_sure_sn=236.8 ∈ [60,1800] |
| 🟢 OK | ikincil_aralik | baseline_kisa/s42 egitim_sure_sn=284 ∈ [60,1800] |
