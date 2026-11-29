# Beklenti Kapısı — kuyruk `h04-gru4rec` aşama 2 → **GEÇTİ**
*2026-10-14 20:09* · metrik `val_ndcg@10` (max) · beklenti: `h04-gru4rec.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H04_gru4rec | 2 | 0.0689 | 0.0694, 0.0684 | 72.8 |
| H04ref_SASRec | 1 | 0.1092 | 0.1092 | 208.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | H04_gru4rec: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | H04ref_SASRec: ort 0.1092 ∈ [0.1062, 0.1122] (K5 ortam eşliği: baseline_kisa_onucus_s42 = 0.1092 ± 0.003 (İHLAL = ORTAM FARKI bayrağı, DUR değil — şef kararıyla devam)) |
| 🟢 OK | aralik | H04_gru4rec: ort 0.0689 ∈ [0.04, 0.16] (türetilmiş: 3 epoch'ta alt eğitim başarısızlığı sınırı; üst = beklenen tam aralık üstü (0.142) + pay) |
| 🟢 OK | ikincil_aralik | H04_gru4rec/s42 epoch_sure_sn=10.66 ∈ [1,80] |
| 🟢 OK | ikincil_aralik | H04_gru4rec/s1234 epoch_sure_sn=11.02 ∈ [1,80] |
| 🟢 OK | ikincil_aralik | H04ref_SASRec/s42 epoch_sure_sn=56.97 ∈ [1,80] |
