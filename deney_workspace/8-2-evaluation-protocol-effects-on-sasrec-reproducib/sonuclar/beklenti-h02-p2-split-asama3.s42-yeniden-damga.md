# Beklenti Kapısı — kuyruk `h02-p2-split` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-12 23:49* · metrik `val_ndcg@10` (max) · beklenti: `h02-p2-split.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H02_P2 | 3 | 0.1471 | 0.1466, 0.1465, 0.1482 | 1869.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | H02_P2: seed'ler farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | H02_P2: ort 0.1471 ∈ [0.02, 0.1726] (kart H02: alt eğitim başarısızlığı; üst P1 valid 0.1426 + 0.03 (literatur-cipa §5c)) |
| 🟢 OK | ikincil_aralik | H02_P2/s42 egitim_sure_sn=8182 ∈ [600,9000] |
| 🟢 OK | ikincil_aralik | H02_P2/s1234 egitim_sure_sn=4928 ∈ [600,9000] |
| 🔴 İHLAL | ikincil_aralik | H02_P2/s2020 egitim_sure_sn=9256 ∉ [600,9000] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
