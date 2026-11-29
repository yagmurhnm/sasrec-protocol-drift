# Beklenti Kapısı — kuyruk `h03-len200` aşama 3 → **GEÇTİ**
*2026-10-12 13:23* · metrik `val_ndcg@10` (max) · beklenti: `h03-len200.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline_L50 | 3 | 0.1421 | 0.1393, 0.1424, 0.1447 | 2788.4 |
| H03_len200 | 3 | 0.1381 | 0.1372, 0.1391, 0.1379 | 2370.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | baseline_L50: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H03_len200: seed'ler farklı |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |
| 🟢 OK | aralik | H03_len200: ort 0.1381 ∈ [0.134, 0.1776] (alt: 0.1426 − 0.005 − 3×0.0012 (literatürle çelişki sınırı, kart kural 5); üst: 0.1426 + 0.035 (literatur-cipa §5b)) |
| 🟢 OK | aralik | baseline_L50: ort 0.1421 ∈ [0.1356, 0.1496] (ek kural: T4 baseline_ithal 0.1426 ± 0.007 (replikasyon kapısı toleransı, sonuclar/replikasyon-kapisi.md); A100 yeniden eğitimi bunun dışındaysa donanım etkisi incelenir) |
