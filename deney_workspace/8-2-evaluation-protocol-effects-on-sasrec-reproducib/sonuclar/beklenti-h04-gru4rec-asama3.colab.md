# Beklenti Kapısı — kuyruk `h04-gru4rec` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-14 21:00* · metrik `val_ndcg@10` (max) · beklenti: `h04-gru4rec.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H04_gru4rec | 3 | 0.1822 | 0.1758, 0.1833, 0.1875 | 1011.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | H04_gru4rec: seed'ler farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🔴 İHLAL | aralik | H04_gru4rec: ort 0.1822 ∉ [0.0601, 0.1718] (replikasyon kapısı YEŞİL: lit 0.0671 (DuoRec T2) – 0.1648 (Klenitskiy&Vasilev T2) ± 0.007) |
| 🟢 OK | ikincil_aralik | H04_gru4rec/s42 egitim_sure_sn=656.4 ∈ [300,9000] |
| 🟢 OK | ikincil_aralik | H04_gru4rec/s1234 egitim_sure_sn=1031 ∈ [300,9000] |
| 🟢 OK | ikincil_aralik | H04_gru4rec/s2020 egitim_sure_sn=1221 ∈ [300,9000] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
