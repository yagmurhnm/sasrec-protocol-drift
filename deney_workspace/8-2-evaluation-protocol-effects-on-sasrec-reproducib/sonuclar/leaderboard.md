# Leaderboard — metrik `val_ndcg@10` (yüksek iyi), baseline `baseline`

| # | varyant | n seed | ort ± std | min / max | Δ vs baseline | p (eşleştirilmiş) | durum |
|---|---|---|---|---|---|---|---|
| 1 | H01_uni100 | 3 | 0.6105 ± 0.00153 | 0.6088 / 0.6117 | +0.4679 | p=3.72e-06 (n=3) | OK |
| 2 | H03_len200_uni100 | 3 | 0.6078 ± 0.0026 | 0.6053 / 0.6105 | +0.4652 | p=2.08e-05 (n=3) | OK |
| 3 | baseline_L50_uni100 | 3 | 0.6074 ± 0.00275 | 0.6047 / 0.6102 | +0.4647 | p=1.48e-05 (n=3) | OK |
| 4 | H01_pop100 | 3 | 0.4832 ± 0.00304 | 0.4799 / 0.4859 | +0.3405 | p=2.65e-05 (n=3) | OK |
| 5 | H02_P2 † | 3 | 0.1471 ± 0.000954 | 0.1465 / 0.1482 | — (ayrı protokol) | — | AYRI PROTOKOL · aşama 3 İHLAL kaydı (s2020 süre; kapanış gerekçeli) · s42 damgası kullanıcı onayı bekliyor |
| 6 | baseline | 3 | 0.1426 ± 0.00118 | 0.1419 / 0.144 | +0 | p=— (n=3) | BASELINE |
| 7 | baseline_full_reeval | 3 | 0.1426 ± 0.00118 | 0.1419 / 0.144 | +0 | p=— (n=3) | OK |
| 8 | baseline_L50 | 3 | 0.1421 ± 0.00271 | 0.1393 / 0.1447 | -0.0005 | p=0.794 (n=3) | OK |
| 9 | H03_len200 | 3 | 0.1381 ± 0.000961 | 0.1372 / 0.1391 | -0.004567 | p=0.0606 (n=3) | OK |
| 10 | baseline_kisa | 2 | 0.1095 ± 0.000354 | 0.1092 / 0.1097 | -0.03318 | p=0.0152 (n=2) | YETERSİZ SEED (<3) |

_Yalnız damgalı (rc=0, metrics var) koşumlar sayıldı. n<3 varyant makaleye giremez._

† **Elle yazılmış satır** (2026-10-12, H02 kapanış içe aktarımı v2). `leaderboard.py` bu satırı üretemez: aşağıdaki H02 notuna bakın.

## Notlar (elle eklendi: deney-yurutucu, 2026-10-12, H03 içe aktarımı; `leaderboard.py` yeniden koşulursa bu bölüm silinir, kaynağı `hipotezler/H03.md` Sonuç ve `sonuclar/H03_ikincil.json`)
- **Aşama denetimi:** `leaderboard.py` aşama filtrelemiyor; aynı varyant+seed için alfabetik sırada son run sayılıyor. Hücreler elle doğrulandı. `H03_len200` hücresi = `H03_len200_tam_s*` (aşama 3); duman 0.0691 ve ön-uçuş 0.107 / 0.1055 değerleri hücreye girmedi. `baseline_L50` hücresi = `baseline_L50_tam_s*`; duman 0.0716 girmedi. `baseline` hücresi = `baseline_ithal_s*`; `baseline_duman_s2020` 0.0706 girmedi (açık risk ii hâlâ geçerli).
- **`baseline_L50`** H03'ün A100 donanım-eşli kontrol koludur ve **ebeveyn olamaz**. H03'ün buna göre Δ'sı −0.0041 (eşli t p=0.093, n=3); ebeveyne göre −0.0046 (p=0.061). H03 kararı: kart kural 1 → ÖLDÜR.
- **`baseline_kisa`** H03 aşama 2 ön-uçuşudur (3 epoch, A100). Tam koşum değil. H02'nin aynı adlı T4 ön-uçuş koşumları (`baseline_kisa_onucus_s{42,1234}`, kuyruk `h02-p2-split`) ad çakışması yüzünden `runs/`'a değil `colab/h02-sonuc/runs/`'a kondu; bu hücreye girmedi.
- **`H01_uni100`, `H01_pop100`, `H03_len200_uni100`, `baseline_L50_uni100`** ayrı protokoldür (örneklenmiş değerlendirme). Ebeveyn olamazlar, Δ ve p sütunları anlamsızdır ve konu.md'deki Δ<0.003 durma kuralına katılmazlar.

## Notlar — H02 (elle yazıldı: deney-yurutucu, 2026-10-12, H02 v2 kapanışı; ilk kısmi içe aktarımın notlarının yerine geçer; kaynak `hipotezler/H02.md` Sonuç, `sonuclar/H02_ikincil.json`)
- **`H02_P2` satırı yalnız aşama 3 tam koşumlarından oluşuyor:**
  - `H02_P2_tam_s42` 0.1466: T4.
  - `H02_P2_tam_s1234` 0.1465: epoch 0–9 T4, epoch 10–99 A100-40GB.
  - `H02_P2_tam_s2020` 0.1482: epoch 0–75 T4, epoch 76–147 A100-40GB.
  - Duman (0.0645) ve ön-uçuş (0.1089 / 0.1077) değerleri bu satıra girmedi.
- **`leaderboard.py` bu satırı yanlış üretir.** Kuru koşumda (scratch) **n=3, 0.1345 ± 0.0222, OK** verdi. Neden: betik s42'de ön-uçuş değerini (0.1089) sayıyor. Aşama filtresi yok, ve `H02_P2_tam_s42/.done` elle yazılmış kısa damga (`metrics_var` yok).
  - Şef yeniden damgası `runs/H02_P2_tam_s42/.done.yeniden`'da duruyor; kaynağı `metrics.json` ve BILDIRIM.
  - Bu damganın `.done` yerine geçmesi **kullanıcı onayı bekliyor**. Onay gelene kadar satır elle tutulur.
  - `leaderboard.csv`'ye yalnız `H02_P2_tam_s1234` satırı eklendi (betik çıktısından). `H02_P2_tam_s42` aynı nedenle csv'de yok.
- **Ayrı protokol, ebeveyn olamaz** (kart H02). P2 valid'i örnek ortalamalı (99,416 örnek, 1,135 kullanıcı); P1 kullanıcı ortalamalı (6,040). Bu yüzden Δ ve p sütunları boş.
  - Kural 5 (n=3): Δ = 0.1471 − 0.1426 = **+0.0045** → **küçük etki**. Ön-kayıtlı |Δ| ≥ 0.01 iddiası çürüdü.
  - Kullanıcı ortalamasında P2 0.1261, yani P1'den −0.0165 [−0.0252, −0.0078]. İşaret dönüyor.
  - konu.md'deki Δ<0.003 durma kuralına katılmaz.
- **Aşama 3 kapısı İHLAL kaydı:** s2020 `egitim_sure_sn` 9256.5 > 9000. Kaynak epoch sayısı (148); kesinti ya da kod hatası değil. Eşik gevşetilmedi. Kapanış gerekçesi kartta.
- Kullanıcı ilk bildiriminde "0.1467 (n=3)" vermişti. Bu değer sahte bir s1234 damgasına dayanıyordu ve geçersiz. Karantina kaydı `runs_kesik/H02_P2_tam_s1234_kesik4`'te.
