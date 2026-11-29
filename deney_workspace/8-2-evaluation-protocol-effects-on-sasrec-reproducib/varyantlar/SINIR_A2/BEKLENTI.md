# SINIR_A2: alt grup kırılımı, TEST, keşifsel (ön-kayıt)

**Etiket: makale sonrası sınırlılık kontrolü. KEŞİFSEL, TEST SONRASI.** Kullanıcı onayı 2026-10-14 (A2). Yeni test çağrısı yok, model yüklenmez. Girdi yalnız K5 test kilidinin ilk ve tek açılışının (2026-10-12T22:53 → 2026-10-13T00:23) çıktıları. Bu kontrol hiçbir H kararını değiştirmez, yeni hipotez üretmez.

- **Yazılma zamanı:** 2026-10-14T19:21:47Z (ilk yazım dosya mtime'ı; mühür `varyantlar/SINIR_ortak/ONKAYIT_MUHUR.txt`).
- **Önceden bilinenler:** Test'te yalnız şunlar biliniyordu: protokol ve kol düzeyi değerler (`sonuclar/test-acilis.md`) ve geçmiş kovası NDCG@10 (`metrics.json` `alt_grup`). Popülerlik kademesi kırılımı test'te hiç hesaplanmadı.
- **Kural:** Koşumdan sonra değiştirilmez. Düzeltme gerekirse tarihli "Ek" yazılır.

## 1. Girdiler

- **Test:** `runs/{baseline_ithal,baseline_L50,H03_len200}-test_{full,maskeli,pop100,uni100}_s{42,1234,2020}/preds_test.csv`, 36 dosya. Kullanılan sütunlar: `sira_0`, `hedef_item_id`, `train_gecmis_uzunlugu`.
- **Valid (yan yana):**

  | protokol | ebeveyn | L50 | L200 |
  |---|---|---|---|
  | full | `runs/baseline_ithal_s*` | `runs/baseline_L50_tam_s*` | `runs/H03_len200_tam_s*` |
  | maskeli | `sonuclar/hata-analizi-betik/cikti/maskeli_<run>.csv` `sira_maskeli` | aynı | aynı |
  | pop100 | `runs/h01a3_pop100_s*` | `runs/baseline_L50_pop100_s*` | `runs/H03_len200_pop100_s*` |
  | uni100 | `runs/h01a3_uni100_s*` | `runs/baseline_L50_uni100_s*` | `runs/H03_len200_uni100_s*` |

  Full ve maskeli için `preds_valid.csv` dosyaları kullanılır.

## 2. Alt grup tanımları (K3.5 ile aynı, `sonuclar/hata-analizi-betik/hata_kirilim.py`)

- **Popülerlik kademesi:**
  - Train sayımı alınır: P1 float32 sırası, kullanıcı başına son 2 öğe (valid, test) atılır.
  - Öğeler sayıma göre sıralanır: ilk %20 head (741 öğe), sonraki %30 torso (1,111), kalan tail (1,853).
  - Train'de hiç geçmeyen öğe tail sayılır (K3.5 `kademe()` ile aynı).
  - Test'te de **aynı öğe kümeleri** kullanılır. Kademe test hedefinin kademesidir.
- **Geçmiş kovası:** train geçmiş uzunluğu (n−2) için ≤50 / 51–200 / >200. Valid ve test'te aynı kullanıcı bölümlemesidir (1,874 / 2,605 / 1,561), K5 `alt_grup` ile aynı tanım.

## 3. Kimlik denetimi (önce; tutmazsa DUR rc=9)

- Kademe kümeleri 741 / 1,111 / 1,853 olmalı. Valid hedef dağılımı head 3,738, torso 1,699, tail 603 olmalı (K3.5).
- Valid hedefleri, kurulan P1 float32 valid öğesiyle 6,040/6,040 aynı olmalı.
- Test `hedef_item_id`, P1 float32 son öğesiyle 6,040/6,040 aynı olmalı.
- Her test dosyasında kullanıcı-bazlı NDCG@10, `metrics.json` `test_ndcg@10_kullanici_bazli` ile 1e-6 içinde eşit olmalı. Geçmiş kovası değerleri `alt_grup` ile 1e-6 içinde eşit olmalı.
- Her valid dosyasında NDCG@10 4 hanede `metrics.json` `val_ndcg@10` ile eşit olmalı. Maskeli için `sonuclar/hata-analizi-betik/cikti/maskeli_ozet.json` varsa onunla.

## 4. Ölçülenler

- **Kol × protokol × alt grup × bölüm (valid/test):** n, NDCG@10 ve HR@10. Seed başına değer, ort ± sd (ddof=1).
- **Şişme oranı (alt grup başına, bölüm başına):** protokol / full, NDCG@10, seed ortalaması üzerinden. Protokoller pop100, uni100, maskeli.
- **Kol farkı (alt grup başına):** L200−L50, L200−ebeveyn, L50−ebeveyn. Eşli kullanıcı farkı 3 seed üzerinden ortalanır. GA yüzdelik bootstrap, B = 10,000, rng 20261014.

## 5. Okuma (keşifsel, önceden sabit; karar değiştirmez)

- **T1 "şişme sırası":** K3.5 valid bulgusu "örneklenmiş metrik en zayıf alt grupta en çok şişer"di.
  - Test'te ebeveyn için, uni100/full ve pop100/full oranlarında şu iki sıra katı olarak aranır: tail > torso > head ve >200 > 51–200 > ≤50.
  - 4 sıranın 4'ü de varsa "korunuyor", 1–3'ü varsa "kısmen", hiçbiri yoksa "korunmuyor". L50 ve L200 için betimsel.
- **T2 "zayıflık sırası":** Test full NDCG@10'da ebeveyn için head > torso > tail ve ≤50 > 51–200 > >200 sıraları aranır. Valid'le karşılaştırılır.
- **T3 "kol farkı işareti":** 6 alt grup × 4 protokol × 3 karşılaştırma = 72 hücre. Valid ile test arasında işaret uyumu sayılır. Ayrıca GA'sı sıfırı dışlayan hücrelerin kaç tanesinde işaret korunuyor, o da sayılır.
  - Özel hücre: L200−L50, full, 51–200. Bu H03 mekanizma kovasıdır; valid'de −0.0063 [−0.0105, −0.0022]. Test'te işareti ve GA'sı raporlanır.
- Bütün sayılar makalede "keşifsel, test sonrası" etiketiyle yer alır. Test'e bakılarak arama ya da seçim yapılmaz. 72 hücrenin hepsi raporlanır.

## 6. Koşum ve çıktı

- `kosum.py` ile damgalı, yerel CPU: `runs/SINIR_A2-test_s{42,1234,2020}` (run adında `-test`, leaderboard'un doğrulama tablosuna girmez). Varyant `SINIR_A2-test`, hipotez `SINIR`, ebeveyn `baseline_ithal-test_full_s<seed>`.
- `metrics.json` anahtarları `sinir_a2_` önekli.
- Birleştirme: `sonuclar/SINIR_A2.json`, `sonuclar/SINIR_A2_kirilim.csv`, `sonuclar/SINIR_A2_fark.csv`.
