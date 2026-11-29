# SINIR_A3: float32 zaman damgası etkisi, ham-saniye valid hedefleriyle yeniden puanlama (ön-kayıt)

**Etiket: makale sonrası sınırlılık kontrolü.** Kullanıcı onayı 2026-10-14 (A3). Yerel CPU, eğitim yok, test yok, yalnız valid. Ebeveyn checkpoint'leri (`baseline_ithal`, 3 seed) kullanılır.

- **Yazılma zamanı:** 2026-10-14T19:22:12Z (ilk yazım dosya mtime'ı; mühür `varyantlar/SINIR_ortak/ONKAYIT_MUHUR.txt`).
- **Önceden bilinenler:** Yalnız K3.5'in sayıları. Ham saniye sırasıyla valid hedefi 1,978/6,040 kullanıcıda değişiyor (`sonuclar/hata-analizi.md` P2). Sızıntı oranı ve yeniden puanlama hiç hesaplanmadı.
- **Kural:** Koşumdan sonra değiştirilmez. Düzeltme gerekirse tarihli "Ek" yazılır, eşikler değişmez.

## 0. SINIR (açıkça): bu bir YAKLAŞIK ölçümdür

Model, RecBole'un float32 sırasıyla kurulmuş eğitim verisiyle eğitildi. Bu kontrol aynı ağırlıkları, ham-saniye sırasıyla kurulmuş valid hedefleri ve girdileriyle puanlar. Bu yüzden şunu ölçer: "aynı ağırlıklar ham-saniye valid bölmesiyle puanlansa sayı ne olurdu". "P1 ham-saniye sırasıyla baştan kurulup eğitilseydi sayı ne olurdu" sorusunu ölçmez; o soru yeniden eğitim ister ve kapsam dışıdır (K3.5 "Yapılacak (b)").

Ek olarak, ham sıraya göre hedef olan öğe float32 eğitiminde train'de olabilir. Bu durumda model o öğeyi o kullanıcı için eğitimde gördü, yani **sızıntı** var. Sızıntı oranı ölçülür ve raporlanır, sızıntılı kullanıcılar birincil ölçümden dışlanır. Makalede bu ölçüm "yaklaşık, eğitimsiz yeniden puanlama" olarak yazılır.

## 1. Tasarım

- **Sıralar** (`data/ml-1m/ml-1m.inter`, kullanıcı içinde kararlı sıralama):
  - **P1-f32 (RecBole, mevcut):** anahtar (float32 ts, dosya sırası).
  - **P1-ham (alternatif):** anahtar (ham int64 saniye, dosya sırası).
- **Her iki sırada:**
  - valid hedefi = sondan ikinci öğe;
  - girdi = ilk n−2 öğenin son L=50'si, RecBole gibi sola hizalı;
  - maskeli maske = ilk n−2 öğenin kümesi ∪ {0}, hedef maskelenmez (K3.5 tanımı).
- **Skor:** `model.full_sort_predict`, RecBole valid yükleyicisinin kullanıcı ve batch sırasıyla. Sonra `scores[:,0] = −inf` (RecBole `_full_sort_batch_eval` gibi). Full sıra = hedeften yüksek skorlu öğe sayısı. Maskeli sıra, maskeli öğeler dışında bu sayıdır.
- **Kullanıcı kümeleri:**
  - S1 tümü (6,040).
  - **S2 tümü − sızıntılı (BİRİNCİL).**
  - S3 değişen (hedef_ham ≠ hedef_f32).
  - S4 değişen ve sızıntısız.
  - S5 değişen ve sızıntılı.
  - S6 hedefi aynı. Bu kümede yalnız girdi sırası değişebilir; girdisi değişen kullanıcı sayısı ayrıca raporlanır.
- **Sızıntı tanımı:** hedef_ham ∈ train_f32, yani P1-f32 sırasının ilk n−2 öğesi. Değişen kullanıcıda öteki olasılık hedef_ham = test_f32'dir; bu öğe eğitimde görülmedi. İki sayı birlikte raporlanır.

## 2. Kimlik denetimi (önce; tutmazsa DUR)

- **rc=9:** Kurulan P1-f32 girdileri RecBole valid yükleyicisinin `item_id_list` / `item_length` / hedefleriyle 6,040/6,040 **birebir** aynı olmalı.
- **rc=9:** P1-f32 full sırası `runs/baseline_ithal_s*/preds_valid.csv` `sira_0` ile **birebir** aynı olmalı. Maskeli sırası `sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s*.csv` `sira_maskeli` ile **birebir** aynı olmalı. NDCG@10 4 hanede `metrics.json` ile eşit olmalı.
- **rc=8:** Değişen kullanıcı sayısı 1,978 olmalı (K3.5). Değilse tanım uyuşmuyor demektir.

## 3. Ölçülenler

- Her küme × {full, maskeli} × {NDCG@10, HR@10} için şunlar ölçülür:
  - f32 ve ham değerleri, seed başına ve ort ± sd;
  - eşli fark Δ = ham − f32. Kullanıcı farkı 3 seed üzerinden ortalanır, GA yüzdelik bootstrap ile alınır (B = 10,000, rng 20261014);
  - seed başına Δ.
- Sızıntı sayıları: sızıntılı / değişen / 6,040 ve hedef_ham = test_f32 sayısı.
- Hedefi aynı kalıp girdisi değişen kullanıcı sayısı.

## 4. A priori beklenti

- **S2, full NDCG@10 Δ:** [−0.010, +0.010].
  - Gerekçe: hedef yalnız değişen ve sızıntısız kullanıcılarda değişir (≤%33). İki aday öğe 64 sn içinde etkileşilmiş öğelerdir, model bunlara benzer skor vermesi beklenir.
  - Kullanıcı başına NDCG değişiminin ortalaması küçük beklenir.
- **S5 (sızıntılı):** Δ > 0 beklenir (model hedefi eğitimde gördü). Bu yalnız bir beklentidir, kural değildir.

## 5. Yorum kuralı (önceden sabit; S2, full ve maskeli NDCG@10, ayrı ayrı)

- **F1 "ihmal edilebilir (bu yaklaşık ölçümde)":** GA ⊂ (−0.003, +0.003).
- **F2 "belirgin":** |Δ| ≥ 0.003 ve GA sıfırı dışlıyor.
- **F3 "belirsiz":** diğer durumlar.
- Eşik 0.003, proje durma eşiğidir (Δ < 0.003, `konu.md` bütçesi; R14 ile aynı).
- S4, S5 ve S6 betimseldir.
- Makaleye "float32 etkisi ölçülmedi" sınırlılığı yerine şunlar yazılır: okuma, S2 sayısı, sızıntı oranı ve §0 sınırı. Sonuç ne çıkarsa çıksın yazılır.

## 6. Koşum ve çıktı

- `kosum.py` ile damgalı, yerel CPU: `runs/SINIR_A3_s{42,1234,2020}`, varyant `SINIR_A3`, hipotez `SINIR`, ebeveyn `baseline_ithal_s<seed>`.
- `metrics.json` anahtarları `sinir_a3_` önekli; `val_` ve `test_` anahtarı yok.
- Run başına `a3_kullanici.csv.gz`.
- Birleştirme: `sonuclar/SINIR_A3.json` ve `sonuclar/SINIR_A3_kume.csv`.
