# HAKEM_R12: özgün Kang & McAuley değerlendirme protokolü basamağı (ön-kayıt)

**Etiket: hakem sonrası, test sonrası ek kontrol.** Hakem tur 1 R12, kullanıcı onayı KK-5 (2026-10-13). Koşum Colab A100'de kullanıcı tarafından yapılır. Yerel CPU'da yalnız duman koşar ve `runs/`'a yazmaz.

- **Yazılma zamanı:** 2026-10-13T21:12:16Z (dosya mtime; mühür `varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt`). R12 betiği yazılmamıştı, koşum yapılmamıştı.
- **Kural:** Koşumdan sonra değiştirilmez. Düzeltme gerekirse tarihli "Ek" yazılır; eşikler değişmez.
- **Kapsam:** Eğitim yok. Test yok: `test_data` oluşturulduğu anda silinir. Yalnız valid. Ebeveyn 3 checkpoint, sha256 `MUHUR.json` ile eşlenir, izin listeli unpickler kullanılır. TF32 ve AMP kapalı.

## 1. Kang protokolünün tanımı (koddan doğrulandı)

- **Kaynak:** `kang205/SASRec` @ `e3738967fddab206d6eeb4fda433e7a7034dd8b1`. Bu, `notlar/literatur-cipa.md` §1'deki pin, `kang_2020_sasrec_code` atfı. `util.py` 2026-10-13T21:03Z'de raw.githubusercontent'ten okundu: sha256 `60d6ad4e…be51`, 3,533 bayt.
- `evaluate_valid` fonksiyonu:
  - `usernum > 10000` ise 10,000 kullanıcı örneklenir. ML-1M'de 6,040 kullanıcı var, yani **örnekleme yok**: bütün kullanıcılar.
  - `len(train[u]) < 1 or len(valid[u]) < 1` olan kullanıcı atlanır. ML-1M'de yok.
  - Model girdisi: train'in son `maxlen` öğesi, **sola dolgulu**, en yeni öğe son konumda.
  - `rated = set(train[u]) ∪ {0}`. 100 kez `t = np.random.randint(1, itemnum + 1)`. `t ∈ rated` ise yeniden çekilir.
    - Geçmiş öğeleri (train'in tamamı, `maxlen`'e kırpılmadan) negatif olamaz.
    - **Hedef dışlanmaz.** Valid öğesi train'de değilse negatif olarak çekilebilir.
    - Negatifler arası tekrar dışlanmaz.
  - Aday listesi [hedef] + 100 negatif, tekrarlar dahil 101 öğe. `rank = (−skor).argsort().argsort()[0]`. Tekrar eden negatif ayrı aday sayılır.
  - NDCG@10 = 1/log2(rank+2) (rank < 10 ise), HR@10 = 1[rank < 10]. Kullanıcı ortalaması alınır.
  - RNG tohumlanmaz.

## 2. Bu kontroldeki uygulama ve özgün koddan farklar (makalede yazılacak)

- **Aynı olanlar:** aday kümesi kuralı (geçmiş dışlanır, hedef dışlanmaz, tekrar sayılır, 100 negatif); bütün kullanıcılar; LOO valid hedefi; rank tanımı.
- **Farklı olanlar:**
  1. **Ağırlıklar ve girdi.** Model bizim RecBole ebeveynimizdir: CE, L=50, d=64, dropout 0.5. Girdi RecBole biçimindedir: sola hizalı, sağa dolgulu, son 50 öğe. Kang'ın modeli ve girdisi kullanılmaz. Bu basamak yalnız **değerlendirme protokolünü** değiştirir.
  2. **Öğe sırası ve bağlar.** Geçmiş ve hedef RecBole'un P1 sırasıdır (float32 zaman, eşitlikte dosya sırası). Kang'ın ön-işleme sırası kullanılmaz.
  3. **Öğe uzayı.** RecBole iç kimlikleri 1..3,706 (`itemnum` = 3,706). Kang'ın yeniden numaralandırması ile aynı küme büyüklüğüdür.
  4. **Bağ (eşit skor).** `argsort` kararlı değildir; bağda rank tanımsızdır. Hedefin kendi kopyası negatif çekilirse bu bir bağdır. **Birincil:** yalnız hedeften kesin büyük skorlar sayılır (bağ hedef lehine). Ek olarak kötümser sınır verilir: ≥ sayılır, hedefin kopyaları dahil. Bağ olan kullanıcı sayısı yazılır.
  5. **RNG.** Kang tohumlamaz. Biz `np.random.RandomState(s_n)` kullanırız; negatif seed'ler R11 ile aynı: {s, 101, 202, 303, 404}. Kullanıcılar Kang'daki gibi kullanıcı kimliği sırasıyla (token 1..6040) dolaşılır.
  6. **Bölüm.** Yalnız valid (`evaluate_valid`). Kang'ın T3 değeri 0.5905 testtir (`evaluate`: girdiye valid öğesi eklenir). Bizim test kilidimiz bu kontrolde açılmaz.

## 3. Ölçülen

- Seed ve negatif seed başına: Kang-valid NDCG@10 ve HR@10, birincil ve kötümser.
- 5 çekiliş üzerinden ortalama ± sd.
- **Analitik beklenti** (aynı koşumun skorlarından): a_u = hedeften yüksek skorlu, geçmişte olmayan öğe sayısı; M_u = 3,706 − |geçmiş_u|. Tekrar sayıldığı için rank ~ Binom(100, a_u/M_u) **kesin**tir. Buradan E[NDCG@10], E[HR@10] ve varyans çıkar.
- **Merdiven:** full 0.1426 → maskeli full 0.1888 → pop100 0.4832 → uni100 0.6105 → **Kang (uni100, geçmiş dışlanmış)**. Valid, ebeveyn.

## 4. Kimlik denetimi (önce; tutmazsa DUR rc=9)

- Full skorların sırası `runs/baseline_ithal_s*/preds_valid.csv` `sira_0` ile eşit. A100 toleransı: |Δ| ≤ 1, top-10 geçen 0, NDCG fark toplamı 0. CPU'da birebir.
- Full NDCG@10 4 hanede eşit.
- Geçmiş maskeli sıra (`a_u`), `sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s*.csv` `sira_maskeli` ile aynı toleransla eşit. Bu K3.5'in maske tanımıdır: train öğeleri, hedef hariç.
- Uygulama denetimi (DUR değil, raporlanır): 5 çekilişin ortalaması ile analitik beklenti arasında |z| ≤ 3.

## 5. Beklenen aralıklar ve yorum kuralı

- **A priori:** Kang-valid NDCG@10 ∈ [0.62, 0.72], HR@10 ∈ [0.82, 0.92]. Her seed'de RecBole uni100'den (0.6088 / 0.6111 / 0.6117) büyük olmalı.
  - Gerekçe: Geçmiş öğeleri maskesiz full'de top-10'un ortalama 3.3'ünü kaplıyor (ZAY-001). RecBole uni100 negatiflerinin %4.4'ü geçmişten (CFG-016). Kang bunları dışlar.
  - Hedefin kendi kopyası ve tekrar sayımı etkiyi biraz azaltır, çok küçük.
- **K1 "basamak tutarlı":** Kang > RecBole uni100, 3/3 seed. Merdivene eklenir. Giriş'teki 0.5905 çıpası ile ilişki şöyle yazılır: "aynı protokolde bile değer model ve eğitimle değişir; bizim valid değerimiz X, Kang'ın test değeri 0.5905". Değer kıyaslanabilir hâle gelir ama eşleşmesi beklenmez: model, girdi, bölüm ve L farklı.
- **K2 "beklenmedik yön":** Kang ≤ RecBole uni100 en az bir seed'de. Uygulama teşhisi yapılır, sonuç raporlanır.
- **Analitik denetim |z| > 3:** uygulama hatası şüphesi. Teşhis edilip yazılır.
- Sonuç ne çıkarsa çıksın yazılır.

## 6. Koşum ve çıktı

- `kosum.py` ile damgalı (Colab A100): `runs/HAKEM_R12_s*`, varyant `HAKEM_R12`, ebeveyn `baseline_ithal_s<seed>`, `--gpu-zorunlu`.
- `metrics.json` anahtarları `hakem_` önekli.
- Run başına `r12_kullanici.csv.gz`. Birleştirme: `sonuclar/HAKEM_R12.json`.
