# K5_test_H02: ikinci test açılışı (H02_P2), ayrı beyan

**Ebeveynden farkı:** ağırlık, config ve bölme `H02_P2_tam_s<seed>` ile aynı. Kimlik kapısı geçtikten sonra RecBole `test_data`
ilk açılıştaki dört protokolle değerlendirilir (full, maskeli, pop100, uni100). Yeniden eğitim yok, yerel CPU.

- Köprü: `test_degerlendir_p2.py` (ilk açılış köprüsü `varyantlar/K5_test/test_degerlendir.py`'nin P2 uyarlaması). Plan: `plan.py`.
  Sürücü: `kos.sh` (12 koşum, `scripts/kosum.py` ile sırayla).
- Checkpoint'ler: `ckpt/H02_P2_tam_s{42,1234,2020}/SASRec-{best,last}.pth`. sha256 değerleri `sonuclar/muhurlu/H02_MUHUR.json` →
  `ckpt` bölümünde. Yükleme izin listeli unpickler ile (H03 ve K5 ile aynı liste), reddedilen sınıf yok. Config mühürlü
  `SASRec-last.pth` → `config_dict`'ten alınır ve `runs/H02_P2_tam_s*/h02_ayrinti.json` ile aynı olduğu denetlenir.
  PYTHONHASHSEED eğitimde olduğu gibi seed'e eşit (`h02_egit.py`).
- **Kimlik kapısı (test'ten önce):** maskesiz full valid yeniden üretilir. `runs/H02_P2_tam_s*/metrics.json` ile 4 ondalıkta,
  `valid_per_sample.csv` ile örnek düzeyinde (kesin sıra + eşit skor sayısı) karşılaştırılır. Kapı köprüde test'ten
  önce de sınanır; tutmazsa test_data değerlendirilmez (rc=9). Kapı kayıtları ve teşhis (`kapi_tani.py`, `best` ile `last`
  karşıtı) `kapi/` altında.
- **P2'ye özgü tanımlar:**
  - Hedefin konumu `k`, hedef öğenin kullanıcının RecBole sırasındaki indeksidir. Sıra float32 zaman damgasına göre
    kararlıdır, eşitlikte dosya sırası geçerlidir. Her örnekte RecBole girdi dizisi = `g[k-min(k,L):k]` denetlenir.
  - **Maskeli:** her örnek için `g[:k]` maskelenir. Bu küme o örnekten önceki tüm etkileşimlerdir: train, valid ve aynı
    kullanıcının daha önceki test örnekleri. L'ye kırpılmaz, hedef maskelenmez. Valid'de de tanım aynıdır.
  - **pop100/uni100:** RecBole 1.2.1 örneklenmiş değerlendirmesi P2'de örnekleri kullanıcıya göre gruplar. Bir kullanıcının
    bütün örneklerinin skorlarını tek satıra yazar (çok pozitifli). Köprü aynı negatifleri ve aynı `model.predict`
    skorlarını kullanarak **örnek başına** sırayı da hesaplar. Ana değer (`test_ndcg@10`) örnek başınadır. RecBole'un
    birleşik-satır çıktısı `test_*_recbole_birlesik` adıyla yazılır.
- Run adı `H02_P2-test_<protokol>_s<seed>`, varyant `H02_P2_<protokol>-test`, hipotez `K5-H02`, kuyruk etiketi `k5-test-h02`.

```bash
# workspace kökünden
$PY varyantlar/K5_test_H02/test_degerlendir_p2.py --protokol full --seed 42 --kimlik-kapisi --out <scratch>/kimlik_kapisi_s42.json
$PY varyantlar/K5_test_H02/kapi_tani.py --seed 42 --out <scratch>/kapi_tani_s42.json      # yalnız valid
bash varyantlar/K5_test_H02/kos.sh      # plan yalnız kapısı geçen seed'leri üretir
```

**Kimlik kapısı toleransı (kullanıcı onayı, 2026-10-13):** NDCG/HR/MRR/recall/precision@10 4 ondalıkta ve kullanıcı-ort NDCG@10
6 ondalıkta aynı olmalı. `valid_per_sample.csv`'den farklı çıkan örneklerde |Δsıra| ≤ 1 olmalı, top-10 sınırını geçen örnek 0 ve örnek
NDCG@10 farkı toplamı 0 olmalı. Örnek anahtar kümesi ve sayısı aynı olmalı, checkpoint'in en iyi epoch'u `metrics.json` ile eşleşmeli.
Gerekçe: GPU ve CPU arasındaki float32 farkı (`kapi/kapi_tani_s*.json`). Tanım köprüde `KAPI_TOLERANS` adıyla duruyor ve her kapı
JSON'una `tolerans` + `tolerans_olcum` olarak yazılıyor.
**Örneklenmiş ana değer (kullanıcı onayı, 2026-10-13):** örnek başına değer. RecBole birleşik değer `test_*_recbole_birlesik`
olarak ikincil raporlanıyor.

**Durum:**
- 2026-10-13 00:41–00:42: katı ölçütle kapı üç seed'de GEÇMEDİ (kayıtlar `kapi/*.kati_olcut_GECMEDI.*`). Test çağrılmadı.
- 2026-10-13 ~01:00: onaylı toleransla kapı **3/3 GEÇTİ**. Farklı örnek 5/4/9, max |Δsıra| 1, top-10 sınırını geçen 0,
  NDCG farkı toplamı 0.0 (`kapi/kimlik_kapisi_s*.json`). `plan.py` 12 komut üretiyor.

```bash
# uzun koşum (≈2.6 sa) — şef başlatır
cd <WS> && bash varyantlar/K5_test_H02/kos.sh > varyantlar/K5_test_H02/kos.log 2>&1
# bittikten sonra
cd <WS> && /Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python varyantlar/K5_test_H02/analiz.py
```
`analiz.py` sahte bir kökte (P2 "test" dosyaları valid_per_sample.csv'den uyduruldu, gerçek test kullanılmadı) uçtan uca
sınandı. Valid-full satırı `H02_ikincil.json` ile birebir aynı çıktı (örnek-ort 0.147092, kullanıcı-ort 0.1261, ayrıştırma
+0.020992 / +0.01529 / −0.031823, GA'lar aynı).
