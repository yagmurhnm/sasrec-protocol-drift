# D2_teshis: H03 ters yönü için konum/maske/padding teşhisi (test sonrası, yalnız çıkarım)

**Ebeveynden farkı:** `H03_len200_tam_s*` checkpoint'leri olduğu gibi kullanılır. Ağırlık, config ve bölme aynıdır. Değişen tek şey, valid girdisinin son 50 öğeye kırpılmış biçimiyle de puanlanmasıdır. Buna sentetik birim denetimleri eşlik eder. Eğitim yok, test yok.

- Ön-kayıt: `BEKLENTI.md` (2026-10-13T08:49Z, betik koşulmadan önce yazıldı; Ek 1 08:56Z).
- Betik: `teshis.py`.
  - `seed` alt komutu bir seed için (b) birim denetimlerini (L200 ve L50 checkpoint'leri) ve (a) valid teşhisini (L200) yapar.
  - `birlestir` alt komutu 3 seed'i birleştirir: GA, ön-kayıtlı okuma O1–O4, ARIZA/İNCELE.
- Güvenlik:
  - sha256 `sonuclar/muhurlu/H03_MUHUR.json` ile eşlenir, izin listeli unpickler kullanılır.
  - `test_data` oluşturulduğu anda silinir, üzerinde dönülmez.
  - `metrics.json`'da `val_` ya da `test_` anahtarı yok; anahtarlar `teshis_*` önekli. Böylece leaderboard'a karışmaz.
- Kimlik: kesiksiz L200 valid sonucu `runs/H03_len200_tam_s*/metrics.json` (4 hane, kovalar) ve `preds_valid.csv` ile karşılaştırılır. Tutmazsa rc=9 ile durulur, kırpık sonuç üretilmez.
- L50 kolu `runs/baseline_L50_tam_s*/preds_valid.csv`'den okunur. Bu dosya K3.5'te yerel yeniden puanlamayla doğrulanmıştı.
- Çıktılar:
  - `runs/D2_teshis_s<seed>/`: `teshis.json` (bütün denetimler), `teshis_kullanici.csv` (kullanıcı başına üç girdi biçiminin sırası ve L50 sırası), `metrics.json`.
  - `sonuclar/D2_teshis.json`: birleşik sonuç.

## Nasıl koşulur (şef)

K5_test_H02 bittikten sonra, workspace kökünden:

```bash
bash varyantlar/D2_teshis/kos.sh > varyantlar/D2_teshis/kos.log 2>&1
```

- `kos.sh`, `komutlar.txt`'teki 3 `kosum.py` satırını sırayla koşar: run `D2_teshis_s{42,1234,2020}`, hipotez `D2`, ebeveyn `H03_len200_tam_s<seed>`, kuyruk `d2-teshis`, zaman sınırı 20 dk.
- Seed koşumlarının hepsi rc=0 ise ardından `birlestir` koşar.
- `K5_test_H02/kos.sh` hâlâ çalışıyorsa başlamaz (rc=3). `D2_ZORLA=1` ile bu denetim geçersiz kılınır.
- Var olan run'ı `kosum.py` rc=2 ile atlar, üzerine yazmaz.
- Bitince: `python scripts/kosum.py --kok . durum` → `D2_teshis_s*` hepsi `BİTTİ rc=0 metrics=var` olmalı.

**Tahmini süre (CPU, ölçülmedi):**
- Seed başına ~1–2 dk: veri ~8 s, kimlik geçişi + 3 girdi biçimi × ~8 s, kullanıcı başına döngü ~10 s, birim ~3 s.
- `birlestir` ~1 dk. Toplam ~5 dk.
- Dayanak: K5'in L200 full koşumları 18.5–23.5 s/koşum sürdü; veri kurulumu 6.5–8.0 s, valid geçişi 5–9 s.

## Duman (2026-10-13T08:52Z, yalnız (b) ve b9, `--yalniz-birim --threads 2`, 3 seed; valid'e dokunulmadı)

- Seed başına ~3 s. 3 seed × 2 checkpoint = 6 checkpoint'in hepsinde mühür eşleşti ve b1–b8 **GEÇTİ**. Hepsi ön-kayıtlı "beklenen" aralığında. Ham çıktı `duman/s*/teshis_birim_duman.json`.
- **b1:** padding genişliği 50/64/200 ve toplu/tekil koşum; max |Δ| 7.2e-7 ile 1.4e-6 arası; top-10 aynı.
- **b2, b3:** fark tam 0. Nedensel maske ile, iç sıfırlı ve sağ padding'li dizide padding vektörü bozulduğunda bile böyle. Yapısal maske birebir.
- **b4:** gather birebir. Duyarlılık en az 0.13.
- **b5:** `position_ids` = arange(genişlik). Bozulan satır yalnız ℓ > p olan dizileri etkiledi; ℓ ≤ p olanlarda fark tam 0.
- **b7:** gradyan deseni "p < max ℓ" ile birebir.
- **b6:** konum tablosu L200'de 200×64, L50'de 50×64. Başlangıç bandında [0.12, 0.20] hiç satır yok (oran 0.0).
  - L200 satır normu medyanı, 50–198 satırlarında: s42 1.126, s1234 0.844, s2020 0.972.
  - 0–49 satırlarında: 1.596, 1.326, 1.377.
- **b9:** train önek toplamı 982,089 (kartla aynı). Son-sorgu konumu sayıları:
  - L50, konum 49: 720,169.
  - L200, konum 49: 4,166.
  - L200, konum 50–198: medyan 2,388 (min 1,572, max 4,131).
  - L200, konum 199: 336,031.
  - L200 eğitim örneklerinin %72.9'unun son konumu ≥ 50.
- Bu duman (b)'nin tam koşumunun yerini tutmaz. Tam koşum aynı denetimleri `kosum.py` altında yeniden yapar.
