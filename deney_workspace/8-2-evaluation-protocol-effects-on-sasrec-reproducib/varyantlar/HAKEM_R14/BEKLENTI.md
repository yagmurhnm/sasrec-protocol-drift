# HAKEM_R14: L200 son-sorgu konumu kaydırma testi (ön-kayıt)

**Etiket: hakem sonrası, test sonrası ek kontrol (post-hoc keşif).** Hakem tur 1 R14 (iii), kullanıcı onayı KK-5 (2026-10-13). Koşum Colab A100'de kullanıcı tarafından yapılır. Yerel CPU dumanı `runs/`'a yazmaz.

- **Yazılma zamanı:** 2026-10-13T21:13:11Z (dosya mtime; mühür `varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt`). R14 betiği yazılmamıştı, koşum yapılmamıştı.
- **Kural:** Koşumdan sonra değiştirilmez. Düzeltme gerekirse tarihli "Ek" yazılır; eşikler değişmez. H03 kartı ve kararı (ÖLDÜR) değişmez.
- **Kapsam:** Eğitim yok. Test yok: `test_data` oluşturulduğu anda silinir. Yalnız valid, maskesiz full. L200 checkpoint'leri `ckpt/H03_len200_tam_s*/SASRec-best.pth`, sha256 `H03_MUHUR.json` ile eşlenir, izin listeli unpickler kullanılır. TF32 ve AMP kapalı, deterministik algoritmalar açık.
- **Ön-kaydı yazanın önceden bildiği sayılar** (D-2, `sonuclar/D2_teshis.json`). U = L200 doğal, T = L200 son-50 kırpık, B = L50 (A100):

  | geçmiş | U | T | B |
  |---|---|---|---|
  | ≤50 | 0.1758 | 0.1758 | 0.1768 |
  | 51–200 | 0.1380 | 0.1385 | 0.1443 |
  | >200 | 0.0928 | 0.0891 | 0.0969 |
  | >50 | 0.1211 | 0.1200 | 0.1265 |

  Okuma O1 (ağırlık kaynaklı), ARIZA yok.
- **b9 sayımı** (eğitim öneklerinin son-sorgu konumu, L200): konum 0–48 medyan 5,421; konum 49 4,166; konum 50–198 medyan 2,388 (min 1,572); konum 99 2,857; konum 199 336,031 (D2T-038…040).

## 1. Sınanan varsayım (M-RB, Tartışma'da "sınanmadı")

- RecBole 1.2.1'de diziler sola hizalı, sağa dolgulu. Son sorgu ℓ−1 konumunda (D2 §0).
- L200'de 0–198 konumları son sorgu olarak seyrek denetlenir. Kayıp yalnız `gather(ℓ−1)`'de hesaplanır. 199. konum yoğun denetlenir.
- **M-RB öngörüsü:** Sorgu iyi denetlenen 199. konuma taşınırsa başarım belirgin artmalı.
- **Eğitimsiz sınama:** Girdi, son öğesi p konumuna gelecek biçimde sağa kaydırılır.
  - Soldaki konumlar 0 (dolgu) olur; `item_seq_len = p+1`.
  - RecBole dikkat maskesi `item_seq > 0` anahtar dolgusunu her katmanda dışlar (D2 b3: iç sıfır ve dolgu vektörü bozulunca fark tam 0).
  - Nedensel maske p'nin sağını göstermez.
  - Böylece çıktı yalnız gerçek öğelere ve onların konum satırlarına bağlıdır.

## 2. Kollar (L200 checkpoint, 3 seed, maskesiz full valid)

"Kc@p" kolu: geçmişin son min(k, c) öğesi, son öğe p konumunda olacak biçimde [p−m+1, p] aralığına konur (m = min(k, c)). Geri kalan konumlar 0'dır; `item_seq_len = p+1`, genişlik 200.

| kol | tanım | not |
|---|---|---|
| **V0** | doğal RecBole girdisi: son min(k,200) öğe, sola hizalı | **kimlik:** `runs/H03_len200_tam_s*/preds_valid.csv` |
| **K50@49** | son 50 öğe, sorgu 49 | k ≥ 50'de D2 T ile aynı: **kimlik:** `runs/D2_teshis_s*/teshis_kullanici.csv` `sira_kirpik50_w200`. k < 50'de sağa kaydırılmış |
| **K50@99** | son 50 öğe, sorgu 99 (denetim 2,857) | doz kolu |
| **K50@199** | son 50 öğe, 150–199 konumlarında, sorgu 199 | **hakemin önerisi (iii)** |
| **K100@99** | son 100 öğe, sorgu 99 | ikincil |
| **K200@199** | son 200 öğe, sorgu 199 | k ≥ 200'de V0 ile aynı (**iç kimlik**); k < 200'de sağa kaydırılmış |

- Kovalar: geçmiş uzunluğu k ≤50 (n=1,874), 51–200 (2,605), >200 (1,561), >50 (4,166).
- B kolu: `runs/baseline_L50_tam_s*/preds_valid.csv`.
- Fark: kullanıcı farkı 3 seed üzerinden ortalanır. GA %95, kova içinde kullanıcı bootstrap'ıyla (B=10,000). Seed başına değerler ayrıca verilir.

## 3. Kimlik denetimi (önce; tutmazsa DUR rc=9)

- **V0:** NDCG@10 ve HR@10 `metrics.json` ile 4 hanede eşit. Kova NDCG `alt_grup` ile |Δ| ≤ 1e-5. Kullanıcı sırası `preds_valid.csv` ile eşit. Tolerans: ≤ 10 kullanıcı, |Δ| ≤ 1, NDCG değişen 0. D2 a1 ile aynı; CPU'da s42 ve s1234'te birer ±1 farkı bilinir.
- **K50@49** (k ≥ 50 kullanıcıları): D2 `sira_kirpik50_w200` ile aynı tolerans.
- **K200@199** (k ≥ 200): V0 ile aynı tolerans. Beklenen birebir eşitlik.
- Girdi denetimi: her kullanıcıda kaydırılmış dizinin gerçek öğeleri = geçmişin son m öğesi, sıra korunmuş, [p−m+1, p] konumlarında. Uyuşmazlıkta DUR rc=8.

## 4. Karşılaştırmalar ve eşikler (önceden sabit)

Eşikler, H03'ün ölçeğine göre seçildi (kart kural 1: +0.003):
- **"belirgin iyileşme":** Δ ≥ +0.003 ve GA alt > 0.
- **"iyileşme yok":** GA üst < +0.003.
- **"belirsiz":** ikisinin dışı.

Karşılaştırmalar:
- **C1 (birincil, saf konum etkisi, içerik sabit):** K50@199 − K50@49, kova >50. Aynı 50 öğe, sorgu 49'dan 199'a. M-RB "belirgin iyileşme" öngörür.
- **C2 (birincil, aynı içerik):** K200@199 − V0, kova 51–200. Sorgu 50–198'den 199'a. M-RB "belirgin iyileşme" öngörür.
- **C3 (O1 sınaması):** K50@199 − B, kova >50. Aynı son-50 girdi.
  - GA üst < 0 ise: "konum taşındığında da L200 < L50; D2 O1 (ağırlık kaynaklı) kayıpsız kalır".
  - GA 0'ı kapsıyor ya da > 0 ise: "kayıp sorgu konumuna bağlı; O1 daralır".
- **C4 (betimsel, R14 sorun 1):** >200 kovasında K50@199 − V0. Sorgu zaten 199'da; yalnız bağlam 200 → 50.
- **Doz (betimsel):** K50@99 − K50@49 (>50). M-RB, denetim 2,857 < 4,166 olduğu için ≤ 0 öngörür. Tüm k için K50@p ve K200@199 kova tablosu verilir.

## 5. Yorum kuralı

- **R14-D "M-RB destekleniyor":** C1 ve C2 "belirgin iyileşme". Makale: "eğitimsiz kaydırma testi, sorgu konumu varsayımını destekliyor (post-hoc)".
- **R14-Ç "M-RB'nin öngörüsü tutmadı":** C1 ve C2 "iyileşme yok".
  - **Sınır:** Kaydırılmış girdi eğitimde hiç görülmeyen bir biçimdir: dizi 0. konumdan başlamıyor. Dağılım dışı ceza M-RB kazancını örtebilir. Bu yüzden R14-Ç varsayımı **kesin çürütmez**.
  - Makale: "eğitimsiz kaydırma testi varsayımı desteklemedi; kaydırma dağılım dışı olduğundan kesin çürütme sayılmaz".
  - M-RB Tartışma'da "sınandı, desteklenmedi" diye yazılır, mekanizma iddiası düşer.
- **R14-K "karışık":** diğer durumlar. Olduğu gibi raporlanır.
- **Sağa-dolgu varsayımı (D2T-038…040):** Bu sayımlar betimseldir ve değişmez. R14 yalnız nedensel rollerini sınar.
- Sonuç ne çıkarsa çıksın yazılır.

## 6. Koşum ve çıktı

- `kosum.py` ile damgalı (Colab A100): `runs/HAKEM_R14_s*`, varyant `HAKEM_R14`, ebeveyn `H03_len200_tam_s<seed>`, `--gpu-zorunlu`.
- `metrics.json` anahtarları `hakem_` önekli.
- Run başına `r14_kullanici.csv`. Birleştirme: `sonuclar/HAKEM_R14.json`.
