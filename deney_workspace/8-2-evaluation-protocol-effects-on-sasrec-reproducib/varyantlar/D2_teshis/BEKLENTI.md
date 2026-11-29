# D-2 teşhisi: ön-kayıt (BEKLENTI)

- **Yazılma zamanı:** 2026-10-13T08:49:44Z (yerel 11:49:44 +0300). Bu sırada `teshis.py` hiç çalıştırılmamıştı, yalnız `py_compile` ile derlenmişti. sha256 `a85dcdef…3238`.
- **Yazan:** deney-yurutucu. **Onay:** kullanıcı, 2026-10-13, "TEŞHİS KOŞ" (`orkestrasyon_durumu.md`).
- **Konu:** H03'te L 50→200 literatürün tersi yönde çıktı. Valid Δ (L200 − L50) −0.0041, GA [−0.0066, −0.0017]. Test Δ −0.0051. Kayıp 51–200 kovasında toplanıyor (−0.0063).
- **Kural:** Bu dosya, koşumdan sonra değiştirilmez. Sonradan bir düzeltme gerekirse dosyanın sonuna tarihli bir "Ek" yazılır; eşikler değişmez.
- **Kapsam:**
  - Eğitim yok, test yok. `test_data` üzerinde hiç dönülmez; nesne oluşturulduğu anda silinir.
  - Her checkpoint'in sha256'sı `sonuclar/muhurlu/H03_MUHUR.json` ile eşlenir. Dosyalar izin listeli unpickler ile açılır.
  - Test kilidi bu teşhisten önce açılmıştı (K5). Bu yüzden bulgu makalede **test sonrası teşhis** olarak beyan edilir. H03 kartının üst tablosu ve kararı değişmez.

## 0. Kod okuması: RecBole 1.2.1'de doğru beklenti

| öğe | kod | sonuç |
|---|---|---|
| Padding yönü | `data/dataset/sequential_dataset.py` `data_augmentation`: `new_dict[list_field][i][:length] = value[index]` | Diziler **sola hizalı, sağa padding'li**. Öğeler 0..ℓ−1'de, padding (0) ℓ..W−1'de. |
| Konum indeksi | `sasrec.py:96-99` `position_ids = arange(item_seq.size(1))` | Yuvadaki öğe t, konum satırı t'yi kullanır. Konum **en eski öğeden** sayılır. En yeni öğe (son sorgu) ℓ−1'dedir ve kullanıcıdan kullanıcıya değişir. L=200'de ℓ ≤ 50 olan bir dizi yalnız 0..ℓ−1 satırlarını kullanır. ℓ=150 olan dizinin son sorgusu satır 149'dadır. Kang'ın özgün SASRec'inden farklıdır: orada sola padding vardır ve son öğe hep L−1'dedir. |
| Maske | `abstract_recommender.py:175` `get_attention_mask` + `layers.py:460` | Anahtar padding maskesi (`item_seq != 0`) ve nedensel üçgen (`tril`) birlikte uygulanır. Toplamsal −10000 kullanılır (−inf değil). İki katmanda aynı maske var. |
| Çıktı konumu | `sasrec.py:113` `gather_indexes(output, item_seq_len − 1)` | Son katmanın ℓ−1. konumu alınır. |
| Kayıp | `sasrec.py` `calculate_loss` | CE yalnız toplanan (ℓ−1) konumda hesaplanır. Her önek ayrı bir örnektir. |
| `item_embedding[0]` | `padding_idx=0`, ama `_init_weights` bu satırı da N(0, 0.02²) ile doldurur | Padding vektörü sıfır değildir. Etkisizliği tamamen maskeye bağlıdır. |

**Sonuç: padding miktarından bağımsızlık beklenir.** Bu mimaride son çıktı yalnız 0..ℓ−1 yuvalarının öğelerine ve konum satırlarına bağlıdır. Gerekçe: padding hep ℓ−1'in sağındadır, nedensel maske sağı görmez, anahtar maskesi padding'i dışlar, konumlar soldan sayıldığı için genişlik değişince içerik yuvalarının konumu değişmez. Dolayısıyla aynı dizi L200 modelinde genişlik 50 ile de 200 ile de verilse çıktı **aynı olmalıdır** (yalnız kayan nokta toplama sırası farkı kabul edilir). Bu bağımsızlık bozulursa padding yolu bağlı değil demektir.

## 1. Birim denetimleri (b)

- **Ortak düzen:**
  - Gerçek eğitilmiş ağırlıklar kullanılır: her seed için `H03_len200_tam` (L=200) ve `baseline_L50_tam` (L=50).
  - Girdi sentetiktir. Öğeler `torch.Generator().manual_seed(0)` ile [1, n_items) aralığından çekilir.
  - eval modu (dropout kapalı) ve `torch.use_deterministic_algorithms(True)`. Veri kümesi kurulmaz.
  - Uzunluklar ℓ ∈ {1, 2, 7, 20, 21, 30, 49, 50}. L200'e ek olarak {51, 120, 121, 150, 199, 200}.
  - Fark ölçüsü: `forward` çıktısı (64-boyut) üzerinde max |Δ|.
- **Eşikler:** beklenen ≤ 1e-5. **ARIZA** > 1e-4. Aradaki değerler "geçti ama beklenen dışında" diye raporlanır.

| # | ölçülen | beklenen | ARIZA |
|---|---|---|---|
| b1 | Padding genişliği: aynı dizi, genişlik W ∈ {ℓ, 50, 64, L} ∩ [ℓ, L]. Ayrıca toplu ile tekil koşum | max \|Δ\| ≤ 1e-5, top-10 aynı | > 1e-4 ya da top-10 değişir → **padding yolu bağlı değil** |
| b2 | Nedensel maske: ℓ'den sonraki yuvalara padding yerine rastgele gerçek öğe konur, ℓ aynı kalır | ≤ 1e-5 | > 1e-4 → gelecek sızıyor (nedensel maske bağlı değil) |
| b3 | Padding maskesi. (i) Yapısal: `get_attention_mask` = [j ≤ i ve seq[j] ≠ 0 ise 0, değilse −10000], birebir. (ii) İşlevsel: 5 ve 12. yuvalar iç sıfır yapılır (ℓ = 30, 120; L50'de 30, 40), sonra `item_embedding[0]` += 10·N(0,1) ile bozulur. Sağ padding'li dizi de aynı bozulmayla sınanır | (i) birebir eşit; (ii) ≤ 1e-5 | (i) eşit değil ya da (ii) > 1e-4 → **padding maskesi bağlı değil** |
| b4 | `gather_indexes`. (i) `forward` = son katman[ℓ−1], birebir. (ii) `forward(seq, ℓ−1)` ile son öğesi sıfırlanmış dizinin `forward(·, ℓ−1)`'i. (iii) Duyarlılık: `forward(seq, ℓ−1)` ile `forward(seq, ℓ)` arasındaki fark | (i) birebir; (ii) ≤ 1e-5; (iii) ≥ 1e-3 | (i) değil, (ii) > 1e-4 ya da (iii) < 1e-3 → **item_seq_len / çıktı konumu yanlış** |
| b5 | Konum indekslemesi. (i) Kanca ile `position_ids = arange(genişlik)` kontrol edilir. (ii) Konum satırı p bozulur (+N(0,1); L200'de p=120, L50'de p=20). L200'de ℓ ∈ {121, 150, 199, 200} etkilenmeli, ℓ ∈ {30, 50, 120} etkilenmemeli. L50'de ℓ ∈ {21, 30, 49, 50} etkilenmeli, ℓ ∈ {2, 7, 20} etkilenmemeli | (i) birebir; (ii) etkilenenlerde ≥ 1e-3, etkilenmeyenlerde ≤ 1e-6 | Herhangi bir sapma → **konum gömmesi indekslemesi bağlı değil** |
| b6 | Konum tablosu: biçim (L200 200×64, L50 50×64) ve satır normları. L200 için 0–49, 50–198 ve 199 grupları; L50 için 0–48 ve 49. Başlangıç bandı [0.12, 0.20], çünkü N(0, 0.02²) satırının normu 0.02·√64 = 0.16 | Biçim doğru; 50–198 satırları başlangıç bandının dışında (eğitilmiş). Normların değerine dair önceden bir öngörüm yok | Biçim yanlışsa ya da L200'de 50–198 satırlarının ≥ %50'si bantta iken 0–49'un ≤ %10'u bantta ise → "eğitilmemiş satır imzası" (**destekleyici** ARIZA; tek başına karar verdirmez) |
| b7 | Gradyan akışı: eval modunda `calculate_loss` (CE) → `backward` → sıfır olmayan konum satırları. Vakalar L200'de {30,150}, {30}, {200}; L50'de {10,40}, {10}, {50} | Satır p'ye gradyan gelir ⇔ p < max(ℓ). Desen birebir | Desen farklı → **eğitimde konum yolu bağlı değil** |
| b8 | Determinizm: aynı girdiyle iki `forward`, ayrıca `model.training` | Birebir eşit; `training=False` | Eşit değil |
| b9 | Betimsel, ARIZA'sı yok. Eğitim öneklerinin son-sorgu konumu sayımı (`ml-1m.inter`'den): konum = min(önek uzunluğu, L) − 1. Train önek toplamı 982,089 olmalı | Toplam = 982,089 (kart değeri). Öngörüm: L50'de konum 49 yoğun (bütün uzun önekler), L200'de 49–198 her biri seyrek, 199 yoğun | Toplam ≠ 982,089 → sayım yanlış, b9 rapor edilmez |

## 2. Valid teşhisi (a), L200 checkpoint'leri (3 seed)

- **Kollar:** Hepsi maskesiz full ranking, RecBole `Trainer._full_sort_batch_eval`. Kova, valid öncesi train geçmiş uzunluğudur (k = n − 2), H03 kartıyla aynı.
  - **U** (kesiksiz): L200 modeli, eğitimdeki gibi (genişlik 200).
  - **T** (kırpık): girdinin son 50 öğesi, sola hizalı, genişlik 200. Ek denetim **T50**: aynı öğeler genişlik 50 ile verilir.
  - **B**: donanım-eşli `baseline_L50_tam`, `runs/baseline_L50_tam_s*/preds_valid.csv` kullanıcı sırası. K3.5'te 9 checkpoint'in yerel yeniden puanlamasıyla doğrulanmıştı.
- **Girdi denetimi:** Her kullanıcı için U girdisi = geçmişin son min(k, 200) öğesi; seq[:ℓ] ≠ 0 ve seq[ℓ:] = 0 (sola hizalı). T girdisi = son min(k, 50) öğe. Bu yüzden k > 50 kullanıcılarda T ile B **aynı öğeleri** görür. Uyuşmazlıkta DUR (rc=8).

### Deterministik denetimler

| # | ölçülen | beklenen | ARIZA / DUR |
|---|---|---|---|
| a1 kimlik | U'nun RecBole valid NDCG@10 ve HR@10 değerleri `runs/H03_len200_tam_s*/metrics.json` ile karşılaştırılır (4 hane): 0.1391 / 0.1372 / 0.1379. Kova NDCG `alt_grup` ile, kullanıcı sırası `preds_valid.csv` ile karşılaştırılır | 4 hane eşit. Kova \|Δ\| ≤ 1e-5. Kova n'leri 1,874 / 2,605 / 1,561. Sıra farkı: K3.5'te bildirilenle aynı, yani s42'de 1 kullanıcı (#5643, ±1), s1234'te 1 kullanıcı (#1158, ±1), s2020'de 0. Hepsi top-10 dışında | NDCG değişen kullanıcı > 0, sıra farkı > 10 kullanıcı ya da \|Δ\| > 1, ya da kova/4 hane tutmazsa **DUR rc=9**. Ölçüm geçersiz sayılır ve T hesaplanmaz |
| a3 ≤50 işlemsiz | ≤50 kovası (k ≤ 50, n=1,874): T = U olmalı, çünkü kırpma bu kullanıcılarda hiçbir şey yapmaz | 0 kullanıcıda sıra farkı; max \|skor Δ\| ≤ 1e-6 (beklenen birebir 0) | Herhangi bir fark → **ARIZA** (kırpma ya da padding yolu) |
| a4 genişlik | T (genişlik 200) ile T50 (genişlik 50), 6,040 kullanıcı. Gerçek veride b1'in karşılığı | NDCG değişen 0 kullanıcı; ±1 sıra farkı ≤ 10 kullanıcı; max \|skor Δ\| ≤ 1e-4 | Aşılırsa → **ARIZA** (padding genişliği çıktıyı etkiliyor) |

### Ölçülen nicelikler

- Kovalar: genel, ≤50, 51–200, >200, >50 havuz (n=4,166) ve betimsel 51–100 / 101–200. Her kovada NDCG@10 ve HR@10.
- Farklar: Δ_TU = T − U, Δ_TB = T − B, Δ_UB = U − B. Her biri seed-eşli olarak verilir (ort ± std, n=3).
- GA: kullanıcı düzeyi %95 GA. Kullanıcı metriği 3 seed üzerinden ortalanır, sonra yüzdelik bootstrap yapılır (B=10,000, rng 20261013). Seed varyansı GA'ya girmez.

**Beklenen:**
- **≤50:** Δ_TU = 0 (deterministik, a3). Δ_TB ≈ −0.0010, H03'teki değerle aynı olmalı, çünkü T = U.
- **Genel T:** [0.127, 0.145] aralığında. U = 0.1381; aşağıdaki Δ_TU aralığı [−0.015, +0.010] kullanıcıların %69'una (4,166/6,040) uygulanınca 0.1381 − 0.0103 ile 0.1381 + 0.0069 çıkar.
- **>50 kovaları:** Yön için güvenilir bir öngörüm yok. Literatür bu kurulumda (CE, RecBole sağa padding) çıpa vermiyor.
  - Makul bölge: Δ_TU ∈ [−0.015, +0.010] ve Δ_TB ∈ [−0.015, +0.005].
  - Bağlantı: Δ_TB = Δ_TU + Δ_UB. H03'te ölçülen Δ_UB değerleri: 51–200'de −0.0063, >200'de −0.0041.
  - Mekanizma hipotezi M-RB (b9, arıza değil): L200'de son sorgu konumu 49 yalnız tam 50 uzunluklu öneklerle eğitilir, L50'de ise bütün uzun öneklerle. Bu hipotez doğruysa T < B beklenir, yani okuma O1. Bu hipotez **sınanmaz, yalnız tutarlılığı** gözlenir.

### Ön-kayıtlı okuma (birincil kova >50 havuz, kullanıcı GA'sına göre, mekanik)

| okuma | koşul | anlamı |
|---|---|---|
| **O1 ağırlık kaynaklı** | GA(Δ_TB) üst < 0 **ve** GA(Δ_TU) alt ≤ 0 | Aynı 50 öğeyi gören L200 ağırlıkları L50'den kötü. Kırpma L200'ü düzeltmiyor. Açık, uzun girdinin çıkarımda verilmesinden değil, eğitimin ürettiği ağırlıklardan kaynaklanıyor. Konum/padding yolunu **suçlamaz** (b geçtiyse). |
| **O2 girdi kaynaklı** | GA(Δ_TU) alt > 0 **ve** GA(Δ_TB) 0'ı kapsar | Kırpma L200'ü L50 düzeyine getiriyor. Zararı >50 öğe vermek yapıyor. b geçtiyse bu, mekanik bir kopukluk değil, uzun bağlamın bu kurulumda işe yaramaması (dikkat seyrelmesi ya da seyrek eğitilmiş konumlar). b düştüyse ARIZA ile tutarlı. |
| **O3 karışık** | GA(Δ_TU) alt > 0 **ve** GA(Δ_TB) üst < 0 | İkisinden de pay var. |
| **O4 belirsiz** | yukarıdakilerin hiçbiri | n=3 ve bu GA ile ayırt edilemiyor. |

### ARIZA ve İNCELE (valid tarafı)

- **A5, ARIZA sinyali:** 51–200 ya da >200 kovasında 3-seed ortalama Δ_TU ≥ **+0.015** ve GA alt > 0.
  - Anlamı: uzun girdi yolu işlevsel olarak bozuk.
  - Gerekçe: +0.015, ölçülen en büyük açığın (−0.0063) 2 katından fazla. Bu kadar düzeltme, ≤50 kovasında aynı girdide eşit olan iki modelden L200'ün kısa girdide L50'yi belirgin biçimde geçmesini gerektirir. Bu, L200'ün uzun girdiyle sistematik olarak bozulduğunu gösterir.
- **İNCELE (arıza değil, ayrı teşhis):**
  - Δ_TB, [−0.015, +0.005] aralığının dışında.
  - ya da Δ_TU ≤ −0.03, yani kırpma L200'ü çok sert düşürüyor.

## 3. "Konum gömmesi / padding yolu bağlı değil" hangi sonuç demektir

1. **Doğrudan ve karar verici:** b1, b2, b3, b4, b5, b7 ya da b8'den herhangi biri ARIZA verirse. Gerçek veri tarafında karşılıkları a3 (≤50'de kırpma işlemsiz değil) ve a4 (genişlik 200 ile 50 farklı).
2. **İşlevsel sinyal:** A5. Kırpma L200'ü ölçülen açığın çok ötesinde düzeltiyorsa uzun konum yolu bozuk demektir.
3. **Destekleyici:** b6'daki eğitilmemiş satır imzası. Tek başına karar verdirmez.

- **Bağlı ama mekanizma başka:** Bunların hiçbiri yoksa konum/maske/padding yolu bağlıdır. O1, O2, O3 okumaları o durumda arıza değildir; açığın nereden geldiğini (ağırlık mı, girdi mi) betimler.
- **Makaleye giden cümle:** "kod denetimi + birim denetimi + kırpma deneyi" sonuçlarıyla değiştirilir. Nihai yorum deney-tahlilci'nindir.

## 4. Süre ve kaynak (tahmin, ölçülmedi)

- **Referans ölçüm:** K5'in L200 full koşumları yerel M3 Pro CPU'da sürdü. Veri kurulumu 6.5–8.0 s, valid geçişi 5–9 s, koşum başına toplam 18.5–23.5 s (`runs/H03_len200-test_full_s*/test_tani.json`, `.done`).
- **Seed başına bu betik:** veri ~8 s, kimlik geçişi ~8 s, üç girdi biçimi × ~8 s, birim denetimleri birkaç saniye, kullanıcı başına Python döngüsü ~10 s. Toplam **~1–2 dk/seed** CPU tahmin ediliyor. `birlestir` (bootstrap 7 kova × 3 fark × 10,000) ~1 dk.
- **Toplam:** ~5 dk. CPU başka bir işle paylaşılırsa daha uzun sürer.

## Ek 1: 2026-10-13T08:56Z ((a) hiç koşulmadan önce; eşik değişmedi)

- **08:50Z, ilk koşumdan önce:** §2'deki "Genel T" aralığında bir aritmetik hata vardı, düzeltildi: [0.130, 0.145] → [0.127, 0.145]. Bu aralık, ön-kayıtlı Δ_TU bölgesinden mekanik olarak türetiliyor; karar kuralı değildir.
- **08:52Z:** (b) birim denetimleri ve b9, duman olarak 3 seed'de koşuldu (`--yalniz-birim`; veri kümesi kurulmadı, valid'e dokunulmadı). Sonuçlar `duman/s*/teshis_birim_duman.json` dosyalarında, özet README'de.
- **08:55Z:** `birlestir` §3'e uyduruldu. b6 artık karar girdisi `konum_padding_yolu_ARIZA`'ya katılmıyor, ayrı bir "destekleyici" alanda raporlanıyor. Bunun dışında betikte değişiklik yok. Yeni sha256 `c316157e…9866`.
