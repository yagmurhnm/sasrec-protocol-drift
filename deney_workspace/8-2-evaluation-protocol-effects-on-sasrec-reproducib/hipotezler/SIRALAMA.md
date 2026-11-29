# Hipotez Sıralaması — 8.2 · SASRec / ML-1M protokol etkisi

*Güncelleme: 2026-10-07 · K4a tur 1 · hazırlayan: hipotez-tasarimcisi*
*Güncelleme: 2026-10-14 · tur 2 (sınırlılık çözümü B1) · hazırlayan: hipotez-tasarimcisi. Aşağıdaki "Tur 2" bölümü eklendi;
tur 1 metni değiştirilmedi. Yalnız "Kullanıcı kararı bekleyen aday — H04" ve "Öldürülen kartlar" bölümlerine tarihli not düşüldü.*

## Tur 2 (2026-10-14): H04, ikinci model kolu

**KULLANICI ONAYI: 2026-10-14 (sınırlılık B1).** Kaynak `orkestrasyon_durumu.md` 2026-10-14: "sınırlılık çözümü A + B1 … B1
ikinci model: GRU4Rec". Bu bir kapsam genişletmesi; protokol, bölme ve veri değişmiyor.

| Sıra | Kart | Tek satır | Bulgu değeri | Olasılık | Maliyet (A100 GPU-saat, merkez [aralık]) | Puan | Onay |
|---|---|---|---|---|---|---|---|
| 1 | **H04** | `model: SASRec → GRU4Rec` (RecBole 1.2.1 varsayılanları), P1, 3 seed, A100; aynı merdiven (full / maskeli / pop100 / uni100 + ikincil Kang) valid'de; tek test açılışı yerel CPU | 5 (hakem R17 major; "sıralama korunur mu?" ve "oran model gücüne bağlı mı?" sorularını yanıtlayabilecek tek kart; karar.md §9-2 sınırlılığını kapatır) | yorumlanabilir sonuç (kapı YEŞİL) ≈ 0.85; ön-kayıtlı (b) sınıfı S1 ∪ S2 ≈ 0.75 | **2.8** [1.0–6.3], üst sınır 8.0 | 5 × 0.85 / 2.8 ≈ **1.5** | **KULLANICI ONAYI: 2026-10-14 (B1)** |

**Neden şimdi, neden tek kart:**
- Tur 1'in üç kartı kapandı (aşağıda). Tek modelle yalnız seviye kayması ölçülebiliyordu. H01, H02 ve hata-analizi kartları
  "sıralama değişimi iddiası H04 gerektirir" notunu taşıyordu.
- Hakem tur 1 R17 aynı eksikliği major olarak işaretledi. Merdiven eğitimsiz olduğu için tek ek maliyet GRU4Rec'in eğitimi.
- Tek kart, tek değişken: modeli değiştirmek. Ayarlı GRU4Rec, resmî GRU4Rec, Pop ve P2'de GRU4Rec ayrı kart adaylarıdır;
  hepsi KULLANICI ONAYI ister (H04 ablasyon planı). Tur başına ≤3 kart sınırının altında kalındı, çünkü kalan bütçenin büyük kısmını
  ve test açılış disiplinini tek temiz bir kol için korumak daha değerli.

**Bütçe (tur 2):**

| Kalem | A100 GPU-saat (merkez) | Aralık | Not |
|---|---|---|---|
| Harcanan (tur 1) | ≈12.6 | — | H02 ≈6.54 (T4/A100 karışık) + H03 ≈6.1 (A100). R9/R11/R12/R13/R14 ve test açılışları yerel CPU, 0 |
| Toplam bütçe | ≈30 | — | 2026-10-09 kullanıcı kararı (a): ~20 → ~30 |
| Kalan | ≈17.4 | — | — |
| H04 duman | 0 | — | yerel CPU, GRU4Rec + SASRec referansı 1'er epoch |
| H04 ön-uçuş | 0.15 | 0.1–0.25 | A100, sıralı; süre kapısı ≤ 80 s/epoch |
| H04 tam | 2.6 | 0.9–6.3 | 3 seed × ~75 epoch × ~45 s (ölçülmedi) |
| H04 merdiven + test | 0 | — | yerel CPU |
| **H04 toplam** | **≈2.8** | 1.0–6.3 | Kart üst sınırı 8.0 → DUR, kullanıcı kararı |
| H04 sonrası kalan | ≈14.6 | 11.1–16.4 | — |

**Şef için uyarılar (tur 2):**
- H04 bir **bulgu** kartı. Leaderboard'da ayrı model satırı; ebeveyn olamaz; konu.md durma kuralına katılmaz.
- Test, çalışmanın **üçüncü** açılışı olacak (yalnız GRU4Rec). Valid kararları ve test analiz betiği önce mühürlenir (kart §Test planı).
- `replikasyon_kapisi.py` çıktıyı sabit `sonuclar/replikasyon.md`'ye yazıyor. GRU4Rec kapısı scratch kökte koşulmalı, yoksa SASRec
  kapı kaydının üzerine yazılır (kart §Replikasyon kapısı).
- Colab'dan dönüşte `.done` dosyaları kosum.py biçiminde olmalı (H02 s1234 dersi).

## Bağlam

- Aile: **A12 (protokol/değerlendirme çalışması)** (`manipulasyon-kutuphanesi.md`, 8.2 eşlemesi). Amaç
  "kazanç" değil, protokolün raporlanan sayıya etkisini ölçmek. Beklenen çıkış B (analiz makalesi).
- Ebeveyn (üç kart için de): `baseline`. SASRec, RecBole 1.2.1 varsayılanları + zorunlu override'lar,
  P1 LOO, full, seed {42, 1234, 2020}. **Valid NDCG@10 0.1426 ± 0.0012** (n=3). Test kilitli, kartlarda
  kullanılmadı. Run_id'ler K3 içe aktarımından sonra kartların Sonuç bölümlerine yazılacak.
- **Eksik girdi:** `sonuclar/hata-analizi.md` yok (K3.5 yapılmadı), `sonuclar/leaderboard.md` yok. Kartlar
  bu yüzden hata kütlesini değil, **literatürün ölçüm hatasını** hedefliyor: protokolü yazılmamış çıpa,
  katalogdaki 0.350 (çıpa §0). Bu A12'nin doğal hedefi. K3.5 bittiğinde H01–H03'ün ikincil kırılımları
  (geçmiş uzunluğu, hedef popülerliği) oradan beslenir.
- Kapanmış kart yok. Bu tur ilk tur.

## Sıra ve gerekçe

Puan = beklenen bulgu değeri (1–5) × olasılık / maliyet (GPU-saat, alt sınır 0.25).

| Sıra | Kart | Tek satır | Bulgu değeri | Olasılık | Maliyet (GPU-saat, merkez [aralık]) | Puan | Onay |
|---|---|---|---|---|---|---|---|
| 1 | **H01** | full → uni100 (+ ön-kayıtlı pop100 alt-koşulu), aynı checkpoint | 4 (makalenin ana tablosunun ilk hücresi, çıpa çelişkisinin açıklaması) | uni100 ~1.0 (retrospektif, zaten ölçüldü); pop100 ~0.8 (beklenen aralıkta) | **0** (CPU) [≤0.2 Colab'da] | 16 (alt sınırla) | **KULLANICI ONAYI GEREKİR** |
| 2 | **H02** | LOO → global zamansal RS 8:1:1, 3 seed yeniden eğitim | 5 (sızıntılı denemenin geçerli sürümü; protokol duyarlılığının en zor ölçülen hücresi) | \|Δ\| ≥ 0.01 iddiası için ~0.6; hangi sonuç çıkarsa çıksın bulgu üretir | **5.1** [3.5–7.0] | 0.59 | **KULLANICI ONAYI GEREKİR** |
| 3 | **H03** | MAX_ITEM_LIST_LENGTH 50 → 200, 3 seed | 4 (RecBole ve orijinal arasındaki farkın bir bileşeni; aynı protokolde gerçek Δ ölçen tek kart) | Δ > +0.003 için ~0.7 | **24** [16–34] | 0.12 | Gerekmez (protokol aynı) |

**Neden bu sıra:**
1. **H01 önce.** Bedava (CPU, yalnız değerlendirme). uni100 bulgusu zaten var, kart onu dürüstçe
   (RETROSPEKTİF beyanıyla) kayda alıyor. pop100 kolu ise gerçek bir ön-kayıt. Yeniden üretim kapısı
   (öldürme kuralı 1–2) aynı zamanda **K3 içe aktarımının doğrulaması** olarak işliyor. Önceki
   checkpoint'lerin orkestra koşucusunda aynı sayıları verdiğini gösteriyor. H02 ve H03'ün ebeveyn
   sayıları buna dayanıyor.
2. **H02 ikinci.** Orta maliyet, en yüksek bulgu değeri. Konu kartındaki "LOO ve zamansal bölme"
   maddesinin şu an tek kanıtı geçersiz (sızıntılı) bir deneme. Geçerli sürüm olmadan makalenin protokol
   tablosu eksik kalır.
3. **H03 üçüncü, kapılı.** Merkezi tahmin tek başına toplam bütçeyi (~20) aşıyor. Süre henüz
   ölçülmedi (FLOP modeli ×5.4, Kang T5 ampirik ×3.4). Ön-uçuştaki **bütçe kapısı** (epoch süresi ≤ 2.4 ×
   baseline) geçilmezse tam aşama başlamaz ve kullanıcı kararı gerekir. **Erken karar önerisi:** H03
   dumanı (yerel CPU, ücretsiz) H02'nin tam koşumuyla paralel yapılabilir. Böylece süre oranı H02 bitmeden
   bilinir.

## Bütçe tablosu

| Kalem | GPU-saat (merkez) | Aralık | Not |
|---|---|---|---|
| H01 | 0 | 0–0.2 | Yerel CPU; Colab'da yapılırsa ≤0.2 |
| H02 | 5.1 | 3.5–7.0 | Ön-uçuş 0.4 + tam 4.7; kural 4 ile 7.0'da kapanır |
| H03 (L=200) | 24 | 16–34 | Ön-uçuş ~1 + tam ~23; **bütçe kapısına bağlı** |
| **Tur 1 toplamı (yazıldığı gibi)** | **~29** | 20–41 | **Bütçeyi (~20) ~9 GPU-saat aşıyor** |
| Toplam bütçe | 20 | — | konu.md (kullanıcı kararı 2026-10-07). Önceki 3 seed baseline'ın ~5.3 GPU-saati bu bütçeden düşülmedi (orkestra dışı, içe aktarım varsayımı) |
| H01 + H02 sonrası kalan | **~14.4** | 12.8–16.3 | H02'ye ~0.3 saat yedek payı bırakıldı |
| H03 sığar mı? | Ancak T4 epoch süresi ≤ ~2.4 × 105 s ise | — | Beklenen ×3.4–×5.4 → **büyük olasılıkla sığmaz** |

**Kullanıcı kararı gerekecek (H03 ön-uçuşundan sonra, en geç):** (a) bütçeyi ~+10 GPU-saat uzatıp
L=200'ü koşmak, (b) **H03b (L=100)** ile değiştirmek, (c) uzunluk taramasını kapatmak. Tur sınırı 6;
tur 1 bütçenin büyük kısmını tüketiyor. Sonraki turlarda yalnız ucuz, değerlendirme-temelli A12 kartları
kalır (aşağıdaki adaylar).

## Opsiyonel alt-kart (yazılmadı, ilk turda koşulmaz)

- **H03b — MAX_ITEM_LIST_LENGTH 50 → 100** (ara nokta, doz-yanıt). FLOP modeli ×2.2, Kang T5
  enterpolasyonu ~×1.9 → 3.3–3.9 dk/epoch → 3 seed × 60 epoch ≈ **10–12 GPU-saat** (aralık 8.3–13.5),
  ön-uçuş ~0.5. Kalan ~14.4 saate **sığar**. Kart, H03'ün ön-uçuş süre ölçümünden **önce** ve H03 tam
  sonucu görülmeden yazılmalı (M1). Beklenen Δ, Klenitskiy/Kang eğrisinin 50–100 bölümünden türetilecek.
  Adlandırma notu: sözleşmede "b" son eki düzeltme kartı için ayrılmış. Orkestratör bu ara noktaya "H03b"
  adını verdi. Karışıklık olmaması için H03'ün olası düzeltmesi "H03c" olur (H03 kartında yazılı).
- *2026-10-14 notu:* H03b açılmadı ve açılmayacak. H03'ün ablasyon planı TUT şartına bağlıydı; H03 ÖLDÜR aldı.

## Kullanıcı kararı bekleyen aday — H04 (kart YAZILMADI)

> *2026-10-14 notu:* **Kart yazıldı → `hipotezler/H04.md`** (KULLANICI ONAYI 2026-10-14, B1; GRU4Rec seçildi). Aşağıdaki
> metin 2026-10-07 hâlidir.

- **H04 — İkinci model (GRU4Rec önerilen; alternatifler BERT4Rec (pahalı), Pop (çok ucuz)):** "Protokol
  model sıralamasını değiştirir mi?" (Krichene & Rendle 2020; Dallmann 2021 T3'te full'de GRU önde,
  uni100'de SASRec önde). Tek modelle H01/H02 yalnız seviye kaymasını ölçebilir, **sıralama değişimi
  iddiası için H04 şart**. Makalenin en değerli parçası olabilir. **Kapsam sorunu:** konu.md "SASRec dışı
  rakip mimarileri yalnız literatür karşılaştırması olarak anılır (yeniden koşulmaz) — kullanıcı aksini
  isterse genişletilir" diyor. Bu yüzden kart yazılmadı, kullanıcı kararı gerekiyor. Tahmini maliyet
  (önceki çalışmanın checklist §9'u): GRU4Rec 3 seed ~3–6 GPU-saat. Pop baseline ise ~0 (yalnız
  değerlendirme) ve konu kapsamını en az genişleten seçenek.

## Sonraki turlar için ucuz A12 adayları (kart değil, not)

Hepsi değerlendirme ya da veri protokolüne dokunuyor, dolayısıyla **KULLANICI ONAYI GEREKİR**.
1. **Full-ranking'de geçmiş maskeleme (açık/kapalı)**, yalnız değerlendirme, ~0 GPU. Önce şu çelişki
   çözülmeli: çıpa §6-2 "RecBole sıralı modelde maskelemiyor" diyor, önceki SUREC-RAPORU §4 "maskeleniyor"
   diyor. K3'te kod okunarak çözülmeli. H01'in oran yorumunu etkiliyor.
2. **Zaman damgası çözünürlüğü / eşitlik kırma**, manifest V5-d. RecBole float32 dönüşümü yüzünden 1,191
   kullanıcının LOO test öğesi, kullanıcının gerçek son etkileşimi değil. timestamp'i int/token olarak
   yüklemek veri yükleyiciye dokunmak sayılır, varyant olarak `varyantlar/` altında yapılabilir. Yeniden
   eğitim gerekir (~5 GPU-saat). Tekrarlanabilirlik bulgusu olarak değerli.
3. **5-core filtre ve RecBole varsayılanı (filtresiz)**, K3 kararına bağlı. Aday kümesi 3,706 → 3,416.
   Yeniden eğitim gerekir.
4. **Negatif sayısı taraması** (uni50/uni500/uni1000), yalnız değerlendirme, ~0 GPU. H01'in doz-yanıt
   ablasyonu.

*2026-10-14 notu:* Madde 1, K3'te çözüldü (maskelenmiyor) ve K3.5 ile K5 testinde merdivenin maskeli basamağı olarak ölçüldü.
H04'te ön-kayıtlı basamak olarak yer alıyor. Madde 2'nin ham-saniye kolu kapsam dışı (kullanıcı, 2026-10-12); A3 (yalnız
yeniden puanlama) ayrı yürüyor. Madde 3 ve 4 açılmadı.

## Şef için uyarılar

- **Durma kuralı uyumu:** konu.md "ardışık 2 tur en iyi varyantın val NDCG@10 kazancı Δ<0.003 → K5"
  diyor. H01 (+0.47) ve H02 (farklı değerlendirme kümesi) bu kurala **katılmamalı**. Bunlar leaderboard'da
  ayrı protokol satırları, "en iyi TUT varyant" olamazlar. Kurala yalnız aynı protokolde Δ ölçen kartlar
  (H03, H03b, dropout gibi) katılır. Şef ya da kullanıcı bunu açıkça onaylamalı. Aksi halde H01'in "kazancı"
  döngüyü yanlış biçimde besler.
- **Kart sayısı:** tur 1'de 3 kart (sınır). pop100, H01'in ön-kayıtlı alt-koşulu olarak yazıldı (aynı
  değişken, farklı değer).
- **Ön-kayıt durumu:** H01'in uni100 kolu retrospektif (kartta beyanlı). H02, H03 ve H01-pop100'ün hiçbir
  koşumu yok, mtime'ları ilk koşumdan önce olacak.

## Kapanmış ve öldürülen kartlar

*2026-10-07: Yok (ilk tur).* Güncelleme 2026-10-14 (deney-tahlilci onayları: `sonuclar/karar.md` §7, `karar-ek-2026-10-13.md` §3):

- **H01 — BULGU (kapandı).** Kill tetiklenmedi. Valid uni100 ×4.28 (RETROSPEKTİF), pop100 ×3.39; ön-kayıtlı [×2.5, ×4.5] tuttu.
- **H02 — BULGU, KÜÇÜK ETKİ (kapandı, kural 5).** P2 − P1 = +0.0045 (örnek-ort), ön-kayıtlı |Δ| ≥ 0.01 iddiası çürüdü.
  Kullanıcı-ort −0.0165. Testte (ikinci açılış) popülasyon bileşeni baskın. Aşama 3 İHLAL kaydı (s2020 süre) duruyor.
- **H03 — ÖLDÜ (kural 1).** Ölme nedeni: ort Δ_val −0.0046 (ebeveyne göre) ve −0.0041 (donanım-eşli L50'ye göre), ikisi de
  ≤ +0.003 eşiğinde; ön-kayıtlı beklenti +0.007 ile +0.026 arasıydı. Kayıp geçmişi 51–200 olan kovada toplandı, kırpma
  mekanizması desteklenmedi. D-2 teşhisi (test sonrası) arıza bulmadı, okuma O1. R14 kaydırma testi M-RB varsayımını desteklemedi.
  Ablasyonu (H03b, dropout) açılmaz. H03 id'si yeniden kullanılmaz; olası düzeltme H03c olurdu.
- Açık kart: **H04** (2026-10-14, tur 2).
