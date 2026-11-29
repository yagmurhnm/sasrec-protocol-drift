# K5 Karar Taslağı: SASRec (RecBole 1.2.1) / MovieLens-1M protokol etkisi

*deney-tahlilci, mod: karar · 2026-10-13 · Bu dosya bir taslaktır; çıkışı kullanıcı seçer. Kullanıcı 2026-10-12'de **B'yi seçti** (`orkestrasyon_durumu.md` karar satırı "K5 çıkış yolu (b) ANALİZ makalesi"). Bu taslak seçimi kanıtla gerekçelendirir ve A/C'nin neden uygun olmadığını kayda geçirir.*
*Kurallar: Her sayı bir dosyadan alındı ve kaynağı satırında yazıyor. Testten sonra yeni arama ya da koşum yapılmadı. `hipotezler/`, `runs/`, `leaderboard*`, `orkestrasyon_durumu.md` dosyalarına dokunulmadı.*

---

## 0. Özet

| | |
|---|---|
| **Seçilen çıkış** | **B: GEÇEMEDİ, ANLAŞILDI → analiz makalesi** (kullanıcı, 2026-10-12). Tahlilcinin önerisi de B |
| Neden A değil | TUT alan kart yok, dolayısıyla kazanan yok. Aynı protokolde Δ ölçen tek kart (H03) ÖLDÜR aldı. Test bunu doğruladı: full L200−L50 **−0.0051 [−0.0074, −0.0028]** |
| Neden C değil | Replikasyon **YEŞİL**: val NDCG@10 0.1426 ± 0.0012, literatür aralığı 0.0910–0.1687, tolerans ±0.007. Kilitli test 0.1343 de aralıkta. Önceki çalışmanın 6 test değeri 4 ondalıkta birebir yeniden üretildi |
| Tez | §5 |
| Kırmızı bayrak | 11 (S: 1, D: 4, I: 6). Hiçbiri sonuçları geçersiz kılmıyor. Hepsi makalede yazılacak (§8) |
| A-listesi | 18 satırın 8'i tam, 6'sı kısmi, 4'ü açık ya da eksik (§10). K6 Faz 2'den önce kapanması gerekenler: günlük turları, başarısız denemeler tablosu, ablasyon rolünün beyanı |

---

## 1. Girdiler

`sonuclar/test-acilis.{md,json}`, `sonuclar/leaderboard-test.md`, `sonuclar/leaderboard.md`, `sonuclar/replikasyon-kapisi.md`, `sonuclar/replikasyon.md`, `sonuclar/hata-analizi.md`, `sonuclar/H0{1,2,3}_ikincil.json` (kartlar üzerinden), `hipotezler/H01.md H02.md H03.md SIRALAMA.md`, `gunluk/deney-gunlugu.md`, `notlar/literatur-cipa.md`, `orkestrasyon_durumu.md` (2026-10-12/13 satırları), `konu.md`. Bağlam için `makale_workspace/sasrec-protokol-etkisi/notes/{brief.md, taslak.md, literature.md §0, §8}`.

`sonuclar/ablasyon.csv` **yok**. Kazanan olmadığı için ablasyon anlamsız. Rolü §10'da açıklanıyor.

---

## 2. İstatistik (D2): test, tek açılış

Test kilidi 2026-10-12T22:53:04 ile 2026-10-13T00:23:13 arasında **bir kez** açıldı. 36/36 koşum rc=0 bitti, yeniden eğitim yapılmadı (`test-acilis.md` §1–2). Ebeveynin test full ve uni100 değerleri önceki çalışmadan zaten biliniyordu. Bu açılış altı değeri de birebir yeniden üretti (`leaderboard-test.md` §6). Teste bakıldıktan sonra hiçbir seçim değişmedi.

### 2.1 Ana tablo: test NDCG@10, ort ± std, n=3 (`leaderboard-test.md` §1)

| Protokol | ebeveyn (T4, L50) | L50 (A100) | L200 (A100) |
|---|---|---|---|
| full (maskesiz) | 0.1343 ± 0.0021 | 0.1341 ± 0.0034 | 0.1290 ± 0.0013 |
| geçmiş-maskeli full | 0.1808 ± 0.0014 | 0.1780 ± 0.0030 | 0.1758 ± 0.0021 |
| pop100 | 0.4550 ± 0.0015 | 0.4520 ± 0.0057 | 0.4481 ± 0.0027 |
| uni100 | 0.5780 ± 0.0021 | 0.5751 ± 0.0018 | 0.5767 ± 0.0028 |

H02_P2 bu açılışta test edilmedi. Tam checkpoint'leri yerelde yok ve talimat verildiğinde kart n=2 idi (`test-acilis.md` §2).

### 2.2 Kol farkları (test). GA kullanıcı düzeyinde eşli bootstrap; p seed-eşli t, n=3 (`leaderboard-test.md` §2)

| Protokol | Fark | NDCG@10 Δ [%95 GA] | p | HR@10 Δ [%95 GA] |
|---|---|---|---|---|
| full | L200 − L50 | **−0.0051 [−0.0074, −0.0028]** | 0.074 | −0.0052 [−0.0096, −0.0006] |
| full | L200 − ebeveyn | −0.0053 [−0.0077, −0.0030] | 0.063 | −0.0053 [−0.0095, −0.0010] |
| full | L50 − ebeveyn | −0.0003 [−0.0023, +0.0018] | 0.935 | −0.0001 [−0.0040, +0.0038] |
| maskeli | L200 − L50 | −0.0022 [−0.0049, +0.0004] | 0.125 | −0.0036 [−0.0081, +0.0008] |
| maskeli | L200 − ebeveyn | −0.0050 [−0.0076, −0.0024] | 0.062 | −0.0057 [−0.0102, −0.0010] |
| maskeli | L50 − ebeveyn | −0.0028 [−0.0048, −0.0006] | 0.324 | −0.0020 [−0.0055, +0.0015] |
| pop100 | L200 − L50 | −0.0039 [−0.0064, −0.0014] | 0.354 | +0.0007 [−0.0034, +0.0047] |
| pop100 | L50 − ebeveyn | −0.0030 [−0.0050, −0.0011] | 0.519 | −0.0040 [−0.0070, −0.0010] |
| uni100 | L200 − L50 | +0.0016 [−0.0008, +0.0040] | 0.598 | **+0.0061 [+0.0025, +0.0097]** |
| uni100 | L50 − ebeveyn | −0.0030 [−0.0048, −0.0011] | 0.292 | −0.0037 [−0.0063, −0.0010] |

- Seed-eşli t testlerinin hiçbiri p<0.05 vermedi. Tek istisna full L200−L50 MRR@10 (p=0.038) (`test-acilis.md` §5). D2'ye göre bu çalışmada **"anlamlı" kelimesi kullanılmaz**. Bunun yerine "kullanıcı düzeyi GA sıfırı dışlıyor (seed varyansı hariç); n=3 seed'de seed-eşli p = …" kalıbı kullanılır.
- Kazanan yok. Bu yüzden "baseline vs kazanan" testi yerine en yakın karşılık olan **H03 kolunu** veriyoruz.

### 2.3 Validation → test

Test/valid oranı 12 hücrenin hepsinde 0.934 ile 0.957 arasında (`leaderboard-test.md` §4). En düşük oran L200 full (0.934), en yüksek ebeveyn maskeli (0.957). Ayar yapılmamış ebeveyn de aynı bantta düşüyor (0.942–0.957). Düşüş bu yüzden aşırı ayar işareti değil, test konumunun (kullanıcının son öğesi) özelliği. Kol sırası 4/4 protokolde, fark işaretleri 12/12'de korunuyor. Ayrıntı §7'de.

---

## 3. Üç çıkış için kanıt tablosu

| Ölçüt | A. GEÇTİ (iyileştirme) | **B. GEÇEMEDİ, ANLAŞILDI (analiz)** | C. TEKRARLANAMADI (tekrarlanabilirlik raporu) |
|---|---|---|---|
| Ön koşul (dongu-pipeline K5) | Kazanan test'te baseline'ı p<0.05 ve pratik marjla geçmeli, bayrak olmamalı | Kazanç yok ya da anlamsız, ama neden mekanizma düzeyinde açıklanmış | Replikasyon SARI ya da KIRMIZI kalmış |
| Kanıt | **Karşılanmıyor.** TUT alan kart yok (H01 ve H02 bulgu kartı, ebeveyn olamaz; H03 ÖLDÜR). H03'ün testi ters yönde: full L200−L50 −0.0051 [−0.0074, −0.0028], L200−ebeveyn −0.0053 [−0.0077, −0.0030] (`leaderboard-test.md` §2). Δ<0.003 durma kuralına giren başka varyant yok (`leaderboard.md`) | **Karşılanıyor.** (i) Protokol duyarlılığı: aynı ağırlıklarla test NDCG@10 0.1343 → 0.1808 → 0.4550 → 0.5780 (`test-acilis.md` §4). (ii) Tek şampiyon yok: L200−L50 farkının büyüklüğü ve HR@10 işareti protokole göre değişiyor (−0.0052 → +0.0061). (iii) Varyans ≥ etki: L50 A100−T4 farkı ve H03 farkları n=3 seed'de p 0.06–0.94. (iv) H03'ün olumsuz sonucunun mekanizması kısmen açıklandı (§6.3). (v) H02 küçük etkisi zıt yönlü üç bileşene ayrıştırıldı (`H02.md`) | **Karşılanmıyor.** Replikasyon **YEŞİL**: 0.1426 ± 0.0012, lit. 0.0910–0.1687 ±0.007 (`replikasyon.md`). Test 0.1343 de aralıkta (`replikasyon-kapisi.md` §4). Kayıtlı ve yeniden hesaplanan değerler arasındaki fark 3 seed × 5 metrikte 0.0000 (`replikasyon-kapisi.md` §2) |
| Katalog hedefi "0.350 üzeri" | Ulaşılamaz ve doğrulanamaz bir hedef (`literatur-cipa.md` §0: 0.350 hiçbir kaynakta yok, full bandı 0.08–0.19) | Hedefin kendisi bir protokol yazımı sorununun örneği. Bulgu olarak kullanılır (0.350, full 0.14 ile pop100 0.48 arasında kalıyor; `H01.md` Öğrenilen) | C'nin konusu olabilirdi, ama çıpa doğrulanamadığı için "tekrarlanamadı" değil "çıpa yanlış" |
| Tez taslağı | "L=200, SASRec'in ML-1M NDCG@10'unu artırır." **Ölçümle çelişiyor, yazılamaz** | §5 | "RecBole SASRec, ML-1M'de bildirilen 0.350'yi tekrarlayamaz." Yanıltıcı: hedef doğrulanamadı, kaynaklı aralık tekrarlandı |
| Katkı adayı | yok | §6 (4 katkı) | Yalnız yan katkı: "katalog çıpası doğrulanamadı". B'de §6/K1 içinde anılır |
| **Güç** | — | **En güçlü (önerilen, seçildi)** | Zayıf |

Not: Bu çalışma tasarımı gereği zaten B'ye dönüktü (`SIRALAMA.md` Bağlam: "Aile A12… Beklenen çıkış B"). Bu bir ön-kayıt bilgisidir ve makalede yazılmalıdır. B, A'nın başarısız kalmasından sonra seçilmiş bir sığınak değil, baştan hedeflenen çıkıştır.

---

## 4. Seçilen çıkış: B, gerekçe

1. **Mekanizma açıklandı (D3).** RecBole'un raporlanan değerinin protokole bağlılığı dört basamakta ölçüldü. Her basamağın kodu da gösterildi: maskesiz full `history_index=None` (`replikasyon-kapisi.md` §5), örneklenmiş modlarda geçmiş dışlanmıyor ve popülerlik tüm veriden sayılıyor (`H01.md` Protokol kaydı), zaman damgası float32 (`hata-analizi.md` P2).
2. **Negatif sonuç ön-kayıtlı.** H03'ün beklentisi (+0.007 ile +0.026) ve öldürme kuralı koşumdan önce yazıldı (`sonuclar/muhurlu/H03_kart_onkayit.md`, mtime 2026-10-09T11:55:25; ilk koşum 2026-10-10T18:35). Test aynı yönü verdi.
3. **Replikasyon sağlam.** B'nin "kötü baseline" eleştirisine açık olmaması için gerekli olan D-temel çizgi koşulu sağlandı.
4. **Başka kanıt gerekmiyor.** A için kazanan aramak yeni tur ister ve bütçe izin verirdi (harcanan ≈12.6 GPU-saat / 30: H03 ≈6.1, H02 ≈6.54; `orkestrasyon_durumu.md`, `H02.md` Bütçe). Ancak test açıldıktan sonra yapılacak her arama D1 gereği beyan edilmek zorunda kalır ve kullanıcı K5'e tur 1'den sonra kendi kararıyla girdi. Bu bir süreç notudur. Durma kuralı (ardışık 2 tur Δ<0.003) **tetiklenmedi**, K5'e kullanıcı kararıyla geçildi. Makalenin "Deney kaydı" bölümünde böyle yazılmalı.

---

## 5. Tez cümlesi (taslak)

> **"RecBole 1.2.1 SASRec'in MovieLens-1M'deki NDCG@10'u, aynı eğitilmiş ağırlıklarla yalnız değerlendirme protokolü değiştirilerek test kümesinde 0.134'ten 0.181'e (geçmiş maskesi, ×1.35) ve 0.578'e (uni100, ×4.30) çıkıyor. Buna karşılık ön-kayıtlı tek mimari müdahale, yani dizi uzunluğunu 50'den 200'e çıkarmak, değeri yalnız −0.005 değiştiriyor ve bu küçük farkın işareti bile protokole bağlı (HR@10: full −0.005, uni100 +0.006). Dolayısıyla protokolü yazılmamış tek sayılık SASRec karşılaştırmaları yorumlanamaz."**

Dayanak: `test-acilis.md` §4 (ebeveyn 0.1343 / 0.1808 / 0.5780; oranlar ×1.346 / ×4.303), `leaderboard-test.md` §2 (L200−L50 full NDCG −0.0051, HR@10 full −0.0052 / uni100 +0.0061).

Kısa sürüm (Özet için): "Aynı ağırlıklar, dört protokol: SASRec'in ML-1M NDCG@10'u 0.13 ile 0.58 arasında değişiyor. Dizi uzunluğunun etkisi bu aralığın yaklaşık yüzde biri ve işareti protokole bağlı."
"Yaklaşık yüzde biri" hesabı: 0.0051 / (0.5780 − 0.1343) = %1.15. "Yüzde birinden küçük" yazılmamalı.

`taslak.md`'deki "bir ila iki büyüklük mertebesi" ifadesinin sağlaması (test): maske basamağı +0.0465 / |−0.0051| ≈ ×9 (bir mertebe), uni100 basamağı +0.4437 / 0.0051 ≈ ×87 (yaklaşık iki mertebe). İfade tutuyor.

---

## 6. Katkı listesi (≤4)

| # | Katkı | Sayısal dayanak | Kaynak dosya | Literatür konumu (`literature.md` §8) |
|---|---|---|---|---|
| **K1** | **Aynı ağırlıklarla dört basamaklı protokol merdiveni**, valid ve test, 3 kol × 3 seed. Geçmiş maskesi basamağı dahil | Test ebeveyn: full 0.1343 → maskeli 0.1808 (×1.346 ± 0.013) → pop100 0.4550 (×3.388 ± 0.048) → uni100 0.5780 (×4.303 ± 0.064). Valid: 0.1426 → 0.1888 (×1.32) → 0.4832 (×3.39) → 0.6105 (×4.28) | `test-acilis.md` §4, `leaderboard-test.md` §1, §3; `H01.md` Ölçülen; `hata-analizi.md` P1 | Örnekleme kısmı bilinen bir sonuç (Krichene & Rendle, Petrov ×3.7, Dallmann), bağlam olarak verilir. Maske basamağı için önceki çalışma bulamadık |
| **K2** | **Ön-kayıtlı negatif sonuç ve protokole bağımlılığı:** CE + dropout 0.5 altında L 50→200 kazanç getirmiyor. Küçük farkın büyüklüğü ve HR@10 işareti protokole göre değişiyor | Valid L200−L50 −0.0041 [−0.0066, −0.0017]. Test: full −0.0051 [−0.0074, −0.0028], maskeli −0.0022 [−0.0049, +0.0004], uni100 +0.0016 [−0.0008, +0.0040]. HR@10 full −0.0052 / uni100 +0.0061 (iki GA da sıfırı dışlıyor). uni100/full oranı kola bağlı: L200 ×4.472, L50 ×4.291. Beklenti +0.007 ile +0.026 arasıydı. Kang T5 uni100 +0.030, Klenitskiy full +0.021 | `H03.md` Sonuç; `leaderboard-test.md` §2, §3; `hata-analizi.md` §4.2 | Kang ve Klenitskiy ile çelişiyor (BCE). CE altında 50/200 karşılaştırması için önceki çalışma bulamadık |
| **K3** | **Örneklenmiş değerlendirmenin şişmesi alt gruplara göre heterojen.** Modelin en zayıf olduğu gruplar en çok şişiyor, bu yüzden full'de görünen zayıflıklar örneklenmiş protokolde gizleniyor | Valid uni100/full: tail ×6.55, head ×3.93; float32 bağı olmayan kullanıcılarda ×9.31, bağ 3–9'da ×3.18; boşluk >30 gün ×12.84. Bağsız %38.5 kullanıcıda full NDCG@10 0.0444 | `hata-analizi.md` §4.1, Z4 | Toplu sapma biliniyor (Cañamares & Castells, Krichene & Rendle). Alt grup çarpanları için önceki çalışma bulamadık |
| **K4** | **İki yazılmamış protokol ayrıntısının ölçülmüş etkisi:** (a) RecBole zaman damgasını float32'ye çeviriyor (~64 sn çözünürlük); (b) zamansal bölmede ortalama birimi | (a) Ham saniyeye göre valid hedefi 1,978/6,040 kullanıcıda (%32.7) farklı olurdu (`hata-analizi.md` P2). (b) P2−P1 örnek-ortalamada +0.0045, kullanıcı-ortalamada **−0.0165 [−0.0252, −0.0078]**. İşaret her seed'de dönüyor. Bileşenler: ağırlık +0.0210, sabit popülasyon +0.0153 [+0.0012, +0.0291], popülasyon −0.0318 (`H02.md`). **Yalnız valid** | `hata-analizi.md` P2; `H02.md` "İşaret dönüşü" | (a) Zaman damgası çakışması biliniyor (SplitLight, Hidasi). Çerçevenin float32 dönüşümünün çakışmayı büyütmesi için önceki çalışma bulamadık. (b) Bölme etkisi biliniyor (Meng, Ji, Gusak). Ortalama birimine bağlı işaret dönüşü için önceki çalışma bulamadık |

Dil kuralı: "ilk kez" denmez. "Aramamızın sınırları içinde önceki çalışma bulamadık" denir (`taslak.md` Açık sorular).
K4(b) H02 testi yapılmadığı için valid ile sınırlı. Makalede "test edilmedi" ibaresi aynı tabloda yer almalı.

---

## 7. Tur tahlili: kart başına karar

| Kart | Karar | Ölçüm okuması | Bayrak | Öğrenilen (tek cümle) |
|---|---|---|---|---|
| **H01** (full → uni100/pop100) | **TUT: BULGU** (kart TUT/ÖLDÜR ikiliğini uygulamaz; kill tetiklenmedi) | Valid uni100 0.6105 ± 0.0015 (×4.28), pop100 0.4832 ± 0.0030 (×3.39), yeniden üretim farkı 0.0000. Test ×4.303 / ×3.388 (`test-acilis.md` §4). Ön-kayıtlı pop100 aralığı [×2.5, ×4.5] tuttu | I-1: uni100 kolu RETROSPEKTİF, kanıt değeri yalnız yeniden üretim. Leaderboard p (3.7e-06) anlamsız, raporlanmaz (`H01.md`) | Aday kümesi değişince aynı ağırlığın NDCG@10'u ×3.4 ile ×4.3 arasında şişiyor. 0.350 çıpası full ile pop100 arasında kalıyor |
| **H02** (LOO → global zamansal 8:1:1) | **TUT: BULGU, KÜÇÜK ETKİ (kural 5)**. Tahlilci kural 5 kararını ve aşama 3 İHLAL kapanışını **onaylar** (eşik gevşetilmedi, kayıt kalıyor; kaynak 148 epoch, Σepoch = 9256.5 birebir) | Örnek-ort 0.1471 ± 0.0010 vs P1 0.1426 → +0.0045. 0.003 ≤ \|Δ\| < 0.01 → "küçük etki, ≥0.01 iddiası çürüdü". Bağımsız bootstrap GA [−0.0053, +0.0141] sıfırı kapsıyor. Kullanıcı-ort 0.1261 → −0.0165 [−0.0252, −0.0078] | D-3: işaret dönüşü. I-4: karışık donanım (s42 T4; s1234 epoch 10–99 A100; s2020 epoch 76–147 A100). I-5: s42 `.done` şef yeniden damgası (kullanıcı onayı 2026-10-13). I-6: test edilmedi. Seed farkı s1234 +0.0025 tek başına 0.003'ün altında | Bölmenin etkisi tek sayı olarak raporlanamaz. Net +0.0045, zıt yönlü üç büyük bileşenin toplamı ve işaret ortalama birimine bağlı |
| **H03** (L 50 → 200) | **ÖLDÜR (kural 1)**. İNCELE (kural 5) valid ortalamada tetiklenmedi | Valid: −0.0046 (ebeveyn), −0.0041 (L50), ≤ +0.003. Test aynı yönde, biraz daha büyük: −0.0053 / −0.0051. Mekanizma testi ters: kayıp 51–200 kovasında −0.0063 [−0.0105, −0.0022], ≤50 kovasında ≈0 (`H03.md`) | D-2: literatüre ters yön. Test full L200−L50 −0.0051, kural 5 eşiği −0.005'in altında. Ama eşik Δ_val üzerinde tanımlı ve D1 gereği test karar girdisi değil. Seed farklarının 3/6'sı (valid) −0.005'in altında. Konum, maske ve padding denetimi açılmadı. Hafifletici: ≤50 kovasında girdi aynı ve Δ ≈ 0 | CE + dropout 0.5 altında uzun bağlam kazanç getirmiyor. Kayıp, geçmiş öğelerini tekrar önermeyle uyumlu (maskeli valid −0.0007), ama testte maske kaybı yalnız donanım-eşli kolda kapatıyor |
| **K3.5** (hata analizi) | **TUT, bir revizyon notuyla** | Kapı GEÇTİ: 6 zayıflık + 2 protokol bulgusu. Maskeli L200−L50 valid −0.0007 [−0.0035, +0.0020], test −0.0022 [−0.0049, +0.0004]: ikisi de sıfırı kapsıyor. Fakat maskeli L200−ebeveyn testte −0.0050 [−0.0076, −0.0024] | D-4: "maske L200 kaybını siliyor" okuması testte **yalnız donanım-eşli karşılaştırmada** (L200−L50) geçerli (`test-acilis.md` §5). Makale bu cümleyi ebeveyne göre kuramaz | Başarının büyük kısmı aynı oylama patlamasından geliyor (bağsız kullanıcılarda 0.0444). Örneklenmiş protokol en zayıf alt grupları en çok şişiriyor |

**Başarısız denemeler tablosu (D4) için satırlar:**

1. H03: "CE + dropout 0.5 altında L 50→200: valid Δ −0.0041 (L50) / −0.0046 (ebeveyn); maskeli valid −0.0007; uni100 valid +0.0005; test full −0.0051, maskeli −0.0022. Kazanç yok. Mekanizma: kırpma hipotezi desteklenmedi, kayıp 51–200 kovasında."
2. Önceki çalışmanın sızıntılı zaman kesiti: GEÇERSİZ, test çiftlerinin %97.6'sı train'de var (`replikasyon-kapisi.md` §6).
3. H02 ön-kayıtlı "|Δ| ≥ 0.01" iddiası çürüdü (+0.0045).
4. Süreç arızası: H02 s1234 için elle yazılmış sahte `rc=0` damgası, karantinaya alındı (`runs_kesik/H02_P2_tam_s1234_kesik4`; `H02.md` Öğrenilen).

---

## 8. Kırmızı bayraklar (S / D / I)

Biçim: kural · ölçülen · beklenen ve kaynak · yapılacak.

| # | Grup | Bayrak | Ölçülen | Beklenen / kaynak | Yapılacak |
|---|---|---|---|---|---|
| S-1 | S | Toplama aracı aşama filtrelemiyor (sonuç hatası değil, araç hatası) | `leaderboard.py` H02_P2'yi n=3 0.1345 ± 0.0222 olarak topluyor (s42'de ön-uçuşu sayıyor). `--test yalniz` test dosyalarının üzerine yazıyor | Doğru değer, elle doğrulanmış 0.1471 ± 0.0010 (`leaderboard.md` H02 notu; `test-acilis.md` §6) | Kanıt defteri (Faz 2) `leaderboard.py`'den değil, `runs/*/.done` + `varyantlar/K5_test/analiz.py` çıktısından türetilir. Aşama filtresi kullanıcı onaylı (2026-10-13), uygulanana kadar `leaderboard.py` yeniden koşulmaz |
| D-1 | D / I-aşırı etki | **Maskeli değer literatürün üst ucunu aşıyor** | Maskeli ebeveyn valid 0.1888, test 0.1808 | Full-LOO literatür üst ucu F11 0.1687 (len 200, dropout 0.2). SASRec ailesinin tavanı F10 0.1857 (`literatur-cipa.md` §2a, §5). Kapı aralığı [0.084, 0.1757] | Bu sayı **protokol farkıdır, iyileşme değildir**: maskeli ile maskesiz (kaynaklarda maske çoğunlukla yazılmamış), filtresiz ile 5-core, valid ile test farklı. Makalede kıyas satırı "maske durumu" sütunuyla verilir. "SOTA" ya da "iyileşme" dili yasak (`brief.md` kullanıcı isteği) |
| D-2 | D (beklenti-ihlali) | H03 literatüre ters yönde | Valid −0.0041, test −0.0051. Kart beklentisi +0.007 ile +0.026 | Kang T5 +0.030 (uni100, BCE), Klenitskiy +0.021 (full, BCE) (`literatur-cipa.md` §5b). CE altında doğrudan çıpa yok | Kod hatası hipotezi için mevcut kanıt: config farkı yalnız `MAX_ITEM_LIST_LENGTH`, `uzunluk_tutarsiz` = 0, parametre +9,600 (kartla aynı), ≤50 kovasında Δ −0.0010 [−0.0053, +0.0033]. Padding ve konum gömmesi bozuk olsaydı aynı girdili ≤50 kovası da etkilenirdi. Bu yüzden arıza olasılığı düşük. Konum, maske ve padding birim denetimi **açılmadı**. Makalede "kod denetimi: config farkı ve kova kontrolü" diye yazılır, daha güçlü bir iddia kurulmaz. Fark yön olarak CE/dropout ile açıklanabilir ama bu bir **varsayım** |
| D-3 | D / I | H02'de işaret dönüşü | Örnek-ort +0.0045, kullanıcı-ort −0.0165 [−0.0252, −0.0078] | Kartın ikincil metriği (`H02.md`) | Ana tabloda iki birim yan yana verilir. Yalnız örnek-ortalama raporlanırsa I ihlali olur |
| D-4 | D | Test, K3.5'in maske yorumunu daraltıyor | Maskeli L200−L50: valid −0.0007 → test −0.0022 [−0.0049, +0.0004]. L200−ebeveyn: valid −0.0021 → test −0.0050 [−0.0076, −0.0024] | `test-acilis.md` §5 | Makalede "maske, L200 kaybını donanım-eşli kıyasta GA içinde sıfıra indiriyor, ebeveyne göre indirmiyor" diye yazılır |
| I-1 | I | uni100 kolu retrospektif | H01 uni100 kart yazılmadan önce ölçülmüştü | `H01.md` BEYAN | "Keşifsel ölçüm" etiketi. Ön-kayıtlı kanıt yalnız pop100 kolu |
| I-2 | I | **A100−T4 L50 farkında kullanıcı GA sıfırı dışlıyor, ama seed düzeyinde ayırt edilemiyor** | Test L50−ebeveyn: maskeli −0.0028 [−0.0048, −0.0006], pop100 −0.0030 [−0.0050, −0.0011], uni100 −0.0030 [−0.0048, −0.0011]; full −0.0003 (kapsıyor). Seed farkları s42'de +, s1234 ve s2020'de −. Seed-eşli p 0.29–0.52 | `leaderboard-test.md` §2; kullanıcı GA seed varyansını içermez (`test-acilis.md` §5) | "Donanım etkisi var" da "yok" da denemez. Doğru ifade: "n=3'te seed varyansından ayırt edilemedi". A100 L50'nin seed std'si T4'ün yaklaşık 2 katı (valid 0.0027 vs 0.0012; `H03.md`). Resume sayısı 1–3 (`H03.md`). Bu yüzden H03 kıyasının **birincil tabanı donanım-eşli L50**, ebeveyn ikincil |
| I-3 | I | **Örneklenmiş protokol L200'ün full'deki kaybını gizliyor; HR@10'da işaret dönüyor** | Full L200−L50 NDCG −0.0051 / HR −0.0052 [−0.0096, −0.0006]. uni100 NDCG +0.0016 [−0.0008, +0.0040] / HR **+0.0061 [+0.0025, +0.0097]**. Merdiven uni100/full: L200 ×4.472, L50 ×4.291 | `leaderboard-test.md` §2, §3 | Bu bir **bulgu** (K2). Ama seed-eşli p HR uni100 0.191, full 0.252. "İşaret dönüyor" cümlesi yalnız "kullanıcı düzeyi GA, seed varyansı hariç" kaydıyla kurulur |
| I-4 | I | Karışık donanım (H02) | s42 T4, s1234 epoch 0–9 T4 / 10–99 A100, s2020 epoch 0–75 T4 / 76–147 A100 | `H02.md` Koşumlar | Deney kurulumu tablosunda koşum başına donanım sütunu |
| I-5 | I | s42 damgası yeniden kuruldu | Özgün `.done` elle yazılmış kısa biçimdeydi. Şef yeniden damgası metrics.json + BILDIRIM'den kuruldu, kullanıcı onayı 2026-10-13 | `orkestrasyon_durumu.md` 2026-10-13 | "Deney kaydı" bölümünde beyan. Değer (0.1466) metrics.json ile tutarlı |
| I-6 | I | Anlamlılık dili ve asimetrik test kapsamı | Seed-eşli p<0.05 yok (tek istisna MRR full L200−L50 p=0.038). H02 testi yok | D2; `test-acilis.md` §2, §5 | "Anlamlı" yasak. H02 yalnız valid ve tabloda "test: yapılmadı" ibaresi. H02 testi yapılırsa **ikinci açılış** olarak beyan edilir (D1); hiçbir kararı değiştirmemeli |

Ek gözlem (bayrak değil, kayıt): `alan-protokolleri.md` §08 hâlâ "SASRec ML-1M NDCG@10 0.350" çıpasını listeliyor. `literatur-cipa.md` §0 bunu doğrulanamaz buldu. Makalede bu sayı yalnız "doğrulanamayan katalog değeri" olarak geçer. Skill dosyasının düzeltilmesi ayrı bir iş, bu ajanın kapsamında değil.

---

## 9. Sınırlılıklar (taslak)

1. **Tek veri seti** (ML-1M, filtresiz: 6,040 / 3,706 / 1,000,209). 5-core kolu koşulmadı (`replikasyon-kapisi.md` §4).
2. **Tek model** (SASRec, RecBole 1.2.1). "Protokol model sıralamasını değiştirir" iddiası kurulamaz. Bu iddia için H04 (GRU4Rec ya da Pop) gerekirdi ve kapsam dışı kaldı (`SIRALAMA.md`). Makale yalnız **seviye kayması** ve **tek modelin iki ayarı arasındaki farkın işareti** üzerine iddia kurar.
3. **n=3 seed** {42, 1234, 2020}. Kullanıcı düzeyi GA'lar seed varyansını içermiyor. Seed-eşli testlerin gücü düşük.
4. **Karışık donanım:** ebeveyn T4, H03 kolları A100-80GB (6 koşum aynı GPU'da eşzamanlı, 1–3 resume), H02 karışık T4/A100-40GB. Donanım etkisi n=3'te ayırt edilemedi (I-2).
5. **Test bir kez açıldı.** Ebeveynin test full ve uni100 değerleri önceden biliniyordu (beyan, `test-acilis.md` §1). **H02 test edilmedi.** Gerekirse ayrı açılış yapılır ve beyan edilir.
6. **H02 s42 damgası yeniden kuruldu** (I-5). Aşama 3 İHLAL kaydı (s2020 eğitim süresi 9256.5 > 9000 s) kapatıldı ama duruyor.
7. **float32 / ham-saniye bölme kolu koşulmadı** (yeniden eğitim ister, kullanıcı kararıyla kapsam dışı). %32.7 değeri yalnız hedef değişimini ölçüyor, metriğe etkisini ölçmüyor.
8. Örneklenmiş protokoller RecBole'un tanımıyla kuruldu: geçmiş dışlanmıyor, yerine koyarak örnekleniyor, pop100 popülerliği tüm veriden. Orijinal SASRec protokolünden farklı (`literatur-cipa.md` §1). Literatürdeki uni100 değerleriyle doğrudan kıyaslanamaz.
9. Maskeli protokol sonradan eklendi (K3.5'te çıkarım, testte kullanıcı kararı; `orkestrasyon_durumu.md` 2026-10-12). Ön-kayıtlı bir kart değil.
10. Kapsam dışı kartlar: H03b (L=100) ve dropout etkileşimi açılmadı (TUT şartına bağlıydı). Durma kuralı tetiklenmeden K5'e geçildi (§4).
11. **G1 (L50/L200 pop100 valid, bağımsız koşum):** L50 3/3 tamam (0.4818 / 0.4826 / 0.4724), L200 2/3 tamam (s42 0.4726, s1234 0.4748). **`H03_len200_pop100_s2020` bekleniyor** (`.done` yok, `.pid` var). Test açılışının kontrol-valid değeri bu seed için 0.4791 (`runs/H03_len200-test_pop100_s2020/metrics.json`). Tamamlanınca birebir eşleşme denetlenmeli.

---

## 10. Deney kanıt paketi (D5) ve teslim-kontrol-listesi A

| A maddesi | Durum | Açık | K6 Faz 2'den önce kim |
|---|---|---|---|
| `konu.md` + `konu.json`, kapsam/bütçe/hedef | TAM | Seçilen çıkış bu turda eklendi (konu.md "K5 kararı" bölümü). Konu.md'deki "0.350 üzeri" hedefi kaldı (tarihsel, çıpa §0 geçersiz kıldı) | — |
| `env/ortam-*.md`, `env/KURULUM.md`, `requirements.lock` | TAM (yerel). Colab kilitleri `sonuclar/requirements-colab*.lock` | — | — |
| `literatur-cipa.md` + `references-cekirdek.bib` | TAM | — | — |
| `data/data_manifest.md` | TAM (dosya var; içerik bu turda yeniden denetlenmedi) | — | — |
| `rakip/KURULUM.md` | TAM (dosya var) | — | — |
| `replikasyon.md` YEŞİL, ≥3 seed | **TAM** | — | — |
| `hata-analizi.md` + kırılım csv + betik | KISMİ | Dosya adları sözleşmeden farklı: `hata-analizi-kirilim.csv` (`hata-kirilim.csv` değil), betik `sonuclar/hata-analizi-betik/hata_kirilim.py` (`scripts/` değil). "Kazanan için yeniden koşulmuş" maddesi B'de geçersiz. Yerine test-maskeli yeniden puanlama yapıldı (`test-acilis.md` §3) | şef: yol farkını K6 brief'ine not et |
| Kartlar koşumdan önce, Sonuç dolu, `SIRALAMA.md` güncel | KISMİ | Kartlar tamam (mtime beyanları günlükte ve mühürde). `SIRALAMA.md` 2026-10-07'den beri güncellenmedi: H02/H03 kapanışları ve H04 kararı yok | hipotez-tasarimcisi ya da şef (kapanış satırı) |
| Kuyruk `.jsonl` + `.beklenti.json` + `KUYRUK.done`; aşama raporları | KISMİ | `.beklenti.json` 3/3 ve aşama raporları var. `kuyruk/*.jsonl` ve `runs/kuyruklar/*.KUYRUK.done` yok (H01 foreground, H02/H03 Colab defteri). `tesis-*.md` yok. H02 aşama 3 İHLAL'i kartta kapatıldı, tesis dosyası yazılmadı | şef: "Deney kaydı"nda koşum biçimi beyanı |
| `kosum.py durum` yarım koşum yok | **AÇIK** | `runs/H03_len200_pop100_s2020` yarım (`.pid`, `.done` yok). Faz 1.5 G1 sürüyor | deney-gelistirici (G1 bitince) |
| `leaderboard.csv/md` (valid), n<3 hariç, p | KISMİ | Elle tutulan H02 satırı ve aşama filtresi eksik (S-1) | şef (aşama filtresi onaylı) |
| **`ablasyon.csv`** | **EKSİK, B'de beyanla karşılanır** | Kazanan olmadığı için ablasyon tanımsız. Rolünü **protokol merdiveni** (aynı ağırlık, 4 protokol × 3 kol × 3 seed; `leaderboard-test.md` §1, §3) ve H03'ün donanım-eşli kontrol kolu üstleniyor. Önerilen: merdiveni `sonuclar/ablasyon.csv` adıyla ya da `brief.md`'deki beyanla eşleştirmek (brief zaten yazıyor) | kanit-cikarici (Faz 2: merdiven csv) |
| Test kilidi bir kez, `*-test` varyantları, test leaderboard | **TAM** | H02 testi ikinci açılış olursa beyan notu | — |
| `karar.md` | **TAM** (bu dosya) | — | — |
| `gunluk/deney-gunlugu.md` | **AÇIK** | Yalnız tur 0 (replikasyon) ve tur 1 H01 satırları var (mtime 2026-10-09). **Eksik:** H02 satırı, H03 satırı, K3.5, K5 test açılışı. Arıza tablosu boş, oysa en az iki kayıt olmalı: (i) H02 s1234 sahte `rc=0` damgası → karantina; (ii) H02 aşama 3 İHLAL (s2020 süre) → kapanış. Bütçe sayacı H01'de kalmış (≈12.6 GPU-saat güncellenmeli) | deney-yurutucu ya da şef (kaynak: `orkestrasyon_durumu.md` 2026-10-12/13 satırları) |
| D5 paketi (5'li) | KISMİ | (1) günlük AÇIK; (2) replikasyon tablosu TAM; (3) ablasyon: yukarıdaki beyan; (4) ≥3 seed istatistik TAM (`leaderboard-test.md` §2); (5) başarısız denemeler: satırlar §7'de hazır, günlüğe ve makaleye taşınmalı | şef |
| `orkestrasyon_durumu.md` K0–K5 işaretli, açık koşum yok, K6 satırı | KISMİ | K6 kısmi devir satırı var. Açık koşum var (G1). K5 satırı "karar.md yazıldı" ile kapanmalı | şef |
| `dashboard/durum.js` | **EKSİK** | `dashboard/` dizini yok | şef (`dashboard_guncelle.py`) |

Sayım (18 satır): TAM 8 (konu, env, çıpa, manifest, rakip, replikasyon, test, karar; manifest ve rakip içeriği bu turda yeniden denetlenmedi). KISMİ 6 (hata-analizi yolları, kartlar/SIRALAMA, kuyruk izleri, valid leaderboard, D5, orkestrasyon). AÇIK/EKSİK 4 (`kosum durum`, günlük, dashboard, ablasyon; ablasyon B'de beyanla karşılanır).

---

## 11. K6 Faz 2'ye geçmeden önce yapılacaklar

1. Günlüğe H02, H03, K3.5 ve K5 satırları; arıza tablosuna 2 kayıt; bütçe sayacı (§10).
2. G1 L200 s2020 bitince: `kontrol_valid` 0.4791 ile eşleşme denetimi, `kosum.py durum` temiz.
3. Ablasyon rolünün beyanı (brief zaten yazıyor) ve Faz 2'de merdiven csv'si.
4. `brief.md`'nin "H02 n=2, makaleye GİREMEZ" satırı artık eski: H02 n=3'te kapandı (2026-10-12). Valid sayısı girebilir, test girmez. Şef brief'i güncellemeli.
5. Kanıt defterinde test sayıları `leaderboard.py`'den değil `varyantlar/K5_test/analiz.py` çıktısından (`leaderboard-test.*`, `test-acilis.json`) alınmalı.
