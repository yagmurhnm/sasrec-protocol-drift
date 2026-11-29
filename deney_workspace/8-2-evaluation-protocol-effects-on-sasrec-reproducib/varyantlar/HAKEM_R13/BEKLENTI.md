# HAKEM_R13: aynı-saniye patlama yapısı ve L200−L50 farkı (ön-kayıt)

**Etiket: hakem sonrası, test sonrası ek kontrol.** Hakem tur 1 R13, kullanıcı onayı KK-5 (2026-10-13).

- **Yazılma zamanı:** 2026-10-13T21:10:44Z (dosya mtime; mühür `varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt`). `r13_patlama.py` henüz yazılmamıştı, R13 hesabı yapılmamıştı.
- **Yazan:** deney-yurutucu.
- **Kural:** Koşumdan sonra değiştirilmez. Düzeltme gerekirse tarihli "Ek" yazılır; eşikler değişmez.
- **Kapsam:** Model çalıştırılmaz. Eğitim yok, test yok. Girdiler yalnız valid ürünleri ve ham veri:
  - `runs/{baseline_ithal_s*, baseline_L50_tam_s*, H03_len200_tam_s*}/preds_valid.csv` ve `metrics.json`
  - `data/ml-1m/ml-1m.inter` (zaman damgası **ham saniye**, int64; float32 değil)
  - `sonuclar/hata-analizi-kullanici.csv` (yalnız kimlik denetimi için)
- **Damga:** Bu bir **damgasız analizdir** (`kosum.py` run'ı değil). Çıktı JSON'u girdi sha256'larını, betik sha256'sını ve zamanı taşır.
- **Ön-kaydı yazanın önceden bildiği sayılar:**
  - Ebeveyn full NDCG@10, `k_bosluk` kovalarında: aynı saniye 0.2161 (n=1,886, KRL-353); 1–60 sn 0.1502 (n=2,765; bu kova ters, yani negatif boşlukları da içeriyordu); 1 dk–1 sa 0.0324 (n=966); 1 sa–1 gün 0 (n=40, KRL-401); 1–30 gün 0.0196 (n=204); >30 gün 0.0181 (n=179).
  - H03 toplam valid L200−L50: −0.0041 [−0.0066, −0.0017].
  - Geçmiş kovaları: ≤50 ≈ 0; 51–200 −0.0063; >200 −0.0041.
  - **L200−L50 farkının boşluk kovalarına göre dağılımını görmedim.** K3.5 `hata-analizi-fark.csv` bu satırları içeriyor olabilir, ama ön-kayıttan önce okumadım.

## 1. Tanımlar

- **Geçmiş:** Valid hedefinden önceki eğitim etkileşimleri. P1 sırası kullanılır (kullanıcı içinde float32 zaman damgasıyla kararlı sıralama, eşitlikte dosya sırası). Bu, RecBole'un sırasıdır.
- **Boşluk G (birincil, KRL-353/401 ile aynı):** valid hedefinin ham saniyesi − geçmişteki en büyük ham saniye.
- **Boşluk G' (ikincil):** valid hedefinin ham saniyesi − **model girdisindeki son öğenin** ham saniyesi (float32 sıralamasındaki son eğitim öğesi).
- **Kovalar (G ve G' için aynı):**
  - ters (G < 0)
  - aynı saniye (G = 0)
  - <1 dk: 0 < G ≤ 60 sn
  - <1 sa: 60 < G ≤ 3,600 sn
  - 1 sa–1 gün: 3,600 < G ≤ 86,400 sn
  - >1 gün: G > 86,400 sn
  
  K3.5 ile tek fark: ters boşluklar ayrı kova. K3.5'te bunlar "1–60 sn" içindeydi. "Aynı saniye" ve "1 sa–1 gün" kovaları K3.5 ile birebir aynı olmalı, n=1,886 ve n=40.
- **İkinci eksen:** float32 bağ kovası (`k_bag_f32`). Valid hedefiyle aynı float32 değerini paylaşan eğitim etkileşimi sayısı: 0 / 1–2 / 3–9 / ≥10.
- **Çapraz eksen:** G kovası × geçmiş uzunluğu (≤50 / 51–200 / >200). M-RB ile patlama adayını ayırmak için.
- **Kollar:**
  - ebeveyn: `baseline_ithal`, T4, L50
  - L50: `baseline_L50_tam`, A100
  - L200: `H03_len200_tam`, A100
  
  Hepsi maskesiz full valid NDCG@10 ve HR@10. Seed {42, 1234, 2020}.
- **Fark Δ_b:** L200 − L50 (donanım-eşli). Seed-eşli kullanıcı farkı 3 seed üzerinden ortalanır. GA %95, kova içinde kullanıcı bootstrap'ıyla (B=10,000). Seed varyansı GA'ya girmez. Seed başına değerler ayrıca verilir.
- **Katkı:** (n_b/N)·Δ_b. Pay = katkı / toplam Δ.

## 2. Kimlik denetimi (önce; tutmazsa DUR)

- Her kol ve seed için preds'ten yeniden hesaplanan NDCG@10 ve HR@10, `metrics.json` `val_ndcg@10` ve `val_hit@10` ile 4 hanede eşit olmalı.
- Ham veriden kurulan valid hedefi ve geçmiş uzunluğu preds ile aynı olmalı.
- G, `hata-analizi-kullanici.csv` `bosluk_sn` ile kullanıcı başına birebir eşit olmalı. `k_bag_f32` de aynı şekilde.
- Ebeveyn full NDCG@10, "aynı saniye" kovasında 0.216087 ve "1 sa–1 gün" kovasında 0.0 olmalı (6 hane; KRL-353/401).

## 3. Beklentiler ve yorum kuralı (önceden sabit)

**Birincil istatistik:** D = Δ(aynı saniye) − Δ(geri kalan bütün kullanıcılar), G ile. GA %95, iki grubun bağımsız kullanıcı bootstrap'ıyla.

- **P+ "patlama adayıyla tutarlı":** GA(D)'nin üst ucu < 0 **ve** aynı-saniye kovasının toplam Δ içindeki payı, nüfus payından (1,886/6,040 = %31.2) büyük. Anlamı: L200'ün kaybı aynı-saniye patlamalarında yoğunlaşıyor. Bu, H03 için M-RB'den bağımsız ikinci bir açıklama adayını destekler. **Nedensellik iddia edilmez.**
- **P− "patlama adayı desteklenmiyor":** GA(D) 0'ı kapsıyor.
- **P−ters "kayıp patlama dışında":** GA(D)'nin alt ucu > 0. Kayıp patlama dışındaki kullanıcılarda yoğunlaşıyor.
- **Ayrıştırma (çapraz eksen):** Geçmiş uzunluğu da patlamayla ilişkili olabilir. Bu yüzden D, >50 geçmişli kullanıcılar içinde de hesaplanır. Raporlanır, karar girdisi değildir.
  - D_>50 de aynı yönde ve GA'sı 0'ı dışlıyorsa: patlama etkisi uzunluk bileşiminden ayrı.
  - D_>50 0'ı kapsıyorsa: "uzunlukla karışık, ayrıştırılamadı" diye yazılır.
- **Öngörüm** (zayıf; karar kuralı değil): Ebeveynin başarısı aynı-saniye kovasında yüksek (0.216). Uzun bağlamın gürültü eklediği sinyal büyük olasılıkla bu kovada kaybolur. Bu yüzden P+ yönünde hafif bir beklentim var. Gücü düşük: kova başına GA genişliği ~±0.006 bekleniyor.
- **1 sa–1 gün kovası** (n=40): üç kolda da full 0 bekleniyor. Betimsel.
- **G ile G' karşılaştırması:** İki tanım yalnız float32 bağı olan kullanıcılarda ayrışır. G' sonucu ikincil olarak verilir. Okuma yalnız G'den yapılır.
- **R13 (i) "ML-1M'ye özgüllük":** Bu kontrol yalnız aynı-saniye kovasının payını ve kova başına ebeveyn, L50, L200 başarımlarını betimler. Merdiven oranlarının başka veri setinde geçerliliği bu analizle **sınanamaz**. Makalede sınırlılık olarak kalır.
- Sonuç ne çıkarsa çıksın yazılır.

## 4. Çıktı

- `sonuclar/HAKEM_R13.json`: kimlik, kova tabloları, D, okuma, girdi sha256'ları.
- `sonuclar/HAKEM_R13_kova.csv`.
- Betik: `varyantlar/HAKEM_R13/r13_patlama.py` (yerel CPU, saniyeler).
