# HAKEM_R9: alt grup şişmesi için analitik beklenti (ön-kayıt)

**Etiket: hakem sonrası, test sonrası ek kontrol.** Hakem tur 1 R9, kullanıcı onayı KK-5 (2026-10-13). Ön-kayıtsız bir hipotez kartı değildir. Bulgu makalede bu etiketle beyan edilir.

- **Yazılma zamanı:** 2026-10-13T21:10:10Z (dosya mtime; mühür `varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt`). Bu sırada `r9_analitik.py` yazılmamıştı ve hiçbir R9 hesabı yapılmamıştı.
- **Yazan:** deney-yurutucu.
- **Kural:** Bu dosya koşumdan sonra değiştirilmez. Düzeltme gerekirse sona tarihli "Ek" yazılır; eşikler değişmez.
- **Kapsam:** Eğitim yok. Test yok: `test_data` oluşturulduğu anda silinir, üzerinde dönülmez. Yalnız valid (P1 LOO, 6,040 kullanıcı). Ebeveyn checkpoint'leri `rakip/checkpoints/seed_{42,1234,2020}/SASRec-best.pth`. sha256 `sonuclar/muhurlu/MUHUR.json` ile eşlenir; dosyalar izin listeli unpickler ile açılır.
- **Ön-kaydı yazanın önceden bildiği sayılar** (valid, seed ortalaması): full 0.1426, pop100 0.4832, uni100 0.6105. Kova farkları: uni100−full head +0.491 (oran 3.93, AFK-093), tail +0.375 (oran 6.55, AFK-113), boşluk >30 gün +0.214 (oran 12.8, AFK-273). Kova başına analitik beklenti hiç hesaplanmadı.

## 1. Mekanizma (RecBole 1.2.1 kod okuması, `varyantlar/H01_pop100/NOT.md`)

- **uni100:** 100 çekiliş, `np.random.randint(1, item_num)` ile, yani 3,706 öğe üzerinden tekdüze. Hedefe eşit çekiliş yeniden çekilir. Bu yüzden her çekiliş hedef dışındaki 3,705 öğeden tekdüzedir. Çekiliş yerine koyarak yapılır. Kullanıcı geçmişi dışlanmaz. Tekrar eden negatif skor matrisinde aynı sütuna yazılır, yani bir kez sayılır.
- **pop100:** Aynı kural. Fark, çekilişin popülerliğe orantılı olması: q_j ∝ c_j, burada c_j öğenin `dataset.inter_feat[item_id]` içindeki sayısı (994,169 satır, 3,702 farklı öğe), alpha 1.0.
- **Sonuç.** Kullanıcı u'nun full sırası r_u, yani hedeften yüksek skorlu öğe sayısıdır. Geçmiş maskesi yoktur, full ile aynı skorlar kullanılır. Örneklenmiş sıra D_u ise üstteki öğelerden **farklı** olarak çekilenlerin sayısıdır. D_u'nun dağılımı yalnız r_u'ya (uni) ya da üstteki öğelerin q kütlesine (pop) bağlıdır. Beklenen örneklenmiş metrik, tam sıranın deterministik bir fonksiyonudur.

## 2. Ölçülen nicelikler

Seed başına, kullanıcı başına:
1. **Full skorlar** yeniden hesaplanır (CPU, RecBole `_full_sort_batch_eval`). r_u, eşit skor sayısı ve pop için üstteki q kütlesi P_A,u bulunur.
2. **uni100 tam analitik:** D_u dağılımı bir Markov zinciriyle kesin hesaplanır. Durum, şimdiye kadar çekilen farklı üst öğe sayısıdır (0–9, ≥10 yutucu). 100 adım vardır. Her adımda yeni üst öğe olasılığı (r_u − d)/3705'tir. Buradan E[NDCG@10], E[HR@10] ve varyansları çıkar.
3. **pop100:** Üstteki öğeler eşit olasılıklı olmadığı için farklı-öğe sayımının kapalı biçimi yok. Kesin dağılımdan Monte Carlo yapılır: kullanıcı başına R=1000 tekrar, 100 çekiliş. q kesin RecBole sayımı, hedef dışlanır, tekrarlar tekilleştirilir. uni100 için de aynı Monte Carlo koşulur ve Markov sonucuna denetim olur.
4. **Binom yaklaşımı:** Hakemin formülü. Tekrarlar yok sayılır: X ~ Binom(100, p), uni'de p = r_u/3705, pop'ta p = P_A,u. Yalnız karşılaştırma için raporlanır.
5. **Gözlenen:** `runs/h01a3_{uni100,pop100}_s*/preds_valid.csv` dosyalarındaki kullanıcı sırası. Bunlar aynı ağırlıklar ve ana koşumun tek negatif çekilişidir.
6. **Kovalar:** `sonuclar/hata-analizi-kullanici.csv` sütunlarından:
   - Birincil: `k_kademe` (head/torso/tail) ve `k_uzunluk3` (≤50 / 51–200 / >200).
   - İkincil: `k_uzunluk`, `k_hedefpop_q`, `k_bosluk`, `k_tum`.
7. **Kova başına:**
   - full, gözlenen ve beklenen değerler (NDCG@10, HR@10).
   - z = (gözlenen − beklenen) / SE. SE, çekiliş varyansından analitik olarak hesaplanır: seed başına √(Σ_u Var_u)/n. Seed ortalamasında √(Σ_s SE_s²)/3.
   - **Mekanik pay** = (beklenen − full) / (gözlenen − full).
   - Oranlar: gözlenen/full ve beklenen/full. Mutlak farklar.

## 3. Kimlik denetimi (önce; tutmazsa DUR, ölçüm geçersiz)

- Yeniden hesaplanan full valid NDCG@10 ve HR@10, `runs/baseline_ithal_s*/metrics.json` ile 4 hanede eşit olmalı.
- Kullanıcı sırası `preds_valid.csv` `sira_0` ile eşit olmalı. Tolerans: en çok 10 kullanıcıda |Δ| = 1 ve hiçbirinde NDCG@10 değişmez. Aynı CPU yolu kullanıldığı için birebir eşitlik bekleniyor.
- Gözlenen dosyalarda kullanıcı ve hedef kümeleri ebeveynle aynı olmalı.
- pop aday listesi 994,169 satır ve 3,702 farklı öğe olmalı.
- Akıl sağlığı (DUR değil, raporlanır): beklenen benzersiz aday sayısı H01 ölçümüyle (`ort_aday_sayisi`) karşılaştırılır. uni100'de 99.692, pop100'de 97.177. Beklenen |fark| ≤ 0.1.

## 4. Beklenen aralıklar

- Mekanizma tam ise beklenen değer gözlenene çekiliş gürültüsü içinde eşittir.
- **Toplam (k_tum):** uni100'de |gözlenen − beklenen| ≤ 0.005. Seed ortalamasında |z| ≤ 3.
- **Birincil 6 kova:** seed ortalamasında |z| ≤ 3. Mekanik pay n ≥ 500 kovalarda [0.90, 1.10], n < 500 kovalarda [0.80, 1.20].
- **Binom ile kesin hesap farkı:** kova başına |Δ| ≤ 0.01. Tekrar oranı uni'de %1.3, pop'ta %3.8 (CFG-016/017). Bu yüzden binom beklenen değeri biraz düşük kestirmeli: tekrarı yok saymak üst sayısını şişirir.
- **uni100 Markov ile Monte Carlo farkı:** toplamda |Δ| ≤ 0.002.

## 5. Yorum kuralı (önceden sabit)

Okuma hem uni100 hem pop100 için ayrı yapılır.

- **M1 "şişme heterojenliği mekanik":** Birincil 6 kovanın hepsinde seed ortalaması |z| ≤ 3 ve mekanik pay aralıkta. Makale metni: "alt gruplar arası şişme farkı tam sıra dağılımından öngörülür (analitik eşleme, kova başına mekanik pay x–y)". Alt grup kırılımı ayrı bir katkı olarak değil, raporlama sonucu olarak yazılır.
- **M2 "mekanik olmayan artık":** Birincil kovalardan en az birinde seed ortalaması |z| > 3 ve aynı işaret 3/3 seed'de. Artık (gözlenen − beklenen), işareti ve kovası ile asıl bulgu olarak yazılır. Bu durum mekanizma dışı bir etki demektir (ör. sampled `predict` ile full skor farkı ya da kod okumasında kaçırılan bir kural). Önce hangi kural kaçırılmış diye teşhis edilir, teşhis raporlanır.
- **M3 "belirsiz":** Bunların dışı. Örneğin |z| > 3 tek seed'de ya da işaret seed'ler arasında değişiyor. Olduğu gibi raporlanır.
- **Oran ve mutlak fark:** Hangi sonuç çıkarsa çıksın tablo oranı ve mutlak farkı yan yana verir. Bu, R9 (i) ve (iii) içindir.
- Sonuç ne çıkarsa çıksın yazılır.

## 6. Koşum

- `kosum.py` ile damgalı: `runs/HAKEM_R9_s{42,1234,2020}`, varyant `HAKEM_R9`, hipotez `HAKEM`, ebeveyn `baseline_ithal_s<seed>`, kaynak türü `yeniden_degerlendirme`.
- `metrics.json` anahtarları `hakem_` önekli. `val_` ya da `test_` anahtarı yoktur, bu yüzden leaderboard'a karışmaz.
- Birleştirme `sonuclar/HAKEM_R9.json` ve `sonuclar/HAKEM_R9_kova.csv` dosyalarına yazılır. Yerel CPU'da koşar.
