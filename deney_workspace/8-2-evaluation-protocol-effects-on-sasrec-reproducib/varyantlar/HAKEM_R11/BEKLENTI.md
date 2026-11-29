# HAKEM_R11: örneklenmiş protokollerde negatif çekiliş varyansı (ön-kayıt)

**Etiket: hakem sonrası, test sonrası ek kontrol.** Hakem tur 1 R11, kullanıcı onayı KK-5 (2026-10-13). Koşum Colab A100'de kullanıcı tarafından yapılır (`colab/revizyon-kontrol.ipynb`). Yerel CPU'da yalnız duman koşar; duman `runs/`'a yazmaz.

- **Yazılma zamanı:** 2026-10-13T21:11:44Z, düzeltme 21:12Z (dosya mtime; mühür `varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt`). R11 betiği yazılmadı, duman dahil hiçbir R11 koşumu yapılmadı.
- **Rastgele sayı yoklaması:** Ön-kayıttan önce tek bir yoklama yapıldı (2026-10-13 ~21:05Z, scratch, `runs/`'a yazılmadı). Ebeveyn s42 uni100 iki kez değerlendirildi:
  - (a) `init_seed`'den sonra yeniden tohumlamadan;
  - (b) `trainer.evaluate`'ten hemen önce `init_seed(42)` ile.
  
  İkisi de `runs/h01a3_uni100_s42` sonucunu 6,040/6,040 kullanıcıda birebir verdi (NDCG@10 0.6088). Yeni bir sayı üretilmedi. Bu yoklama, aşağıdaki negatif-seed tanımının ana koşumu yeniden üreteceğini gösterir.
- **Kural:** Koşumdan sonra değiştirilmez. Düzeltme gerekirse tarihli "Ek" yazılır; eşikler değişmez.
- **Kapsam:** Eğitim yok. Test yok: `test_data` oluşturulduğu anda silinir. Yalnız valid. Ebeveyn 3 checkpoint (`rakip/checkpoints/seed_*/SASRec-best.pth`). sha256 `MUHUR.json` ile eşlenir, izin listeli unpickler kullanılır. TF32 ve AMP kapalı, deterministik algoritmalar açık.

## 1. Tasarım

- **Negatif seed tanımı:** `init_seed(s_n, reproducibility=True)`, `create_dataset` ve `data_preparation`'dan sonra, valid döngüsünden hemen önce çağrılır. Negatifler collate anında numpy global RNG'den çekilir.
  - s_n = model seed'i ana koşumdur ve H01'i birebir yeniden üretmelidir.
- **Negatif seed kümesi:** her model seed'i s için {s, 101, 202, 303, 404}.
  - Son dördü üç model seed'inde ortaktır (ortak rastgele sayılar).
  - Çekilişler yalnız RNG durumuna, batch yapısına ve hedeflere bağlıdır; checkpoint'e bağlı değildir. Üç modelde hedefler ve batch yapısı aynıdır. Bu yüzden ortak s_n'de **negatifler üç modelde de aynı olmalıdır**. Bu, kimlikte denetlenir: `neg_sha256` ortak s_n için üç modelde eşit olmalı. Eşit çıkmazsa uyarı yazılır, DUR değil.
- **Protokoller:** pop100 ve uni100 (H01 override'ları, RecBole 1.2.1 kuralları: yalnız hedef dışlanır, yerine koyarak çekilir, tekrar tekilleşir).
- **Hücre sayısı:** 3 model × 5 negatif seed × 2 protokol = 30 değerlendirme.
- **Ölçülen:** NDCG@10 ve HR@10 (kullanıcı ortalaması). Kullanıcı başına sıra. `neg_sha256`.
- **Varyans bileşenleri** (protokol ve metrik başına; M[i, j] = model i, negatif seed j):
  - **sd_neg:** model içi, 5 çekiliş üzerinden sd'nin üç modeldeki karesel ortalaması.
  - **sd_model_ortak:** ortak negatif seed j ∈ {101, 202, 303, 404} sabitken üç model üzerinden sd. Dört j'nin karesel ortalaması alınır.
  - **sd_model_ana:** makalede raporlanan yayılım, ana çekilişlerle (her model kendi seed'iyle). uni100 NDCG@10'da 0.6088 / 0.6111 / 0.6117 → sd 0.0015; pop100'de 0.4799 / 0.4837 / 0.4859 → sd 0.0030.
  - **İki yönlü ayrıştırma** (4 ortak j × 3 model): model bileşeni, çekiliş bileşeni, kalıntı. Ortalama kareler raporlanır.
  - **Analitik denetim:** R9'un analitik çekiliş sd'si, √(Σ_u Var_u)/n. sd_neg ile karşılaştırılır.

## 2. Kimlik denetimi (önce; tutmazsa o model için DUR, rc=9)

Ana çekiliş (s_n = s):
- NDCG@10 ve HR@10 `runs/h01a3_{pop100,uni100}_s*/metrics.json` ile 4 hanede eşit.
- Kullanıcı başına `neg_gecmiste` ve `neg_benzersiz` `preds_valid.csv` ile **birebir** eşit. Negatifler numpy'dan geldiği için cihazdan bağımsızdır.
- Kullanıcı sırası `sira_0` ile eşit. A100 toleransı (kullanıcı onayı, H02 kimlik kapısı, 2026-10-13): |Δsıra| ≤ 1, top-10 sınırını geçen 0, kullanıcı NDCG fark toplamı 0.
- Yerel CPU dumanında birebir eşitlik beklenir.

## 3. Beklenen aralıklar (a priori)

- **sd_neg (uni100 NDCG@10):** [0.0005, 0.004]. Gerekçe: kullanıcı başına çekiliş varyansı ~0.01–0.05; 6,040 kullanıcıyla sd ≈ √(0.03/6040) ≈ 0.002. pop100 için aynı aralık.
- **sd_neg ile analitik sd oranı:** [0.5, 2.0]. 5 çekilişte sd'nin kendi örnekleme hatası büyüktür, yaklaşık ±%35.
- **Ana koşum yeniden üretimi:** birebir (CPU) ya da toleransta (A100).

## 4. Yorum kuralı (önceden sabit)

- **N1 "çekiliş bileşeni büyük":** sd_neg ≥ 0.5 × sd_model_ana. Makalede seed yayılımının çekiliş varyansını da içerdiği ve bunun ölçüldüğü yazılır. method.tex:71 cümlesi sayıyla güncellenir.
- **N2 "çekiliş bileşeni küçük":** sd_neg < 0.5 × sd_model_ana. Seed yayılımı esas olarak eğitim varyansıdır.
- **Kol farklarıyla ölçek karşılaştırması** (betimsel). Bilinen valid L200−L50 uni100 farkları NDCG +0.0005, HR +0.0038; hakemin andığı test değerleri NDCG +0.0016, HR +0.0061.
  - 2·sd_neg ≥ |fark| ise "fark tek bir çekilişin çekiliş gürültüsünden ayırt edilemez" denir.
  - **Sınır:** L50 ve L200 aynı seed'de aynı negatifleri paylaşır. Bu yüzden eşli farkın çekiliş varyansı, düzey varyansından küçük olabilir. Bu kontrol yalnız ebeveyn düzeyini ölçer. Eşli farkın çekiliş varyansı **ölçülmez**, makalede açıkça yazılır.
- **Analitik oran** [0.5, 2.0] dışındaysa uyarı yazılır: mekanizma ya da uygulama farkı. Teşhis istenir.
- Sonuç ne çıkarsa çıksın yazılır.

## 5. Koşum ve çıktı

- `kosum.py` ile damgalı (Colab A100): `runs/HAKEM_R11_s{42,1234,2020}`, varyant `HAKEM_R11`, hipotez `HAKEM`, ebeveyn `h01a3_uni100_s<seed>`, `--gpu-zorunlu`.
- `metrics.json` anahtarları `hakem_` önekli.
- Run başına `r11_hucre.csv` (10 hücre) ve `r11_kullanici_<protokol>_n<s_n>.csv.gz` (kullanıcı sırası).
- Birleştirme: `sonuclar/HAKEM_R11.json`.

## Ek 1 (2026-10-14T07:35:49Z, R11 koşumundan önce; eşikler ve okuma kuralı DEĞİŞMEDİ)

- **Kaynak:** R9 bitti (`sonuclar/HAKEM_R9.json`). R9, tek bir negatif çekilişin analitik standart sapmasını verir: √(Σ_u Var_u)/n.
- **Seed 42 / 1234 / 2020 değerleri:**
  - uni100 NDCG@10: 0.00190 / 0.00191 / 0.00191
  - uni100 HR@10: 0.00181 / 0.00179 / 0.00178
  - pop100 NDCG@10: 0.00178 / 0.00177 / 0.00178
  - pop100 HR@10: 0.00193 / 0.00192 / 0.00193
- **Öngörü (R11 koşulmadan):**
  - sd_neg ≈ 0.0018–0.0019 bekleniyor. 5 çekilişte sd'nin örnekleme hatası ~±%35 olduğundan aralık ~0.0012–0.0026.
  - Bu değer, ana çekilişle raporlanan model-seed sd'sinin (uni100 0.0015, pop100 0.0030) yarısından büyük. Bu yüzden iki protokolde de **N1** öngörülüyor.
  - Bu öngörü karar kuralının yerine geçmez. Okuma §4'teki kuralla R11 ölçümünden yapılır.
- **Not:** Duman sırasında 300 kullanıcılık alt kümede sd değerleri görüldü (scratch, `runs/`'a yazılmadı). Alt küme, 6,040 kullanıcının sd'sini temsil etmez ve bu Ek'e girdi olarak kullanılmadı.
