# K5 ikinci test açılışı: H02_P2 (ayrı beyan)

*deney-yurutucu (K5 modu) · ilk koşum başlangıcı 2026-10-13T01:07:12, son damga 2026-10-13T21:22:29 (yerel saat) · yerel CPU, yeniden eğitim yok · üretim `varyantlar/K5_test_H02/analiz.py`*

## 1. İkinci açılış beyanı

- **Bu, test kilidinin ikinci açılışıdır.** İlk açılış (2026-10-12T22:53:04 → 2026-10-13T00:23:13, `sonuclar/test-acilis.md`) 36 koşumdu: baseline_ithal, baseline_L50, H03_len200. H02_P2 o açılışta yoktu. Tam aşama checkpoint'leri yerelde değildi ve talimat anında kart n=2'ydi (`test-acilis.md` §2). Checkpoint'ler 2026-10-13'te kullanıcıdan geldi. Bu açılış yalnız H02_P2'yi kapsar. Makalede iki ayrı açılış olarak beyan edilmelidir.
- **İlk açılıştan sonra arama ya da seçim yapılmadı.** Hiçbir hiperparametre, checkpoint, protokol, seed ya da kol değişmedi. Checkpoint'ler eğitimde P2 valid'e göre seçilmiş en iyi epoch'lardır ve Colab'dan geldikleri gibi kullanıldı. Seed'ler (42, 1234, 2020) ve dört protokol (full, maskeli, pop100, uni100) ilk açılışla aynıdır. Her koşum bir kez koştu, test sonucuna bakılarak hiçbir şey yeniden koşulmadı.
- **Test'e bakmadan önce verilen iki karar (kullanıcı onayı, 2026-10-13):**
  - (a) Kimlik kapısı toleransı. Katı örnek düzeyi ölçüt üç seed'de 5/4/9 örnekte tutmadı. Farkların hepsi |Δsıra|=1, top-10 sınırını geçen yok, göreli skor farkı ≤1e-6 (Colab GPU ↔ yerel CPU float32). Karşıt örnek olarak `last.pth` örneklerin %88'inde farklı sıra veriyor (`varyantlar/K5_test_H02/kapi/`).
  - (b) pop100/uni100'de ana değer örnek başınadır. RecBole 1.2.1'in kullanıcı-birleşik satırı ikincil raporlanır.
  - O sırada test çağrılmamıştı. Katı kapı kayıtları `kapi/kimlik_kapisi_s*.kati_olcut_GECMEDI.json`'da saklı.
- Koşumlar: 12 (4 protokol × 3 seed), `kosum.py` damgalı, hepsi rc=0. Toplam koşum süresi 35,388.7 sn. Run adı `H02_P2-test_<protokol>_s<seed>`, ebeveyn `H02_P2_tam_s<seed>`. P1 ebeveyn değildir, ayrı protokoldür. Sonuçlar ne olursa olsun bu dosyaya ve `leaderboard-test-h02.{md,csv}`'ye yazıldı.

## 2. Checkpoint'ler (mühür `sonuclar/muhurlu/H02_MUHUR.json` → `ckpt`)

| Seed | Checkpoint | sha256 | config kaynağı (`SASRec-last.pth`) sha256 | en iyi epoch | kimlik kapısı (tolerans ölçümü) |
|---|---|---|---|---|---|
| 42 | `ckpt/H02_P2_tam_s42/SASRec-best.pth` | `ebf8748267079be09cec5cda71763b3b2d53d835a1fca5f2e3f0a459f509e7c1` | `8a35de71553e881329733110cfb0a001b9ee091b257cbfca6f8177652a90e87f` | 91 | True ({'farkli_ornek': 5, 'max_abs_delta_sira': 1, 'top10_siniri_gecen': 0, 'ornek_ndcg_farki_toplam': 0.0}) |
| 1234 | `ckpt/H02_P2_tam_s1234/SASRec-best.pth` | `a286ae510211c2b348ddc62cfd43e88850e4a7859f08e3ff64345e4e0e922091` | `524c5466fc880f7849daa7e84b9631a3801dbe95a94418240c1a5283bdf2c741` | 88 | True ({'farkli_ornek': 4, 'max_abs_delta_sira': 1, 'top10_siniri_gecen': 0, 'ornek_ndcg_farki_toplam': 0.0}) |
| 2020 | `ckpt/H02_P2_tam_s2020/SASRec-best.pth` | `7ac9aed39f51a57773f53d8789370b57b8a106088efd42664a4e7a3bd84e50f0` | `9a606933a1d69b2c45a04904c5117da05d047ba7867d1d1f0931a96a27fd4d73` | 136 | True ({'farkli_ornek': 9, 'max_abs_delta_sira': 1, 'top10_siniri_gecen': 0, 'ornek_ndcg_farki_toplam': 0.0}) |

Yükleme izin listeli unpickler ile yapıldı (H03 ve K5 ile aynı liste). Config farkı full ve maskeli'de `[]`, pop100 ve uni100'de yalnız `eval_args` ve neg_sample_args (`test-acilis-h02.json` → `config_farki`). PYTHONHASHSEED = seed (eğitimdeki gibi).

## 3. Protokol tanımları (P2)

- **full:** RecBole 1.2.1 sıralı full ranking, maskesiz. Her test örneği ayrı bir satırdır.
- **maskeli:** skorlar full ile aynıdır. Her örnek için kullanıcının RecBole sırasında o örnekten önceki tüm etkileşimleri (`g[:k]`) aday kümesinden çıkarılır. RecBole sırası: float32 zaman damgası, kararlı sıralama, eşitlikte dosya sırası. Bu küme train öğelerini, valid öğelerini ve **aynı kullanıcının daha önceki test örneklerini** kapsar. P2'de bir kullanıcının birden çok test örneği vardır; her örneğin maskesi kendi konumuna göre kurulur. L'ye kırpılmaz, hedef maskelenmez (`hedef_gecmiste_n` [0, 0, 0]). Valid'de de tanım aynıdır. Her örnekte RecBole girdi dizisinin `g[k-min(k,L):k]`'ye eşit olduğu denetlendi.
- **pop100 / uni100:** RecBole'un o örnek için çektiği 100 negatif kullanılır (RepeatableSampler, yalnız hedef dışlanır, pop tüm veriden). **Ana değer örnek başınadır:** hedef kendi girdi dizisiyle kendi 100 negatifine karşı sıralanır. RecBole 1.2.1'in kendi çıktısı bir kullanıcının bütün örneklerini tek satırda birleştirir. Bu değer `test_*_recbole_birlesik` olarak ikincil yazıldı (`leaderboard-test-h02.md` §6). Test negatifleri seed başına sabittir ve sha256'ları kaydedildi. P1 ile negatif özdeşliği tanım gereği yoktur (farklı örnekler).

## 4. Ana sonuç (test, ort ± std, n=3)

| Protokol | NDCG@10 örnek (resmî) | NDCG@10 kullanıcı | HR@10 örnek | MRR@10 örnek | P1 ebeveyn test NDCG@10 (ilk açılış, betimsel) |
|---|---|---|---|---|---|
| full | 0.0907 ± 0.0009 | 0.0819 ± 0.0004 | 0.1743 ± 0.0015 | 0.0655 ± 0.0008 | 0.1343 ± 0.0021 |
| maskeli | 0.1276 ± 0.0009 | 0.1125 ± 0.0011 | 0.2273 ± 0.0011 | 0.0972 ± 0.0008 | 0.1808 ± 0.0014 |
| pop100 | 0.3626 ± 0.0014 | 0.3281 ± 0.0012 | 0.5681 ± 0.0016 | 0.2988 ± 0.0013 | 0.4550 ± 0.0015 |
| uni100 | 0.4907 ± 0.0012 | 0.4627 ± 0.0010 | 0.7147 ± 0.0017 | 0.4206 ± 0.0012 | 0.5780 ± 0.0021 |

Ayrıntı (HR/MRR kullanıcı-ort, GA'lar, ayrıştırma, merdiven, valid↔test, RecBole birleşik): `sonuclar/leaderboard-test-h02.md`. Makine okunur hali: `sonuclar/test-acilis-h02.json`.

## 5. Ölçüm gözlemleri (otomatik, yorum yok; karar deney-tahlilci'nin)

- **full** NDCG@10: test Δ_örnek -0.0436 [-0.0520, -0.0350], Δ_kullanıcı -0.0524 [-0.0602, -0.0446]. İşaret dönüşü testte YOK (valid'de var; valid Δ_örnek +0.0045, Δ_kullanıcı -0.0165). Ayrıştırma test: ağırlık +0.0088, sabit popülasyon +0.0138 [+0.0034, +0.0237], popülasyon -0.0662.
- **maskeli** NDCG@10: test Δ_örnek -0.0532 [-0.0637, -0.0427], Δ_kullanıcı -0.0683 [-0.0778, -0.0588]. İşaret dönüşü testte YOK (valid'de var; valid Δ_örnek +0.0012, Δ_kullanıcı -0.0295). Ayrıştırma test: ağırlık +0.0151, sabit popülasyon +0.0142 [+0.0015, +0.0266], popülasyon -0.0825.
- **pop100** NDCG@10: test Δ_örnek -0.0924 [-0.1105, -0.0746], Δ_kullanıcı -0.1269 [-0.1409, -0.1122]. İşaret dönüşü testte YOK (valid'de var; valid Δ_örnek +0.0124, Δ_kullanıcı -0.0748). Ayrıştırma test: ağırlık +0.0345, sabit popülasyon +0.0417 [+0.0237, +0.0597], popülasyon -0.1687.
- **uni100** NDCG@10: test Δ_örnek -0.0873 [-0.1055, -0.0689], Δ_kullanıcı -0.1153 [-0.1298, -0.1002]. İşaret dönüşü testte YOK (valid'de var; valid Δ_örnek +0.0320, Δ_kullanıcı -0.0494). Ayrıştırma test: ağırlık +0.0280, sabit popülasyon +0.0689 [+0.0492, +0.0887], popülasyon -0.1842.

- Merdiven maskeli/full (NDCG@10 örnek): P2 test ×1.406, P2 valid ×1.292, P1 test ×1.346.
- Merdiven pop100/full (NDCG@10 örnek): P2 test ×3.995, P2 valid ×3.369, P1 test ×3.388.
- Merdiven uni100/full (NDCG@10 örnek): P2 test ×5.408, P2 valid ×4.368, P1 test ×4.303.

## 6. Ek beyanlar

- Köprü: `varyantlar/K5_test_H02/test_degerlendir_p2.py`, ilk açılış köprüsünün P2 uyarlamasıdır. Farkların nedeni P2'nin yapısıdır: kullanıcı başına çok örnek, config kaynağı `last.pth` config_dict, kimlik kapısının test'ten önce değerlendirilmesi, örneklenmiş protokolde örnek başına sıra. Valid dumanı (uni100 s42, test çağrılmadı) örneklenmiş yolu sınadı.
- P1 değerleri ilk açılıştan alındı (`runs/baseline_ithal-test_*`). Bu açılışta P1 yeniden koşulmadı.
