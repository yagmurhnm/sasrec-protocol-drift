# Leaderboard — TEST, H02_P2 (K5 ikinci test açılışı, ayrı beyan)

*Üretim: 2026-10-13T21:22:37 · `varyantlar/K5_test_H02/analiz.py` · kaynak: `runs/H02_P2-test_*_s*/` (yalnız rc=0 damgalı). İlk açılışın `leaderboard-test.md`'si ayrıdır ve değişmedi. P2 ayrı bölme protokolüdür; P1 ebeveyn olamaz, P1 sütunları yalnız betimsel.*

## 1. Ana tablo — test, ort ± std (ddof=1), n=3 seed

Örnek-ort (resmî) = test örnekleri üzerinden ortalama. Kullanıcı-ort = önce kullanıcı içinde, sonra kullanıcılar arası. pop100/uni100'de örnek başına değer ana değerdir (her hedef kendi girdi dizisiyle kendi 100 negatifine karşı; kullanıcı onayı 2026-10-13). RecBole 1.2.1'in kullanıcı-birleşik satır çıktısı §6'da.

| Protokol | NDCG@10 örnek | HR@10 örnek | MRR@10 örnek | NDCG@10 kullanıcı | HR@10 kullanıcı | MRR@10 kullanıcı | n örnek / kullanıcı | valid NDCG@10 örnek / kullanıcı (aynı protokol) | P1 ebeveyn test NDCG@10 |
|---|---|---|---|---|---|---|---|---|---|
| full | 0.0907 ± 0.0009 | 0.1743 ± 0.0015 | 0.0655 ± 0.0008 | 0.0819 ± 0.0004 | 0.1587 ± 0.0003 | 0.0587 ± 0.0005 | 99,416 / 1,206 | 0.1471 / 0.1261 | 0.1343 ± 0.0021 |
| maskeli | 0.1276 ± 0.0009 | 0.2273 ± 0.0011 | 0.0972 ± 0.0008 | 0.1125 ± 0.0011 | 0.2013 ± 0.0022 | 0.0854 ± 0.0008 | 99,416 / 1,206 | 0.1901 / 0.1593 | 0.1808 ± 0.0014 |
| pop100 | 0.3626 ± 0.0014 | 0.5681 ± 0.0016 | 0.2988 ± 0.0013 | 0.3281 ± 0.0012 | 0.5190 ± 0.0022 | 0.2688 ± 0.0009 | 99,416 / 1,206 | 0.4955 / 0.4084 | 0.4550 ± 0.0015 |
| uni100 | 0.4907 ± 0.0012 | 0.7147 ± 0.0017 | 0.4206 ± 0.0012 | 0.4627 ± 0.0010 | 0.6827 ± 0.0014 | 0.3940 ± 0.0008 | 99,416 / 1,206 | 0.6425 / 0.5611 | 0.5780 ± 0.0021 |

Seed değerleri (test NDCG@10 örnek-ort, s42/s1234/s2020): full 0.0899 / 0.0906 / 0.0918; maskeli 0.1266 / 0.1281 / 0.1281; pop100 0.3633 / 0.3610 / 0.3634; uni100 0.4894 / 0.4908 / 0.4918

## 2. P2 − P1 ebeveyn (test, betimsel) ve işaret dönüşü

Δ_örnek = P2 örnek-ort − P1. Δ_kullanıcı = P2 kullanıcı-ort − P1. P1 kullanıcı başına tek hedef olduğundan örnek-ort ile kullanıcı-ort P1'de aynıdır. GA: bağımsız kullanıcı bootstrap, iki farklı değerlendirme kümesi. B=10000, rng 20261012. Seed varyansı dahil değil. Değerler kullanıcı/örnek düzeyi dosyalardan 3 seed ortalamasıyla yeniden hesaplandı.

| Faz | Protokol | Metrik | P2 örnek-ort | P2 kullanıcı-ort | P1 | Δ_örnek [%95 GA] | Δ_kullanıcı [%95 GA] | İşaret dönüyor |
|---|---|---|---|---|---|---|---|---|
| test | full | ndcg@10 | 0.0907 | 0.0819 | 0.1343 | -0.0436 [-0.0520, -0.0350] | -0.0524 [-0.0602, -0.0446] | hayır |
| test | full | hit@10 | 0.1743 | 0.1587 | 0.2511 | -0.0768 [-0.0914, -0.0620] | -0.0924 [-0.1058, -0.0788] | hayır |
| test | full | mrr@10 | 0.0655 | 0.0587 | 0.0987 | -0.0332 [-0.0402, -0.0262] | -0.0400 [-0.0465, -0.0335] | hayır |
| test | maskeli | ndcg@10 | 0.1276 | 0.1125 | 0.1808 | -0.0532 [-0.0637, -0.0427] | -0.0683 [-0.0778, -0.0588] | hayır |
| test | maskeli | hit@10 | 0.2273 | 0.2013 | 0.3065 | -0.0792 [-0.0958, -0.0624] | -0.1051 [-0.1197, -0.0903] | hayır |
| test | maskeli | mrr@10 | 0.0972 | 0.0854 | 0.1423 | -0.0451 [-0.0540, -0.0361] | -0.0569 [-0.0652, -0.0487] | hayır |
| test | pop100 | ndcg@10 | 0.3626 | 0.3281 | 0.4550 | -0.0924 [-0.1105, -0.0746] | -0.1269 [-0.1409, -0.1122] | hayır |
| test | pop100 | hit@10 | 0.5681 | 0.5190 | 0.6693 | -0.1012 [-0.1234, -0.0787] | -0.1503 [-0.1683, -0.1317] | hayır |
| test | pop100 | mrr@10 | 0.2988 | 0.2688 | 0.3879 | -0.0891 [-0.1058, -0.0722] | -0.1191 [-0.1325, -0.1051] | hayır |
| test | uni100 | ndcg@10 | 0.4907 | 0.4627 | 0.5780 | -0.0873 [-0.1055, -0.0689] | -0.1153 [-0.1298, -0.1002] | hayır |
| test | uni100 | hit@10 | 0.7147 | 0.6827 | 0.7847 | -0.0700 [-0.0898, -0.0502] | -0.1020 [-0.1182, -0.0857] | hayır |
| test | uni100 | mrr@10 | 0.4206 | 0.3940 | 0.5124 | -0.0919 [-0.1100, -0.0736] | -0.1185 [-0.1331, -0.1032] | hayır |
| valid | full | ndcg@10 | 0.1471 | 0.1261 | 0.1426 | +0.0045 [-0.0053, +0.0141] | -0.0165 [-0.0252, -0.0078] | EVET |
| valid | full | hit@10 | 0.2769 | 0.2363 | 0.2717 | +0.0051 [-0.0117, +0.0221] | -0.0355 [-0.0501, -0.0208] | EVET |
| valid | full | mrr@10 | 0.1077 | 0.0927 | 0.1035 | +0.0042 [-0.0037, +0.0121] | -0.0108 [-0.0182, -0.0034] | EVET |
| valid | maskeli | ndcg@10 | 0.1901 | 0.1593 | 0.1888 | +0.0012 [-0.0108, +0.0130] | -0.0295 [-0.0399, -0.0192] | EVET |
| valid | maskeli | hit@10 | 0.3357 | 0.2796 | 0.3274 | +0.0084 [-0.0104, +0.0270] | -0.0477 [-0.0638, -0.0318] | EVET |
| valid | maskeli | mrr@10 | 0.1456 | 0.1226 | 0.1464 | -0.0008 [-0.0109, +0.0092] | -0.0238 [-0.0328, -0.0149] | hayır |
| valid | pop100 | ndcg@10 | 0.4955 | 0.4084 | 0.4832 | +0.0124 [-0.0047, +0.0290] | -0.0748 [-0.0900, -0.0599] | EVET |
| valid | pop100 | hit@10 | 0.7428 | 0.6228 | 0.7079 | +0.0349 [+0.0164, +0.0526] | -0.0851 [-0.1043, -0.0663] | EVET |
| valid | pop100 | mrr@10 | 0.4182 | 0.3414 | 0.4125 | +0.0058 [-0.0113, +0.0226] | -0.0711 [-0.0857, -0.0568] | EVET |
| valid | uni100 | ndcg@10 | 0.6425 | 0.5611 | 0.6105 | +0.0320 [+0.0160, +0.0475] | -0.0494 [-0.0652, -0.0338] | EVET |
| valid | uni100 | hit@10 | 0.8668 | 0.7691 | 0.8188 | +0.0480 [+0.0341, +0.0617] | -0.0497 [-0.0669, -0.0329] | EVET |
| valid | uni100 | mrr@10 | 0.5711 | 0.4953 | 0.5442 | +0.0269 [+0.0098, +0.0436] | -0.0489 [-0.0647, -0.0331] | EVET |

Seed başına (aynı seed P2 − P1 resmî), NDCG@10 örnek / kullanıcı:

- test full: s42 0.0899 / 0.0814; s1234 0.0906 / 0.0820; s2020 0.0918 / 0.0823
- test maskeli: s42 0.1266 / 0.1117; s1234 0.1281 / 0.1137; s2020 0.1281 / 0.1120
- test pop100: s42 0.3633 / 0.3295; s1234 0.3610 / 0.3271; s2020 0.3634 / 0.3277
- test uni100: s42 0.4894 / 0.4618; s1234 0.4908 / 0.4638; s2020 0.4918 / 0.4624
- valid full: s42 0.1466 / 0.1260; s1234 0.1465 / 0.1266; s2020 0.1482 / 0.1257
- valid maskeli: s42 0.1896 / 0.1598; s1234 0.1897 / 0.1597; s2020 0.1909 / 0.1585
- valid pop100: s42 0.4956 / 0.4098; s1234 0.4939 / 0.4072; s2020 0.4971 / 0.4080
- valid uni100: s42 0.6420 / 0.5609; s1234 0.6425 / 0.5621; s2020 0.6429 / 0.5604

## 3. Betimsel ayrıştırma (NDCG@10; post-hoc, toplamsal özdeşlik; valid'deki H02_ikincil yöntemi)

Δ_örnek = ağırlık [P2 örnek-ort − P2 kullanıcı-ort] + sabit popülasyon [P2 kullanıcı-ort − aynı kullanıcılar P1] + popülasyon [aynı kullanıcılar P1 − tüm P1]. Sabit popülasyon GA'sı eşli kullanıcı bootstrap.

| Faz | Protokol | toplam | ağırlık | sabit popülasyon [%95 GA eşli] | popülasyon | P1 aynı kullanıcılar / diğer |
|---|---|---|---|---|---|---|
| test | full | -0.0436 | +0.0088 | +0.0138 [+0.0034, +0.0237] | -0.0662 | 0.0681 / 0.1508 |
| test | maskeli | -0.0532 | +0.0151 | +0.0142 [+0.0015, +0.0266] | -0.0825 | 0.0983 / 0.2014 |
| test | pop100 | -0.0924 | +0.0345 | +0.0417 [+0.0237, +0.0597] | -0.1687 | 0.2863 / 0.4971 |
| test | uni100 | -0.0873 | +0.0280 | +0.0689 [+0.0492, +0.0887] | -0.1842 | 0.3938 / 0.6240 |
| valid | full | +0.0045 | +0.0210 | +0.0153 [+0.0012, +0.0291] | -0.0318 | 0.1108 / 0.1500 |
| valid | maskeli | +0.0012 | +0.0308 | +0.0119 [-0.0044, +0.0276] | -0.0414 | 0.1475 / 0.1984 |
| valid | pop100 | +0.0124 | +0.0872 | +0.0184 [-0.0028, +0.0394] | -0.0932 | 0.3899 / 0.5047 |
| valid | uni100 | +0.0320 | +0.0814 | +0.0455 [+0.0242, +0.0668] | -0.0949 | 0.5156 / 0.6325 |

Valid full satırı H02_ikincil ile denetim ([bu betik, H02_ikincil]): P2_ornek_ort [0.147092, 0.147092]; P2_kullanici_ort [0.1261, 0.1261]; ayristirma_agirlik [0.020992, 0.020992]; ayristirma_sabit [0.01529, 0.01529]; ayristirma_populasyon [-0.031823, -0.031823]

Kullanıcı / örnek dağılımı (test): full: {'min_q25_medyan_ort_q75_maks': [1, 13.0, 39.0, 82.43, 106.5, 1014], 'en_aktif_%10_payi': 0.4339, 'tek_ornekli_kullanici': 42}

## 4. Valid ↔ test tutarlılığı (NDCG@10)

| Protokol | P2 test/valid örnek | P2 test/valid kullanıcı | P1 test/valid | Δ_örnek valid → test | Δ_kullanıcı valid → test | işaret korunuyor (örnek/kullanıcı) | işaret dönüşü valid / test |
|---|---|---|---|---|---|---|---|
| full | 0.617 | 0.650 | 0.942 | +0.0045 → -0.0436 | -0.0165 → -0.0524 | HAYIR/evet | evet / hayır |
| maskeli | 0.671 | 0.706 | 0.957 | +0.0012 → -0.0532 | -0.0295 → -0.0683 | HAYIR/evet | evet / hayır |
| pop100 | 0.732 | 0.803 | 0.942 | +0.0124 → -0.0924 | -0.0748 → -0.1269 | HAYIR/evet | evet / hayır |
| uni100 | 0.764 | 0.825 | 0.947 | +0.0320 → -0.0873 | -0.0494 → -0.1153 | HAYIR/evet | evet / hayır |

## 5. Protokol merdiveni (NDCG@10, seed başına protokol/full, ort ± std)

| Oran | P2 test örnek | P2 test kullanıcı | P2 valid örnek | P2 valid kullanıcı | P1 test (ilk açılış) | P1 valid |
|---|---|---|---|---|---|---|
| maskeli/full | ×1.406 ± 0.009 | ×1.373 ± 0.012 | ×1.292 | ×1.264 | ×1.346 ± 0.013 | ×1.324 |
| pop100/full | ×3.995 ± 0.040 | ×4.005 ± 0.035 | ×3.369 | ×3.238 | ×3.388 ± 0.048 | ×3.388 |
| uni100/full | ×5.408 ± 0.042 | ×5.649 ± 0.025 | ×4.368 | ×4.450 | ×4.303 ± 0.064 | ×4.281 |

HR@10 ve MRR@10 merdivenleri `test-acilis-h02.json` → `merdiven`.

## 6. Örneklenmiş protokoller: örnek başına (ana) vs RecBole 1.2.1 kullanıcı-birleşik satır

RecBole `NegSampleEvalDataLoader` P2'de bir kullanıcının bütün örneklerini tek satıra yazar: çok pozitifli, farklı girdi dizilerinden gelen skorlar, en çok m×100 negatif. P1'de kullanıcı başına tek örnek olduğu için iki değer aynıdır.

| Protokol | Faz | NDCG@10 örnek | NDCG@10 RecBole birleşik | HR@10 örnek | HR@10 RecBole birleşik | MRR@10 örnek | MRR@10 RecBole birleşik |
|---|---|---|---|---|---|---|---|
| pop100 | test | 0.3626 ± 0.0014 | 0.3148 ± 0.0015 | 0.5681 ± 0.0016 | 0.8657 ± 0.0087 | 0.2988 ± 0.0013 | 0.5526 ± 0.0087 |
| pop100 | valid | 0.4955 ± 0.0016 | 0.3732 ± 0.0033 | 0.7428 ± 0.0017 | 0.8528 ± 0.0023 | 0.4182 ± 0.0016 | 0.5907 ± 0.0029 |
| uni100 | test | 0.4907 ± 0.0012 | 0.3858 ± 0.0051 | 0.7147 ± 0.0017 | 0.9082 ± 0.0082 | 0.4206 ± 0.0012 | 0.6229 ± 0.0077 |
| uni100 | valid | 0.6425 ± 0.0005 | 0.4663 ± 0.0010 | 0.8668 ± 0.0002 | 0.8984 ± 0.0045 | 0.5711 ± 0.0006 | 0.6712 ± 0.0035 |

## 7. Negatifler, kimlik kapısı, checkpoint

- pop100 test negatif sha256 (ilk 16): s42 2916153c09e0e3cc…, s1234 01c8ecdf2dc16b0d…, s2020 c83aa9fe6c61c4fb…; seed'ler arası farklı: True
- uni100 test negatif sha256 (ilk 16): s42 48b36ed5f0c21b3c…, s1234 32ed2389e99f25c6…, s2020 e4914f94959d79cb…; seed'ler arası farklı: True
- s42 kimlik kapısı: önceden True {'farkli_ornek': 5, 'max_abs_delta_sira': 1, 'top10_siniri_gecen': 0, 'ornek_ndcg_farki_toplam': 0.0}; koşum içi (1 = geçti, −1 = örneklenmiş, kapı ayrı) {'full': 1, 'maskeli': 1, 'pop100': -1, 'uni100': -1}
- s1234 kimlik kapısı: önceden True {'farkli_ornek': 4, 'max_abs_delta_sira': 1, 'top10_siniri_gecen': 0, 'ornek_ndcg_farki_toplam': 0.0}; koşum içi (1 = geçti, −1 = örneklenmiş, kapı ayrı) {'full': 1, 'maskeli': 1, 'pop100': -1, 'uni100': -1}
- s2020 kimlik kapısı: önceden True {'farkli_ornek': 9, 'max_abs_delta_sira': 1, 'top10_siniri_gecen': 0, 'ornek_ndcg_farki_toplam': 0.0}; koşum içi (1 = geçti, −1 = örneklenmiş, kapı ayrı) {'full': 1, 'maskeli': 1, 'pop100': -1, 'uni100': -1}
- s42 `ckpt/H02_P2_tam_s42/SASRec-best.pth` sha256 `ebf8748267079be09cec5cda71763b3b2d53d835a1fca5f2e3f0a459f509e7c1` (en iyi epoch 91; 4 protokolde aynı sha: True)
- s1234 `ckpt/H02_P2_tam_s1234/SASRec-best.pth` sha256 `a286ae510211c2b348ddc62cfd43e88850e4a7859f08e3ff64345e4e0e922091` (en iyi epoch 88; 4 protokolde aynı sha: True)
- s2020 `ckpt/H02_P2_tam_s2020/SASRec-best.pth` sha256 `7ac9aed39f51a57773f53d8789370b57b8a106088efd42664a4e7a3bd84e50f0` (en iyi epoch 136; 4 protokolde aynı sha: True)

## 8. Geçmiş kovaları (test, NDCG@10 örnek-ort; örnek anındaki geçmiş = RecBole sırasında örnekten önceki etkileşim sayısı)

| Protokol | ≤50 | 51–200 | >200 |
|---|---|---|---|
| full | 0.1451 (n=6,147) | 0.1116 (n=28,134) | 0.0766 (n=65,135) |
| maskeli | 0.1761 (n=6,147) | 0.1465 (n=28,134) | 0.1149 (n=65,135) |
| pop100 | 0.4325 (n=6,147) | 0.3977 (n=28,134) | 0.3408 (n=65,135) |
| uni100 | 0.6181 (n=6,147) | 0.5543 (n=28,134) | 0.4512 (n=65,135) |
