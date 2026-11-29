# Leaderboard — TEST (K5 test kilidi, tek açılış)

*Üretim: 2026-10-13T00:23:27 · `varyantlar/K5_test/analiz.py` · kaynak: `runs/*-test_*_s*/` (yalnız rc=0 damgalı). Valid leaderboard'ı (`leaderboard.md`) ayrıdır; bu dosya valid satırlarıyla karışmaz.*

Eksik/başarısız koşum: 0

## 1. Ana tablo — test, ort ± std (ddof=1), n = seed sayısı

| Kol | Protokol | NDCG@10 | HR@10 | MRR@10 | n | valid NDCG@10 (aynı protokol) |
|---|---|---|---|---|---|---|
| ebeveyn (T4, L50) | full | 0.1343 ± 0.0021 | 0.2511 ± 0.0028 | 0.0987 ± 0.0021 | 3 | 0.1426 ± 0.0012 |
| ebeveyn (T4, L50) | maskeli | 0.1808 ± 0.0014 | 0.3065 ± 0.0022 | 0.1423 ± 0.0012 | 3 | 0.1888 ± 0.0004 |
| ebeveyn (T4, L50) | pop100 | 0.4550 ± 0.0015 | 0.6693 ± 0.0026 | 0.3879 ± 0.0023 | 3 | 0.4832 ± 0.0030 |
| ebeveyn (T4, L50) | uni100 | 0.5780 ± 0.0021 | 0.7847 ± 0.0016 | 0.5124 ± 0.0022 | 3 | 0.6105 ± 0.0015 |
| L50 (A100) | full | 0.1341 ± 0.0034 | 0.2510 ± 0.0064 | 0.0985 ± 0.0026 | 3 | 0.1421 ± 0.0027 |
| L50 (A100) | maskeli | 0.1780 ± 0.0030 | 0.3044 ± 0.0035 | 0.1393 ± 0.0029 | 3 | 0.1875 ± 0.0019 |
| L50 (A100) | pop100 | 0.4520 ± 0.0057 | 0.6653 ± 0.0044 | 0.3851 ± 0.0061 | 3 | 0.4789 ± 0.0057 |
| L50 (A100) | uni100 | 0.5751 ± 0.0018 | 0.7810 ± 0.0033 | 0.5097 ± 0.0013 | 3 | 0.6074 ± 0.0028 |
| L200 (A100) | full | 0.1290 ± 0.0013 | 0.2458 ± 0.0013 | 0.0934 ± 0.0013 | 3 | 0.1381 ± 0.0010 |
| L200 (A100) | maskeli | 0.1758 ± 0.0021 | 0.3008 ± 0.0024 | 0.1375 ± 0.0021 | 3 | 0.1868 ± 0.0011 |
| L200 (A100) | pop100 | 0.4481 ± 0.0027 | 0.6660 ± 0.0036 | 0.3797 ± 0.0025 | 3 | 0.4755 ± 0.0033 |
| L200 (A100) | uni100 | 0.5767 ± 0.0028 | 0.7870 ± 0.0021 | 0.5100 ± 0.0033 | 3 | 0.6078 ± 0.0026 |

Protokoller: full = RecBole 1.2.1 sıralı full ranking, maskesiz. maskeli = aynı skorlar, kullanıcının test hedefinden önceki tüm öğeleri (train ve valid, L'ye kırpılmadan) adaylardan çıkarılır, hedef maskelenmez. pop100/uni100 = RecBole örneklenmiş 100 negatif, yalnız hedef dışlanır, geçmiş dışlanmaz. Bu satırların valid sütunu aynı süreçte yeniden ölçüldü. Maskeli valid'de maske train öğeleridir.

## 2. Kol farkları — test, kullanıcı düzeyi eşli bootstrap %95 GA

Δ = 3 seed ortalamalarının farkı (= kullanıcı-seed ortalaması farkı). GA: kullanıcılar üzerinde yüzdelik bootstrap (B=5000, rng 20261012). GA seed varyansını içermez. p: seed-eşli t (n=3). Seed farkları: s42/s1234/s2020.

| Protokol | Fark | Metrik | Δ | %95 GA | GA sıfırı kapsıyor | seed farkları | p (seed-eşli t, n=3) |
|---|---|---|---|---|---|---|---|
| full | L200 − L50 | ndcg@10 | -0.0051 | [-0.0074, -0.0028] | hayır | -0.0076 / -0.0025 / -0.0052 | 0.074 |
| full | L200 − L50 | hit@10 | -0.0052 | [-0.0096, -0.0006] | hayır | -0.0114 / -0.0005 / -0.0036 | 0.252 |
| full | L200 − L50 | mrr@10 | -0.0051 | [-0.0074, -0.0028] | hayır | -0.0065 / -0.0031 / -0.0057 | 0.038 |
| full | L200 − ebeveyn | ndcg@10 | -0.0053 | [-0.0077, -0.0030] | hayır | -0.0030 / -0.0079 / -0.0052 | 0.063 |
| full | L200 − ebeveyn | hit@10 | -0.0053 | [-0.0095, -0.0010] | hayır | -0.0039 / -0.0078 / -0.0041 | 0.053 |
| full | L200 − ebeveyn | mrr@10 | -0.0053 | [-0.0076, -0.0029] | hayır | -0.0025 / -0.0079 / -0.0054 | 0.078 |
| full | L50 − ebeveyn | ndcg@10 | -0.0003 | [-0.0023, +0.0018] | evet | +0.0046 / -0.0054 / +0.0000 | 0.935 |
| full | L50 − ebeveyn | hit@10 | -0.0001 | [-0.0040, +0.0038] | evet | +0.0075 / -0.0073 / -0.0005 | 0.983 |
| full | L50 − ebeveyn | mrr@10 | -0.0002 | [-0.0024, +0.0019] | evet | +0.0040 / -0.0048 / +0.0003 | 0.954 |
| maskeli | L200 − L50 | ndcg@10 | -0.0022 | [-0.0049, +0.0004] | evet | -0.0032 / -0.0005 / -0.0030 | 0.125 |
| maskeli | L200 − L50 | hit@10 | -0.0036 | [-0.0081, +0.0008] | evet | -0.0053 / -0.0018 / -0.0038 | 0.069 |
| maskeli | L200 − L50 | mrr@10 | -0.0018 | [-0.0045, +0.0009] | evet | -0.0024 / -0.0002 / -0.0028 | 0.154 |
| maskeli | L200 − ebeveyn | ndcg@10 | -0.0050 | [-0.0076, -0.0024] | hayır | -0.0027 / -0.0073 / -0.0050 | 0.062 |
| maskeli | L200 − ebeveyn | hit@10 | -0.0057 | [-0.0102, -0.0010] | hayır | -0.0030 / -0.0079 / -0.0061 | 0.059 |
| maskeli | L200 − ebeveyn | mrr@10 | -0.0048 | [-0.0074, -0.0021] | hayır | -0.0025 / -0.0071 / -0.0047 | 0.069 |
| maskeli | L50 − ebeveyn | ndcg@10 | -0.0028 | [-0.0048, -0.0006] | hayır | +0.0005 / -0.0068 / -0.0020 | 0.324 |
| maskeli | L50 − ebeveyn | hit@10 | -0.0020 | [-0.0055, +0.0015] | evet | +0.0023 / -0.0061 / -0.0023 | 0.491 |
| maskeli | L50 − ebeveyn | mrr@10 | -0.0030 | [-0.0052, -0.0007] | hayır | -0.0001 / -0.0069 / -0.0019 | 0.283 |
| pop100 | L200 − L50 | ndcg@10 | -0.0039 | [-0.0064, -0.0014] | hayır | -0.0066 / -0.0078 / +0.0026 | 0.354 |
| pop100 | L200 − L50 | hit@10 | +0.0007 | [-0.0034, +0.0047] | evet | -0.0013 / -0.0033 / +0.0068 | 0.834 |
| pop100 | L200 − L50 | mrr@10 | -0.0053 | [-0.0081, -0.0025] | hayır | -0.0081 / -0.0093 / +0.0014 | 0.256 |
| pop100 | L200 − ebeveyn | ndcg@10 | -0.0069 | [-0.0096, -0.0043] | hayır | -0.0028 / -0.0110 / -0.0070 | 0.099 |
| pop100 | L200 − ebeveyn | hit@10 | -0.0033 | [-0.0074, +0.0007] | evet | -0.0005 / -0.0050 / -0.0043 | 0.144 |
| pop100 | L200 − ebeveyn | mrr@10 | -0.0081 | [-0.0111, -0.0052] | hayır | -0.0035 / -0.0131 / -0.0079 | 0.099 |
| pop100 | L50 − ebeveyn | ndcg@10 | -0.0030 | [-0.0050, -0.0011] | hayır | +0.0038 / -0.0032 / -0.0096 | 0.519 |
| pop100 | L50 − ebeveyn | hit@10 | -0.0040 | [-0.0070, -0.0010] | hayır | +0.0008 / -0.0017 / -0.0111 | 0.385 |
| pop100 | L50 − ebeveyn | mrr@10 | -0.0028 | [-0.0052, -0.0006] | hayır | +0.0046 / -0.0038 / -0.0093 | 0.556 |
| uni100 | L200 − L50 | ndcg@10 | +0.0016 | [-0.0008, +0.0040] | evet | -0.0030 / +0.0019 / +0.0059 | 0.598 |
| uni100 | L200 − L50 | hit@10 | +0.0061 | [+0.0025, +0.0097] | hayır | +0.0020 / +0.0040 / +0.0122 | 0.191 |
| uni100 | L200 − L50 | mrr@10 | +0.0003 | [-0.0024, +0.0031] | evet | -0.0045 / +0.0012 / +0.0041 | 0.926 |
| uni100 | L200 − ebeveyn | ndcg@10 | -0.0013 | [-0.0038, +0.0011] | evet | -0.0021 / -0.0016 / -0.0003 | 0.131 |
| uni100 | L200 − ebeveyn | hit@10 | +0.0024 | [-0.0012, +0.0058] | evet | +0.0025 / +0.0010 / +0.0036 | 0.088 |
| uni100 | L200 − ebeveyn | mrr@10 | -0.0025 | [-0.0052, +0.0004] | evet | -0.0037 / -0.0023 / -0.0014 | 0.066 |
| uni100 | L50 − ebeveyn | ndcg@10 | -0.0030 | [-0.0048, -0.0011] | hayır | +0.0009 / -0.0035 / -0.0062 | 0.292 |
| uni100 | L50 − ebeveyn | hit@10 | -0.0037 | [-0.0063, -0.0010] | hayır | +0.0005 / -0.0030 / -0.0086 | 0.297 |
| uni100 | L50 − ebeveyn | mrr@10 | -0.0028 | [-0.0050, -0.0006] | hayır | +0.0008 / -0.0035 / -0.0055 | 0.279 |

## 3. Protokol merdiveni — oranlar (NDCG@10)

Oran = seed başına (protokol / full), ardından 3 seed ort ± std. Aynı oran valid için de verildi (aynı checkpoint, aynı süreç).

| Kol | maskeli/full test | maskeli/full valid | pop100/full test | pop100/full valid | uni100/full test | uni100/full valid |
|---|---|---|---|---|---|---|
| ebeveyn (T4, L50) | ×1.346 ± 0.013 | ×1.324 ± 0.013 | ×3.388 ± 0.048 | ×3.388 ± 0.032 | ×4.303 ± 0.064 | ×4.281 ± 0.033 |
| L50 (A100) | ×1.328 ± 0.011 | ×1.320 ± 0.015 | ×3.372 ± 0.068 | ×3.370 ± 0.035 | ×4.291 ± 0.102 | ×4.274 ± 0.063 |
| L200 (A100) | ×1.363 ± 0.005 | ×1.353 ± 0.003 | ×3.474 ± 0.033 | ×3.444 ± 0.041 | ×4.472 ± 0.067 | ×4.403 ± 0.012 |

HR@10 ve MRR@10 merdivenleri `sonuclar/test-acilis.json` → `merdiven_ek` içinde.

## 4. Valid ↔ test tutarlılığı (NDCG@10, seed ortalaması)

| Protokol | Kol sırası valid (yüksekten) | Kol sırası test | Sıra korunuyor | L200−L50 valid → test | L200−ebeveyn valid → test | L50−ebeveyn valid → test | İşaret korunuyor |
|---|---|---|---|---|---|---|---|
| full | ebeveyn (T4, L50) > L50 (A100) > L200 (A100) | ebeveyn (T4, L50) > L50 (A100) > L200 (A100) | evet | -0.0041 → -0.0051 | -0.0046 → -0.0054 | -0.0005 → -0.0003 | evet/evet/evet |
| maskeli | ebeveyn (T4, L50) > L50 (A100) > L200 (A100) | ebeveyn (T4, L50) > L50 (A100) > L200 (A100) | evet | -0.0007 → -0.0022 | -0.0021 → -0.0050 | -0.0013 → -0.0028 | evet/evet/evet |
| pop100 | ebeveyn (T4, L50) > L50 (A100) > L200 (A100) | ebeveyn (T4, L50) > L50 (A100) > L200 (A100) | evet | -0.0034 → -0.0039 | -0.0077 → -0.0069 | -0.0042 → -0.0030 | evet/evet/evet |
| uni100 | ebeveyn (T4, L50) > L200 (A100) > L50 (A100) | ebeveyn (T4, L50) > L200 (A100) > L50 (A100) | evet | +0.0005 → +0.0016 | -0.0027 → -0.0013 | -0.0032 → -0.0029 | evet/evet/evet |

Test/valid oranı (NDCG@10, seed ortalaması):

| Kol | full | maskeli | pop100 | uni100 |
|---|---|---|---|---|
| ebeveyn (T4, L50) | 0.942 | 0.957 | 0.942 | 0.947 |
| L50 (A100) | 0.943 | 0.949 | 0.944 | 0.947 |
| L200 (A100) | 0.934 | 0.941 | 0.942 | 0.949 |

## 5. Örneklenmiş protokollerde negatif özdeşliği (sha256)

| Protokol | Seed | test negatif sha256 (ilk 16) | 3 kolda aynı | valid negatif 3 kolda aynı |
|---|---|---|---|---|
| pop100 | 42 | 7ad957e036b1566c… | evet | evet |
| pop100 | 1234 | c6a406aecb1d9d11… | evet | evet |
| pop100 | 2020 | 41e84c1e43a407bf… | evet | evet |
| uni100 | 42 | a00af667be9ea829… | evet | evet |
| uni100 | 1234 | 9d00b9e61f637e61… | evet | evet |
| uni100 | 2020 | c34db7462fb2852d… | evet | evet |

Seed'ler arası negatifler farklı: {'pop100': True, 'uni100': True}. Test negatifleri valid negatiflerinden farklı (aynı RNG akışının devamı).

## 6. Önceki çalışma ile tutarlılık (yalnız ebeveyn kolu; bu değerler K3 öncesinden biliniyordu)

| Seed | test full NDCG@10 (şimdi / `test_kilitli.json`) | test uni100 NDCG@10 (şimdi / `onceki_sampled100_3seed.json`) |
|---|---|---|
| 42 | 0.1333 / 0.1333 | 0.5756 / 0.5756 |
| 1234 | 0.1368 / 0.1368 | 0.5791 / 0.5791 |
| 2020 | 0.1329 / 0.1329 | 0.5793 / 0.5793 |

## 7. Valid kontrolü (her koşum önce valid'i yeniden üretti)

`kontrol_valid_esit` (1 = önceki valid koşumuyla 4 ondalıkta aynı ya da referans yok): baseline_ithal|full: [1, 1, 1], baseline_ithal|maskeli: [1, 1, 1], baseline_ithal|pop100: [1, 1, 1], baseline_ithal|uni100: [1, 1, 1], baseline_L50|full: [1, 1, 1], baseline_L50|maskeli: [1, 1, 1], baseline_L50|pop100: [1, 1, 1], baseline_L50|uni100: [1, 1, 1], H03_len200|full: [1, 1, 1], H03_len200|maskeli: [1, 1, 1], H03_len200|pop100: [1, 1, 1], H03_len200|uni100: [1, 1, 1]

Referans olmayan tek durum pop100'ün L50 ve L200 kolları. Bu kollarda pop100 valid değeri daha önce ölçülmemişti, burada yalnız ölçüldü. Negatifleri ebeveynin pop100 valid negatifleriyle sha düzeyinde aynı (§5).

