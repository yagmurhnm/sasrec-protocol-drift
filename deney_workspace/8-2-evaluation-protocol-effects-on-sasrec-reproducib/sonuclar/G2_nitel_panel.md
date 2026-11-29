# G2: nitel panel verisi (ebeveyn baseline_ithal_s42, valid, maskesiz ve geçmiş-maskeli top-10)

*Üretim 2026-10-12T21:02:50+00:00 · `sonuclar/faz15-betik/g2_nitel_panel.py` (sha256 `a2e0878b11389519b668235b5943e206c0fde0ce105cbaf0cce1987096deb4cc`) · makale için sonradan eklendi (deney-gelistirici, Faz 1.5 G2). Yalnız çıkarım: eğitim yok, test yok.*

## Seçim ölçütü (koşumdan önce yazıldı)

Ölçüt `sonuclar/faz15-betik/G1_G2_beklenti.md` §G2'de koşumdan ÖNCE yazıldı (dosya sha256 `2affab61e1220b5b6050c8a5666697108f06e28397a48d71b4c5d77b9e5585b0`). RNG `np.random.default_rng(20261012)`. Her seçimde aday kümesi user_id'ye göre sıralanır, önceki seçimler çıkarılır ve `rng.choice` uygulanır. Seçim sırası T, K, D'dir.

- r_u: maskesiz sıra (0 tabanlı, RecBole full; geçmiş aday kümesinde). m_u: maskeli sıra (train öğeleri aday dışı). d_u = r_u − m_u, hedefin üstündeki geçmiş öğesi sayısıdır. g_u: maskesiz top-10'daki geçmiş öğesi sayısı.
- Popülasyon (n = 6040): medyan(d) = 9, medyan(g) = 3. Ortalama g = 3.3601 (maskeli_ozet.json ort_gecmis_top10 ile karşılaştırılabilir).
- **T1, T2 (tipik):** d_u == 9 VE g_u == 3. Aday küme büyüklüğü: 48. Gerekçe (§A2): maskelemenin tipik etkisi gösterilir, en çarpıcı kullanıcı seçilmez (saman adam yasak).
- **K (maske hedefi top-10'a sokuyor):** r_u ≥ 10 VE m_u < 10. Aday küme büyüklüğü: 341 (= 5.65% kullanıcı; HR@10 artışını oluşturan küme). Uç örnek seçilmez, rastgele 1 kullanıcı alınır.
- **D (sıra değişmiyor, kontrol):** d_u = 0. Aday küme büyüklüğü: 490 (= 8.11%). Maskelemenin her kullanıcının sırasını değiştirmediğini gösterir.

**Figür başlığı için önerilen ölçüt cümlesi:** "Kullanıcılar önceden yazılmış bir kuralla seçildi (seed 20261012): iki tipik kullanıcı (geçmiş-üstte sayısı ve top-10'daki geçmiş öğesi sayısı popülasyon medyanında), maskelemenin hedefi top-10'a soktuğu kullanıcılardan rastgele biri ve sırası değişmeyen kullanıcılardan rastgele biri."

## Seçilen kullanıcılar

| kategori | user_id | hedef (id · film) | r_u | m_u | d_u | g_u | geçmiş uzunluğu |
|---|---|---|---|---|---|---|---|
| T1 | 2699 | 1944 · From Here to Eternity (1953) | 95 | 86 | 9 | 3 | 98 |
| T2 | 3580 | 2000 · Lethal Weapon (1987) | 51 | 42 | 9 | 3 | 70 |
| K | 2356 | 2529 · Planet of the Apes (1968) | 15 | 9 | 6 | 4 | 22 |
| D | 2032 | 2881 · Double Jeopardy (1999) | 3 | 3 | 0 | 2 | 61 |

### T1 · kullanıcı 2699

Hedef: 1944 From Here to Eternity. Sıra (0 tabanlı): maskesiz 95, maskeli 86. Train geçmişinin son 5 öğesi (eskiden yeniye): 1354 Breaking the Waves, 1270 Back to the Future, 920 Gone with the Wind, 3252 Scent of a Woman, 1185 My Left Foot.

| # | maskesiz top-10 | G/H | maskeli top-10 | H |
|---|---|---|---|---|
| 1 | 1704 Good Will Hunting (1997) | G | 3152 Last Picture Show, The (1971) |  |
| 2 | 3152 Last Picture Show, The (1971) |  | 1358 Sling Blade (1996) |  |
| 3 | 1358 Sling Blade (1996) |  | 1957 Chariots of Fire (1981) |  |
| 4 | 1957 Chariots of Fire (1981) |  | 2313 Elephant Man, The (1980) |  |
| 5 | 1185 My Left Foot (1989) | G | 150 Apollo 13 (1995) |  |
| 6 | 2313 Elephant Man, The (1980) |  | 2336 Elizabeth (1998) |  |
| 7 | 150 Apollo 13 (1995) |  | 2501 October Sky (1999) |  |
| 8 | 36 Dead Man Walking (1995) | G | 1231 Right Stuff, The (1983) |  |
| 9 | 2336 Elizabeth (1998) |  | 3105 Awakenings (1990) |  |
| 10 | 2501 October Sky (1999) |  | 3360 Hoosiers (1986) |  |

### T2 · kullanıcı 3580

Hedef: 2000 Lethal Weapon. Sıra (0 tabanlı): maskesiz 51, maskeli 42. Train geçmişinin son 5 öğesi (eskiden yeniye): 2115 Indiana Jones and the Temple of Doom, 1356 Star Trek: First Contact, 2167 Blade, 1527 Fifth Element, The, 2193 Willow.

| # | maskesiz top-10 | G/H | maskeli top-10 | H |
|---|---|---|---|---|
| 1 | 1722 Tomorrow Never Dies (1997) |  | 1722 Tomorrow Never Dies (1997) |  |
| 2 | 112 Rumble in the Bronx (1995) |  | 112 Rumble in the Bronx (1995) |  |
| 3 | 1580 Men in Black (1997) |  | 1580 Men in Black (1997) |  |
| 4 | 349 Clear and Present Danger (1994) |  | 349 Clear and Present Danger (1994) |  |
| 5 | 1573 Face/Off (1997) | G | 10 GoldenEye (1995) |  |
| 6 | 2193 Willow (1988) | G | 2528 Logan's Run (1976) |  |
| 7 | 10 GoldenEye (1995) |  | 1587 Conan the Barbarian (1982) |  |
| 8 | 2528 Logan's Run (1976) |  | 163 Desperado (1995) |  |
| 9 | 1587 Conan the Barbarian (1982) |  | 2353 Enemy of the State (1998) |  |
| 10 | 3527 Predator (1987) | G | 165 Die Hard: With a Vengeance (1995) |  |

### K · kullanıcı 2356

Hedef: 2529 Planet of the Apes. Sıra (0 tabanlı): maskesiz 15, maskeli 9. Train geçmişinin son 5 öğesi (eskiden yeniye): 1028 Mary Poppins, 1204 Lawrence of Arabia, 2944 Dirty Dozen, The, 3873 Cat Ballou, 1333 Birds, The.

| # | maskesiz top-10 | G/H | maskeli top-10 | H |
|---|---|---|---|---|
| 1 | 1333 Birds, The (1963) | G | 2160 Rosemary's Baby (1968) |  |
| 2 | 2160 Rosemary's Baby (1968) |  | 3330 Splendor in the Grass (1961) |  |
| 3 | 3330 Splendor in the Grass (1961) |  | 1304 Butch Cassidy and the Sundance Kid (1969) |  |
| 4 | 3168 Easy Rider (1969) | G | 154 Belle de jour (1967) |  |
| 5 | 2132 Who's Afraid of Virginia Woolf? (1966) | G | 2300 Producers, The (1968) |  |
| 6 | 1304 Butch Cassidy and the Sundance Kid (1969) |  | 3507 Odd Couple, The (1968) |  |
| 7 | 154 Belle de jour (1967) |  | 1949 Man for All Seasons, A (1966) |  |
| 8 | 2300 Producers, The (1968) |  | 1947 West Side Story (1961) |  |
| 9 | 3507 Odd Couple, The (1968) |  | 1387 Jaws (1975) |  |
| 10 | 3873 Cat Ballou (1965) | G | 2529 Planet of the Apes (1968) | **H** |

### D · kullanıcı 2032

Hedef: 2881 Double Jeopardy. Sıra (0 tabanlı): maskesiz 3, maskeli 3. Train geçmişinin son 5 öğesi (eskiden yeniye): 3534 28 Days, 2916 Total Recall, 2706 American Pie, 1909 X-Files: Fight the Future, The, 1687 Jackal, The.

| # | maskesiz top-10 | G/H | maskeli top-10 | H |
|---|---|---|---|---|
| 1 | 1876 Deep Impact (1998) |  | 1876 Deep Impact (1998) |  |
| 2 | 292 Outbreak (1995) |  | 292 Outbreak (1995) |  |
| 3 | 442 Demolition Man (1993) |  | 442 Demolition Man (1993) |  |
| 4 | 2881 Double Jeopardy (1999) | **H** | 2881 Double Jeopardy (1999) | **H** |
| 5 | 288 Natural Born Killers (1994) |  | 288 Natural Born Killers (1994) |  |
| 6 | 2699 Arachnophobia (1990) |  | 2699 Arachnophobia (1990) |  |
| 7 | 434 Cliffhanger (1993) |  | 434 Cliffhanger (1993) |  |
| 8 | 1687 Jackal, The (1997) | G | 423 Blown Away (1994) |  |
| 9 | 423 Blown Away (1994) |  | 1552 Con Air (1997) |  |
| 10 | 1833 Mercury Rising (1998) | G | 208 Waterworld (1995) |  |

G = öğe kullanıcının train geçmişinde (maskeli listede maskelenir). H = hedef öğe. Sıralar 0 tabanlıdır (sıra 0 = top-1).

## Kanıt zinciri ve denetimler

- Checkpoint `rakip/checkpoints/seed_42/SASRec-best.pth` sha256 `0e51d004e9a56ba255874613a6b59a4ba69875706a0d9ba3368d7bd3116cfae0` ve config kaynağı `rakip/checkpoints/seed_42/SASRec-last.pth` sha256 `6588ed3b016992bd5fbbdf4fce9df5094f6aa956f1abd2f6a0c5ebbfea0412c5`, `sonuclar/muhurlu/MUHUR.json` ile eşleşti. Kısıtlı unpickler kullanıldı (maskeli_yeniden_puanla.py izin listesi).
- Skor ve geçmiş yolu `maskeli_yeniden_puanla.py` (sha256 `2692692e4769d9d27284244b639aec40ca472cf3e7f5097d1bd29c729bdfc645`) modülünden içe aktarıldı.
- (i) r/m/d/g değerleri `cikti/maskeli_baseline_ithal_s42.csv` ile 6040/6040 kullanıcıda eşit.
- (ii) Maskesiz top-10 `runs/baseline_ithal_s42/preds_valid.csv` ile karşılaştırıldı: küme farkı 0, yalnız sıra farkı 0 kullanıcı.
- (iii) Maskeli top-10'da geçmiş öğesi: 0 kullanıcı.
- Ortam: python 3.9.6, torch 2.8.0, recbole 1.2.1, macOS-26.6.2-arm64-arm-64bit, PYTHONHASHSEED=0, CPU.
- Komut: `<venv>/bin/python sonuclar/faz15-betik/g2_nitel_panel.py --tmp <scratch>` (workspace kökünden).
- CSV: `sonuclar/G2_nitel_panel.csv` (80 satır = 4 kullanıcı × 2 liste × 10).
