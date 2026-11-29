# K3.5 Hata Analizi: SASRec (RecBole 1.2.1) ML-1M'de nerede yanılıyor?

*deney-tahlilci, mod: hata-analizi, 2026-10-12. Yeniden eğitim yapılmadı. Test kümesi çağrılmadı: test hedefinin kimliğine hiç bakılmadı, `test_data` üzerinde dönülmedi. Bütün sayılar VALID (P1, TO + LOO) üzerinden ve aşağıdaki iki betiğin çıktısından alındı.*

## 0. Kapı (dongu-pipeline K3.5)

**GEÇTİ.** Aşağıda ölçülmüş 6 zayıflık (Z1–Z6) ve 2 protokol bulgusu (P1–P2) var. P1 ve P2 rakibin değil değerlendirme hattının zayıflığıdır. Kırmızı bayrak sayısı 1 (P2: zaman damgası çözünürlüğü, §3.2). Bu bayrak bir yazılım hatası değil, belgelenmesi gereken bir protokol tehdidi. Mevcut sonuçları geçersiz kılmıyor, ama makalede yazılmadan geçilemez.

## 1. Girdiler ve yöntem

| girdi | ne |
|---|---|
| `runs/baseline_ithal_s{42,1234,2020}/preds_valid.csv` | ebeveyn (T4, L=50), maskesiz full, kullanıcı başına sıra + top-10 |
| `runs/h01a3_{uni100,pop100}_s*/preds_valid.csv` | H01: aynı ağırlıklar, örneklenmiş değerlendirme |
| `runs/{baseline_L50,H03_len200}_tam_s*/preds_valid.csv` | H03 (A100, L=50 / L=200) |
| `rakip/checkpoints/seed_*/SASRec-best.pth`, `ckpt/{baseline_L50,H03_len200}_tam_s*/SASRec-best.pth` | yalnız çıkarım: geçmiş-maskeli karşı-olgu (§3.1) |
| `data/ml-1m/ml-1m.inter` | eğitim geçmişi, popülerlik, zaman. Kullanıcı başına sıralı listenin son 2 öğesi atıldı; test öğesinin kimliği okunmadı |

- **Eğitim geçmişinin yeniden kurulumu.** P1 bağ kuralı kullanıldı: float32 timestamp, kararlı sıralama, eşitlikte dosya sırası. Denetim: 6,040 kullanıcının hepsinde sondan ikinci öğe `preds_valid.csv` hedefiyle aynı, geçmiş uzunluğu `gecmis_uzunlugu` ile aynı. Hedef popülerliği H01'in `hedef_train_pop` sütunuyla %100 aynı (`cikti/ozet.json`).
- **Maskeli karşı-olgu.** 9 checkpoint (3 ebeveyn + 3 L50 + 3 L200), RecBole'un kendi skor yolu `Trainer._full_sort_batch_eval` ile CPU'da yeniden puanlandı. Maskesiz sıra 7 checkpoint'te preds ile bire bir aynı çıktı. Kalan 2 kullanıcıda (H03 L200 s42 #5643: 995→994; s1234 #1158: 1990→1991) top-10 dışında ±1 fark var. H03 kartının bildirdiği kayan nokta eşitliğiyle aynı. Kırılımlarda maskesiz sıra olarak preds değeri kullanıldı.
- **Metrikler.** NDCG@10 ve HR@10. Her kova için seed başına ortalama, 3 seed üzerinden ort ± std (ddof=1) ve kullanıcı düzeyinde %95 GA verildi. GA için kullanıcı metriği önce 3 seed üzerinden ortalandı, sonra kova içinde yüzdelik bootstrap yapıldı (B=5,000, rng 20261012). GA seed varyansını içermez. Farklar eşli (aynı kullanıcı, aynı seed).
- **Popülerlik kademesi.** Train sayımına göre sıralanan 3,705 öğenin ilk %20'si head (741 öğe, pop ≥ 423, train etkileşimlerinin %65.2'si), sonraki %30'u torso (1,111 öğe, pop ≥ 122), kalan %50'si tail (1,853 öğe). Hedef dağılımı: head 3,738, torso 1,699, tail 603.
- Kova std'si bu tabloda 0.0011, leaderboard'da 0.0012. Fark, leaderboard'ın RecBole'un 4 haneye yuvarlanmış değerlerini kullanmasından geliyor.

## 2. Ebeveynin kırılım tablosu (full, maskesiz, n=3 seed)

| eksen | kova | n | NDCG@10 ort ± std | %95 GA | HR@10 ort ± std | %95 GA |
|---|---|---|---|---|---|---|
| tümü | — | 6040 | 0.1426 ± 0.0011 | [0.1363, 0.1491] | 0.2717 ± 0.0003 | [0.2611, 0.2822] |
| geçmiş uzunluğu | ≤50 | 1874 | 0.1766 ± 0.0026 | [0.1645, 0.1890] | 0.3396 ± 0.0053 | [0.3195, 0.3597] |
| | 51–100 | 1309 | 0.1560 ± 0.0021 | [0.1418, 0.1705] | 0.2921 ± 0.0049 | [0.2689, 0.3155] |
| | 101–200 | 1296 | 0.1357 ± 0.0037 | [0.1220, 0.1494] | 0.2569 ± 0.0080 | [0.2348, 0.2793] |
| | 201–400 | 967 | 0.1026 ± 0.0022 | [0.0891, 0.1164] | 0.1979 ± 0.0039 | [0.1737, 0.2227] |
| | 401+ | 594 | 0.0863 ± 0.0016 | [0.0699, 0.1032] | 0.1655 ± 0.0039 | [0.1375, 0.1947] |
| hedef kademesi | head | 3738 | 0.1675 ± 0.0010 | [0.1587, 0.1763] | 0.3126 ± 0.0023 | [0.2986, 0.3266] |
| | torso | 1699 | 0.1146 ± 0.0025 | [0.1042, 0.1254] | 0.2299 ± 0.0076 | [0.2117, 0.2490] |
| | tail | 603 | 0.0674 ± 0.0016 | [0.0534, 0.0825] | 0.1365 ± 0.0069 | [0.1117, 0.1631] |
| hedef pop. beşte biri | q1 (≤225) | 1201 | 0.0816 ± 0.0024 | [0.0707, 0.0928] | 0.1679 ± 0.0064 | [0.1488, 0.1885] |
| | q5 (>1237) | 1210 | 0.1869 ± 0.0016 | [0.1714, 0.2029] | 0.3471 ± 0.0022 | [0.3215, 0.3725] |
| son eğitim → valid boşluğu | 0 sn | 1886 | 0.2161 ± 0.0013 | [0.2030, 0.2292] | 0.4017 ± 0.0015 | [0.3807, 0.4222] |
| | 1–60 sn | 2765 | 0.1502 ± 0.0019 | [0.1407, 0.1604] | 0.2882 ± 0.0019 | [0.2722, 0.3048] |
| | 1 dk – 1 sa | 966 | 0.0324 ± 0.0008 | [0.0252, 0.0401] | 0.0735 ± 0.0010 | [0.0580, 0.0894] |
| | 1 sa – 1 gün | 40 | 0.0000 ± 0.0000 | [0, 0] | 0.0000 | [0, 0] |
| | 1–30 gün | 204 | 0.0196 ± 0.0029 | [0.0067, 0.0361] | 0.0376 ± 0.0028 | [0.0163, 0.0654] |
| | >30 gün | 179 | 0.0181 ± 0.0028 | [0.0069, 0.0321] | 0.0447 ± 0.0056 | [0.0186, 0.0764] |
| valid ile aynı float32 ts'yi paylaşan eğitim etkileşimi | 0 | 2324 | 0.0444 ± 0.0018 | [0.0388, 0.0502] | 0.0964 ± 0.0048 | [0.0849, 0.1077] |
| | 1–2 | 2040 | 0.1627 ± 0.0022 | [0.1513, 0.1744] | 0.3098 ± 0.0069 | [0.2910, 0.3283] |
| | 3–9 | 1584 | 0.2516 ± 0.0020 | [0.2366, 0.2665] | 0.4640 ± 0.0055 | [0.4404, 0.4872] |
| | ≥10 | 92 | 0.3037 ± 0.0058 | [0.2403, 0.3711] | 0.5471 ± 0.0063 | [0.4529, 0.6413] |
| valid zamanı | 2000-Ç2 | 716 | 0.1232 ± 0.0014 | [0.1068, 0.1403] | 0.2430 ± 0.0042 | [0.2132, 0.2733] |
| | 2000-Ç3 | 1717 | 0.1475 ± 0.0017 | [0.1360, 0.1598] | 0.2893 ± 0.0024 | [0.2697, 0.3098] |
| | 2000-Ç4 | 2474 | 0.1778 ± 0.0021 | [0.1666, 0.1893] | 0.3300 ± 0.0016 | [0.3122, 0.3476] |
| | 2001 | 571 | 0.0981 ± 0.0044 | [0.0807, 0.1162] | 0.1862 ± 0.0071 | [0.1570, 0.2172] |
| | 2002–03 | 562 | 0.0427 ± 0.0014 | [0.0310, 0.0552] | 0.0854 ± 0.0018 | [0.0641, 0.1079] |
| aktif süre (ilk eğitim → valid) | <1 gün | 3888 | 0.1686 ± 0.0010 | [0.1600, 0.1770] | 0.3191 ± 0.0032 | [0.3051, 0.3329] |
| | ≥365 gün | 657 | 0.0438 ± 0.0014 | [0.0329, 0.0556] | 0.0878 ± 0.0018 | [0.0685, 0.1091] |
| top-10'daki geçmiş öğesi (3 seed ort.) | [0,1) | 133 | 0.0978 ± 0.0087 | [0.0650, 0.1329] | 0.2030 ± 0.0075 | [0.1454, 0.2682] |
| | [1,3) | 2546 | 0.1578 ± 0.0020 | [0.1473, 0.1680] | 0.2989 ± 0.0012 | [0.2820, 0.3162] |
| | [3,5) | 2188 | 0.1512 ± 0.0013 | [0.1406, 0.1623] | 0.2867 ± 0.0028 | [0.2698, 0.3044] |
| | ≥5 | 1173 | 0.0989 ± 0.0048 | [0.0865, 0.1114] | 0.1927 ± 0.0031 | [0.1714, 0.2137] |

Kovaların tamamı ve bütün kollar (full maskeli, uni100, pop100, L50, L200, ikisinin maskelisi) `hata-analizi-kirilim.csv`'de.

## 3. Bulunan zayıflıklar

Her biri için: ölçülen değer → hangi manipülasyon ailesinin hedefleyebileceği (`manipulasyon-kutuphanesi.md`).

### Z1. Uzun geçmişli kullanıcılar (monoton bozulma)
NDCG@10 geçmiş ≤50 kovasında 0.1766 [0.1645, 0.1890], 401+ kovasında 0.0863 [0.0699, 0.1032]. HR@10 0.3396'dan 0.1655'e düşüyor. Düşüş beş kovada da tekdüze. Seed'ler arası kova std'si ≤0.0037.
- **Hedefleyen aile:** Akla gelen A1/A6 (uzunluk, mimari). Ancak H03 (L 50→200) bu kovalarda kazanç değil kayıp üretti (§4.2). Uzunluk tek başına çare değil. Uzun geçmişli kullanıcılar aynı zamanda büyük ölçüde "uzun süre aktif / geç dönem" kullanıcıları (Z4, Z5). Hata kütlesi buradan çok, zamansal boşlukta toplanıyor olabilir. Ayrıştırmadan yeni bir uzunluk kartı açılmamalı.

### Z2. Uzun kuyruk ve popülerlik yanlılığı
- Tail hedeflerde NDCG@10 0.0674 [0.0534, 0.0825], head hedeflerde 0.1675 [0.1587, 0.1763]. Beşte bir dilimlerde q1 0.0816, q5 0.1869, aradaki dilimlerde tekdüze artış var.
- Önerilerin popülerlik çarpıklığı: top-10 slotlarının %69.4–70.3'ü head öğe, oysa valid hedeflerin %61.9'u head. Tail öğe slotların yalnız %4.5–4.9'unu alıyor, hedeflerin ise %9.98'i tail. Bütün kullanıcıların top-10'larında geçen farklı öğe sayısı 2,444–2,494 (3,706 öğelik katalogda).
- **Hedefleyen aile:** A5 (kayıp: popülerliğe göre düzeltilmiş ya da örneklenmiş CE/gBCE). Tail n=603 olduğu için kova GA'sı geniş. Etki ancak `alt_grup` kaydıyla görülebilir (M7).

### Z3. Maskelenmemiş geçmiş top-10'u boşa harcıyor (protokol kaynaklı, en büyük tek kütle)
- ML-1M'de kullanıcı-öğe çifti tekrarlanmıyor (ham dosyada yinelenen çift 0). Valid hedef hiçbir kullanıcının eğitim geçmişinde yok (0/6040). Yani geçmişteki bir öğe top-10'da **hiçbir zaman doğru olamaz**.
- Buna rağmen top-10'daki 10 slotun ortalama 3.33–3.36'sı (seed 42 / 1234 / 2020: 3.360 / 3.333 / 3.332) kullanıcının zaten oyladığı öğe. Kullanıcıların %98.2–98.4'ünün top-10'unda en az bir geçmiş öğesi var. Hedeften yüksek skorlu geçmiş öğesi sayısının medyanı 9.
- Geçmiş maskelendiğinde (Kang & McAuley resmî kodunun yaptığı gibi, `literatur-cipa.md` §1) val NDCG@10 **0.1426 → 0.1888** çıkıyor. Fark +0.0462 [+0.0439, +0.0485], ×1.32, seed başına +0.0473 / +0.0446 / +0.0468. HR@10 farkı +0.0556 [+0.0514, +0.0599]. Maskeyle top-10'a giren kullanıcı sayısı seed başına 341 / 331 / 336.
- Kazanç en çok top-10'unda ≥5 geçmiş öğesi olan kullanıcılarda: +0.0802 [+0.0724, +0.0879], ×1.81. Seçilim etkisini görmek için: maskesiz NDCG bu kovada 0.0989, [1,3) kovasında 0.1578.
- **Hedefleyen aile:** A8 (çıkarım zamanında geçmiş filtresi). Ama bu bir model iyileştirmesi değil, A12 protokol farkı. Makalede "kazanç" diye sunulamaz. Bir protokol ekseni olarak raporlanmalı (§5).

### Z4. Oturumlar arası tahmin neredeyse çöküyor (zaman boşluğu)
- Son eğitim etkileşimi ile valid arasındaki boşluk 0 sn ise NDCG@10 0.2161, 1–60 sn ise 0.1502, 1 dk – 1 sa ise 0.0324, >30 gün ise 0.0181. 1 sa – 1 gün kovasında (n=40) üç seed'de de hiç isabet yok.
- Valid hedefi hiçbir eğitim etkileşimiyle aynı float32 zaman damgasını paylaşmayan 2,324 kullanıcıda (%38.5) NDCG@10 0.0444 [0.0388, 0.0502], HR@10 0.0964.
- Karıştırıcı denetimi: yalnız boşluğu ≤60 sn olan kullanıcılarda da bağ farkı sürüyor. Bağ yok (n=936): 0.0690 [0.0579, 0.0806]. Bağ var (n=3,715): 0.2042 [0.1948, 0.2135].
- Yorum: modelin başarısının büyük bölümü, aynı oylama patlamasında (ML-1M'de kullanıcı birçok filmi aynı dakika içinde oyluyor) bir sonraki öğeyi tahmin etmekten geliyor. Gerçek "sonraki ziyaret" tahmini zayıf.
- **Hedefleyen aile:** A6 (zaman farkına duyarlı konum kodlaması). Bunun için hipotez kartı ve literatür çıpası gerekir; tahlilci kart yazmaz. Ayrıca A12: protokol ekseni olarak "oturum içi vs oturumlar arası hedef".

### Z5. Geç dönem / uzun süre aktif kullanıcılar
- Valid'i 2002–03'e düşen 562 kullanıcıda NDCG@10 0.0427 [0.0310, 0.0552]. 2000-Ç4'teki 2,474 kullanıcıda 0.1778.
- İlk eğitim etkileşiminden valid'e ≥365 gün geçen 657 kullanıcıda 0.0438. <1 gün olan 3,888 kullanıcıda 0.1686.
- Bu eksen Z4 ile iç içe: geç dönem kullanıcıları seyrek geri dönen kullanıcılar. Ayrı bir mekanizma olduğu gösterilmedi. Z4'ün dağılım kayması yüzü olarak okunmalı.
- **Hedefleyen aile:** A7 (dağılım kayması) ya da H02 (zamansal bölme, P2). H02 sonuçları içe aktarıldığında aynı betik koşturulup bu kova karşılaştırılmalı.

### Z6. Kullanıcı düzeyinde seed kararsızlığı ve bunun H03'ü sınaması
- Ebeveyn: kullanıcıların %9.59'unun hit@10 durumu 3 seed arasında değişiyor (2/3 + 1/3). %68.0'ı hiçbir seed'de, %22.4'ü her seed'de isabet alıyor. Seed çiftleri arası hit çevirme oranı %6.1–6.6. Kullanıcı sırası Spearman ρ = 0.974–0.975.
- Kararsızlık kısa geçmişte ve head hedeflerde daha yüksek: ≤50'de %11.6, >200'de %6.1, head'de %10.1, tail'de %6.0.
- A100 L50 kolu: seed çiftleri arası çevirme %6.2–7.4, kararsız kullanıcı %10.5. Aynı seed'de L50→L200 çevirme oranı %7.6 / %8.1 / %8.2. Net hit farkı (L200 − L50) −42 / −10 / +22. Model değişikliğinin kullanıcı düzeyindeki etkisi seed değişikliğinin etkisinden pek büyük değil.
- **Hedefleyen aile:** A9 (seed ortalaması / ensemble), tablo kapatıcı olarak. Makale için önemli olan şu: n=3 seed'de 0.004 düzeyindeki Δ'lar (H03) seed gürültüsünün sınırında.

## 3b. Protokol bulguları (rakibin değil hattın zayıflığı)

### P1. Geçmiş maskesi = ×1.32 (yukarıda Z3)
L50/L200 kolları için de aynı: L50 0.1421 → 0.1875, L200 0.1380 → 0.1868 (`hata-analizi-kirilim.csv`, `k_tum`). Ebeveynin maskeli değeri 0.1888, kapı aralığının [0.084, 0.1757] üstünde. Literatür üst ucu F11 0.1687 (len 200, dropout 0.2). Bu değer kapı kararını değiştirmez, çünkü kapı RecBole maskesiz protokolüyle tanımlı. Ama literatür kıyasının hangi maskeyle yapıldığı her satırda yazılmalı. Mamba4Rec/DuoRec gibi RecBole tabanlı kaynaklar da büyük olasılıkla maskesiz. Bu bir çıkarım, kaynaklarda doğrulanmadı.

### P2. [KIRMIZI BAYRAK, I-grubu] Zaman damgası float32'ye yuvarlanıyor, LOO hedefi kayıyor
- RecBole 1.2.1 `Dataset.build()` → `_change_feat_format()` → `_dataframe_to_interaction()`. Burada FLOAT alanlar `torch.FloatTensor`'a (float32) çevriliyor ve TO sıralaması bundan sonra yapılıyor (`recbole/data/dataset/dataset.py`). ML-1M zaman damgaları ~9.7e8 düzeyinde, float32 çözünürlüğü bu ölçekte 64 sn. Bu yüzden 64 sn'lik pencere içindeki etkileşimlerin sırası zamanla değil dosya sırasıyla belirleniyor.
- Ölçülen (veri ve yeniden kurulumdan): kullanıcı içinde ardışık eğitim çiftlerinin 718,612'si aynı float32 değerini paylaşıyor. Bu çiftlerin %25.9'unda ham saniye **azalıyor**, yani sıra kronolojik değil. Bağ içinde item_id'nin artma oranı %57.8. Dosya sırası ne rastgele ne de kimliğe göre sıralı.
- **Valid hedefi ham saniye sırasıyla kurulsaydı 1,978 / 6,040 kullanıcıda (%32.7) farklı bir öğe olurdu.** 1,370 kullanıcının (%22.7) eğitim geçmişinde, ham zamanı valid hedefinden SONRA olan en az bir öğe var (toplam 2,841 etkileşim, hepsi ≤64 sn içinde). Bu kullanıcıların NDCG@10'u 0.2107, diğerlerininki 0.1227. Bu ilişki karışık: "ters sıralı" kullanıcılar zaten bağ kovasında. Nedensellik iddia edilmiyor.
- Yorum: Bu bir sızıntı denetimi ihlali değil. Valid/test öğeleri eğitime girmiyor, H02/H03 sızıntı sayaçları 0. Ama "son öğe" tanımı protokolün bir yan ürünü. Literatürde ML-1M zaman damgası çakışmalarını araç olarak ele alan bir kaynak var: SplitLight, [arXiv:2602.19339](https://arxiv.org/abs/2602.19339), özette "timestamp anomalies". Arama özetinde bu kaynağa ML-1M için "etkileşimlerin yarısından fazlası" diye bir oran atfedildi, fakat özet sayfada bu sayı **doğrulanamadı**, kullanılmamalı. Bu belirsizliğin LOO metriğine nicel etkisini ölçen bir kaynak bulunamadı.
- **Yapılacak:** (a) makalenin protokol bölümüne "TO sıralaması float32 zaman damgasıyla, bağlar dosya sırasıyla" cümlesi ve %32.7 değeri girsin. (b) Ham saniye (float64) ile yeniden bölünmüş bir P1' kolu ayrı bir protokol ekseni olabilir. Bu yeniden eğitim ister, kullanıcı kararı gerekir. (c) H02'nin (P2 zamansal bölme) de aynı float32 sıralamasından geçip geçmediği H02 içe aktarımında denetlenmeli (H02 dosyalarına bu ajan dokunmadı).

## 4. H01 ve H03 kırılımları

### 4.1 H01: örneklenmiş değerlendirme şişmesi hangi kovalarda büyük
`hata-analizi-fark.csv`, karşılaştırma `uni100 - full_maskesiz` / `pop100 - full_maskesiz`. Oran = örneklenmiş / full.

| kova | n | full | uni100 (oran) | pop100 (oran) | full maskeli (oran) |
|---|---|---|---|---|---|
| tümü | 6040 | 0.1426 | 0.6105 (×4.28) | 0.4832 (×3.39) | 0.1888 (×1.32) |
| head | 3738 | 0.1675 | 0.6589 (×3.93) | 0.5040 (×3.01) | 0.2144 (×1.28) |
| tail | 603 | 0.0674 | 0.4420 (×6.55) | 0.3857 (×5.72) | 0.1062 (×1.57) |
| geçmiş ≤50 | 1874 | 0.1766 | 0.6946 (×3.93) | 0.5365 (×3.04) | 0.2248 (×1.27) |
| geçmiş >200 | 1561 | 0.0964 | 0.4839 (×5.02) | 0.4000 (×4.15) | 0.1394 (×1.45) |
| float32 bağ yok | 2324 | 0.0444 | 0.4131 (×9.31) | 0.2847 (×6.42) | 0.0653 (×1.47) |
| bağ 3–9 | 1584 | 0.2516 | 0.7998 (×3.18) | 0.6780 (×2.69) | 0.3233 (×1.29) |
| boşluk >30 gün | 179 | 0.0181 | 0.2320 (×12.84) | 0.1437 (×7.95) | 0.0299 (×1.65) |
| 2002–03 | 562 | 0.0427 | 0.3202 (×7.49) | 0.2180 (×5.10) | 0.0680 (×1.59) |

- **Bulgu:** Örneklenmiş değerlendirme, modelin en zayıf olduğu alt gruplarda (tail, uzun geçmiş, oturumlar arası, geç dönem) **orantısal olarak en çok** şişiyor. Bu yüzden alt gruplar arası farkı sıkıştırıyor. Örnek: bağ yok / bağ 3–9 oranı full'de 0.0444 / 0.2516, uni100'de 0.4131 / 0.7998. Kova sıralaması korunuyor, ama full'de görünen zayıflıklar uni100'de görünür olmaktan çıkıyor.
- pop100'ün mutlak şişmesi popülerlik dilimleri boyunca neredeyse düz: q1 +0.342, q5 +0.329. uni100'ünki popüler hedefte daha büyük: q1 +0.408, q5 +0.499. Bu, H01 kartındaki çeyrek gözlemiyle tutarlı.

### 4.2 H03: L200 kaybı kovalara nasıl dağılıyor, ve maske altında ne oluyor
`hata-analizi-fark.csv`, `L200_A100 - L50_A100` ve `L200_A100_maskeli - L50_A100_maskeli`.

| kova | n | Δ maskesiz [%95 GA] | Δ maskeli [%95 GA] |
|---|---|---|---|
| tümü | 6040 | **−0.0041** [−0.0066, −0.0016] | **−0.0007** [−0.0035, +0.0020] |
| ≤50 | 1874 | −0.0010 [−0.0054, +0.0035] | +0.0046 [−0.0001, +0.0094] |
| 51–200 | 2605 | −0.0063 [−0.0104, −0.0021] | −0.0040 [−0.0088, +0.0005] |
| >200 | 1561 | −0.0041 [−0.0082, 0.0000] | −0.0017 [−0.0062, +0.0028] |
| top-10'da ≥5 geçmiş öğesi | 1173 | −0.0077 [−0.0124, −0.0031] | −0.0074 [−0.0135, −0.0013] |
| float32 bağ yok | 2324 | −0.0003 [−0.0025, +0.0020] | −0.0008 [−0.0037, +0.0020] |
| bağ 3–9 | 1584 | −0.0091 [−0.0152, −0.0033] | −0.0018 [−0.0082, +0.0049] |
| aktif 30–365 gün | 723 | −0.0123 [−0.0187, −0.0060] | −0.0090 [−0.0171, −0.0008] |

- L200, top-10'una daha çok geçmiş öğesi koyuyor. Seed başına ortalama geçmiş öğesi L200'de 3.353 / 3.387 / 3.332, L50'de 3.265 / 3.238 / 3.364 (`cikti/maskeli_ozet.json`). Geçmiş maskelendiğinde genel Δ −0.0041'den −0.0007'ye iniyor ve GA sıfırı kapsıyor. HR@10 Δ maskesiz −0.0017 [−0.0063, +0.0031], maskeli −0.0001 [−0.0047, +0.0046].
- **H03 kararına etkisi:** Kill kuralı 1 (Δ ≤ +0.003) iki protokolde de tetikleniyor, ÖLDÜR değişmez. Ama kartın "Öğrenilen" bölümündeki "hafif negatif, kullanıcı GA'sı sıfırı dışlıyor" ifadesi **protokole bağlı**. Maskesiz protokolde L200'ün kaybının büyük kısmı, zaten görülmüş öğeleri öne alması (tekrar önerme) ile açıklanıyor. Maskeli protokolde etki ayırt edilemiyor. Başarısız denemeler tablosuna "Δ ≈ 0 (maskeli), −0.004 (maskesiz, RecBole)" diye iki sayıyla girmesi öneriliyor. Bu bir tahlil önerisi, kartın üstü değiştirilmedi.
- Kayıp, bağ (aynı patlama) kovalarında toplanıyor, bağsız kullanıcılarda Δ ≈ 0. Yani L200 cross-session tahmini kötüleştirmiyor ama iyileştirmiyor da. Kang T5'in beklediği uzun-bağlam kazancı burada görünmüyor.

## 5. Makalenin "protokol etkisi" anlatısına önerilen kırılımlar

Öncelik sırasıyla. Her biri tek tablo satırı ya da tek figür olarak verilebilir:

1. **Geçmiş maskesi ekseni (P1).** full-maskesiz 0.1426 → full-maskeli 0.1888 (×1.32) → pop100 0.4832 (×3.39) → uni100 0.6105 (×4.28). Aynı ağırlıklarla dört protokol. Literatür tablolarındaki 0.09–0.19 bandının içindeki farkın bir kısmını açıklayabilecek, ölçülmüş bir eksen. H01 tablosuna bir sütun olarak eklenmesi en ucuz yol (yeni eğitim yok, `maskeli_yeniden_puanla.py` hazır).
2. **Protokol × alt grup etkileşimi (§4.1).** "Örneklenmiş metrik en zayıf alt gruplarda en çok şişer" bulgusu için tail ×6.55 vs head ×3.93 ve bağ yok ×9.31 vs bağ 3–9 ×3.18 değerlerini içeren tek bir ısı haritası ya da tablo. Sampled metrics eleştirisini (Krichene & Rendle; çıpada Dallmann T3) alt grup düzeyine taşıyor. Çıpada olmayan kaynaklar için `literatur-arastirmacisi`na künye doğrulatılmalı.
3. **Zaman damgası çözünürlüğü (P2).** "%32.7 kullanıcının LOO hedefi sıralama hassasiyetine bağlı" cümlesi protokol bölümüne ya da tehditler bölümüne girmeli. Bir float64 kolu açılırsa (yeniden eğitim) güçlü bir dördüncü protokol ekseni olur.
4. **Oturum içi / oturumlar arası ayrımı (Z4).** Toplam NDCG'nin büyük kısmı aynı patlama içindeki hedeflerden geliyor (bağ yok 0.0444 vs bağ var 0.16–0.30). Bu, "ML-1M sıralı öneri benchmark'ı aslında neyi ölçüyor" tartışmasına girer.
5. **H03'ün protokole bağlılığı (§4.2).** "Uzunluk etkisi maskesiz −0.0041 (GA sıfırı dışlıyor), maskeli −0.0007 (dışlamıyor)". Küçük model farklarının işaretinin değerlendirme protokolüne bağlı olabileceğine dair tek ve somut örnek.
6. Seed kararsızlığı (Z6) yalnız istatistik ve sınırlılık notu olarak girmeli, ana anlatıya değil.

Makaleye **girmemesi** önerilenler: popülerlik çeyreği ve zaman kovalarının ayrıntılı tabloları (Z2, Z5 tek cümle yeter), aktif süre ekseni (Z4/Z5 ile çakışıyor).

## 6. Beklenmeyen bulgular

- **P2:** float32 sıralaması valid hedefini %32.7 kullanıcıda değiştiriyor. Önceki raporlarda bu yoktu (`replikasyon-kapisi.md` yalnız bağ kuralını yazıyor).
- **Maskeli H03 Δ'sı ≈ 0.** H03'ün "hafif negatif" etkisinin çoğu geçmiş öğelerini tekrar önermekten geliyor.
- **Başarının büyük kısmı aynı oylama patlamasında.** Bağsız %38.5 kullanıcıda NDCG@10 0.0444.
- Maskeli ebeveyn 0.1888, literatürün len-200 + dropout-0.2 değerinden (F11 0.1687) yüksek. Bu bir "SOTA" iddiası değildir: protokoller farklı (maskeli vs büyük olasılıkla maskesiz, filtresiz vs 5-core, valid vs test). Karşılaştırılmamalı. I-aşırı etki kuralı gereği burada açıkça işaretlendi.

## 7. Sınırlılıklar

- 3 seed. GA'lar kullanıcı örneklemesini kapsıyor, seed varyansını değil.
- Eksenler bağımsız değil: uzunluk, zaman, boşluk, bağ ve aktif süre birbiriyle ilişkili. Yalnız bir karıştırıcı denetimi yapıldı (boşluk × bağ). Diğerleri betimsel.
- Maskeli değerler CPU çıkarımı. 9 checkpoint'te maskesiz sıra preds ile aynı (2 kullanıcıda ±1, top-10 dışında).
- Popülerlik kademe eşiği (öğe sayısına göre %20/%30/%50) bir tercih. Eşit hedef sayılı beşte bir dilimler (`k_hedefpop_q`) aynı yönü veriyor.
- uni100/pop100 değerleri H01'in negatifleri kullanıcı geçmişini dışlamadan örneklenmiş hâli (H01 kartı).

## 8. Yazılan dosyalar ve yeniden üretim

| dosya | içerik |
|---|---|
| `sonuclar/hata-analizi.md` | bu rapor |
| `sonuclar/hata-analizi-kirilim.csv` | 11 eksen × kova × 8 kol × {NDCG@10, HR@10}: n, seed başına değer, ort, std, GA (672 satır) |
| `sonuclar/hata-analizi-fark.csv` | eşli farklar (maske, uni100, pop100, L200−L50 maskesiz/maskeli), oranlar (420 satır) |
| `sonuclar/hata-analizi-kararlilik.csv` | seed kararlılığı (hit 3/3…0/3, kararsız oranı, kullanıcı NDCG std) |
| `sonuclar/hata-analizi-kullanici.csv` | 6,040 kullanıcı × öznitelik + kol başına seed-ortalaması NDCG (K5 önce/sonra için) |
| `sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py` | geçmiş-maskeli karşı-olgu (yalnız çıkarım) |
| `sonuclar/hata-analizi-betik/hata_kirilim.py` | bütün kırılımlar |
| `sonuclar/hata-analizi-betik/cikti/` | `maskeli_<run>.csv` ×9, `maskeli_ozet.json`, `maskeli_log.txt`, `ozet.json`, `hata_kirilim_stdout.txt` |

```bash
cd deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib
../../../.venv/bin/python sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py --tmp <scratch>   # ~9 checkpoint, CPU
../../../.venv/bin/python -I sonuclar/hata-analizi-betik/hata_kirilim.py                          # ~20 s
```
K5'te kazanan için: `maskeli_yeniden_puanla.py`'deki `RUNLAR` sözlüğüne run eklenir, `hata_kirilim.py`'deki `kollar` sözlüğüne kol eklenir.
