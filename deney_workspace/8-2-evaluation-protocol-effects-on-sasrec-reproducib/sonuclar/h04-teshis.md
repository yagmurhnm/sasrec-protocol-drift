# H04 (GRU4Rec): replikasyon kapısı KIRMIZI (üst uç), teşhis

*2026-10-15 · deney-yürütücü · kart `hipotezler/H04.md` (değiştirilmedi; ön-kayıt kopyasıyla bayt bayt aynı) · beklenti
`kuyruk/h04-gru4rec.beklenti.json` (değiştirilmedi). **Test çağrılmadı, yeniden eğitim yapılmadı, eşik değiştirilmedi.***

Kart kuralı (§Replikasyon kapısı, KIRMIZI üst uç): K11 İNCELE. Bakılacaklar: geçmiş maskesinin açık kalması, mod ve valid/test
karışması. Çözülene kadar test açılmaz. (b), (a) ve (c) yorumlanmaz. Bu belge teşhistir; bulgu kuralları (B-a, B-b, B-c)
hesaplanmadı, merdiven (pop100, uni100, Kang) koşulmadı.

## 0. İçe aktarım ve kapılar

| Adım | Sonuç |
|---|---|
| `sonuclar/h04-sonuc.zip` sha256 | `c43a39af…2234`, verilenle aynı. Zip scratch'te açıldı. |
| Paket ve defter | `colab/h04-paket.zip` sha256 `dcbaf17a…`, orkestrasyon kaydıyla aynı. Paketteki 14 dosyanın 14'ü yereldekiyle bayt bayt aynı, defter (`0570e8a5…`) dahil. |
| Kopyalanan | `runs/`: 3 ön-uçuş (`H04_gru4rec_onucus_s{42,1234}`, `H04ref_SASRec_onucus_s42`) ve 3 tam (`H04_gru4rec_tam_s{42,1234,2020}`). `ckpt/`: aynı 6 run, best ve last. Hepsi `diff -r` ile zip'le aynı. Zip'te `runs_kesik/` yok (kesik oturum olmadı, `devam_sayisi` 0). `BILDIRIM.log`, `logs/`, Colab kapı raporları ve `env/` → `colab/h04-sonuc/`. Kilit dosyası → `sonuclar/requirements-colab-h04.lock`. |
| Mühür | `sonuclar/muhurlu/H04_MUHUR.json`. Birincil best sha256: s42 `1800a386…`, s1234 `15480b44…`, s2020 `c528d4a2…`. |
| `kosum.py durum` | H04'ün 8 run'ı `BİTTİ rc=0 metrics=var`: duman 2, ön-uçuş 3, tam 3. Toplam 135/135. |
| Aşama 2 kapısı, yerelde | GEÇTİ. GRU4Rec 0.0694 / 0.0684. SASRec ref 0.1092 (K5 ORTAM FARKI yok). `epoch_sure_sn` 10.66 / 11.02. Colab raporuyla aynı (yalnız satır sırası farklı). |
| Aşama 3 kapısı, yerelde | **İHLAL**: ort 0.1822 ∉ [0.0601, 0.1718]. Colab raporuyla aynı (`*.colab.md`). |
| Replikasyon kapısı (`sonuclar/replikasyon-h04.md`) | **KIRMIZI**: 0.1822 ± 0.0059 (n=3; s42 0.1758, s1234 0.1833, s2020 0.1875). SARI üst ucu 0.1788 aşıldı. Kapı scratch kökte koşuldu. `sonuclar/replikasyon.md` (SASRec kaydı) sha256'sı önce ve sonra aynı. |
| K11 | Tetiklendi: G − S (full) = 0.1822 − 0.1421 = **+0.0401** > +0.015. GRU4Rec val full 0.1822 > 0.1788. |
| K1 | `split_dogrula.py --protokol P1_LOO` rc=0. Hedef sayıları 982,089 / 6,040 / 6,040. `sizinti_valid` = `sizinti_test` = 0 (3 seed). |
| Bütçe (K7) | H04 kümülatif A100 süresi 0.941 sa (≤ 8.0). |

## 1. Valid kimliği (yerel CPU, izin listeli unpickler, 3/3 seed)

H02 emsali toleransla, üç seed'in üçünde de valid yeniden üretildi.

| seed | RecBole `evaluate` ile `metrics.json` (5 metrik, 4 ondalık) | kullanıcı ort. (6 ondalık) | sırası farklı kullanıcı | maks \|Δsıra\| | top-10 sınırını geçen | örnek NDCG fark toplamı |
|---|---|---|---|---|---|---|
| 42 | 5/5 aynı | 0.175841 = 0.175841 | 5 | 1 | 0 | 0.0 |
| 1234 | 5/5 aynı | 0.183345 = 0.183345 | 3 | 1 | 0 | 0.0 |
| 2020 | 5/5 aynı | 0.187500 = 0.187500 | 5 | 1 | 0 | 0.0 |

±1'lik sıra farklarının hepsi top-10'un dışında, sıra 62 ile 2,411 arasında. Nedeni Colab GPU ile yerel CPU arasındaki float32 farkı. Aynı betik
SASRec `baseline_L50_tam_s*` için de koşuldu: 0 sıra farkı, metrikler aynı.

## 2. Teşhis (kart sırası)

### a. Config: **GEÇTİ**
- K2 (`varyantlar/H04_gru4rec/k2_config_farki.py`, tam koşumların `h04_ayrinti.json`'u ve SASRec `baseline_L50_tam_s42`
  checkpoint Config'i) 3/3 seed'de GEÇTİ. `config_dict` farkı yok (epochs dahil). `final_config` farkı yalnız `model`,
  GRU4Rec.yaml'ın 4 anahtarı ve SASRec.yaml'ın 8 anahtarı. İzin dışı fark 0. GRU4Rec anahtarları 64 / 128 / 1 / 0.3 / CE.
  `param_sayisi` 319,232 (beklenen değer).
- Checkpoint içindeki Config, yerelde kurulan Config ile 34 anahtarın 34'ünde aynı (3 seed).
- Yan yana (checkpoint Config'i, GRU4Rec s42 | SASRec L50 s42):

| anahtar | GRU4Rec | SASRec L50 |
|---|---|---|
| MAX_ITEM_LIST_LENGTH | 50 | 50 |
| eval_args | LS valid_and_test, TO, group_by user, mode valid/test **full** | aynı |
| metrics / topk / valid_metric | [Recall, MRR, NDCG, Hit, Precision] / [10] / NDCG@10 | aynı |
| train_neg_sample_args | `distribution: none` (config_dict'te None → CE, tam softmax) | aynı |
| loss_type | CE | CE |
| train/eval batch, lr, weight_decay | 2048 / 4096, 0.001, 0.0 | aynı |
| epochs / stopping_step / eval_step | 300 / 10 / 1 | aynı |
| filtreler (user/item_inter_num_interval) | [0,inf) | aynı |
| enable_amp, TF32 (matmul, cuDNN) | False, False/False | False, False/False (h03_ayrinti) |
| embedding / hidden | 64 / 128 | hidden_size 64 |
| dropout | dropout_prob 0.3 (yalnız gömme çıkışında) | hidden 0.5, attn 0.5 |
| katman | GRU 1 katman, biassız | 2 katman, 2 baş, inner 256 |

### b. Öğrenme eğrisi: **GEÇTİ** (arıza yok). Seed yayılımının nedeni bulundu.

| run | toplam / en iyi epoch | en iyi | son 10 ort | en iyi − son 10 | ardışık fark sd | koşan maks @20 / @33 / @60 | son epoch kayıp (epoch toplamı) |
|---|---|---|---|---|---|---|---|
| GRU s42 | 61 / 49 | 0.1758 | 0.1730 | 0.0028 | 0.0018 | 0.1585 / 0.1672 / 0.1758 | 2386.4 |
| GRU s1234 | 98 / 86 | 0.1833 | 0.1812 | 0.0021 | 0.0015 | 0.1552 / 0.1663 / 0.1759 | 2348.2 |
| GRU s2020 | 117 / 105 | 0.1875 | 0.1846 | 0.0029 | 0.0018 | 0.1589 / 0.1721 / 0.1801 | 2338.0 |
| SAS L50 s42 | 67 / 55 | 0.1447 | 0.1426 | 0.0021 | 0.0015 | 0.1375 / 0.1393 / 0.1447 | 2655.6 |
| SAS L50 s1234 | 51 / 39 | 0.1424 | 0.1408 | 0.0016 | 0.0018 | 0.1353 / 0.1404 / — | 2661.5 |
| SAS L50 s2020 | 34 / 22 | 0.1393 | 0.1367 | 0.0026 | 0.0021 | 0.1366 / 0.1393 / — | 2675.0 |

- Eğitim kaybı üç seed'de de tekdüze düşüyor. Valid eğrisi düzgün yükseliyor; aşırı uyum yok (son epoch'larda düşüş yok).
  Sıçrama ya da sabit tepe yok. Epoch 0 değerleri 0.021–0.024, A100 ön-uçuş epoch 2 değeri 0.068–0.069 ve yerel duman 0.0223
  aynı yolda.
- En iyi epoch seçiminin iyimserliği (en iyi − son 10 ort) GRU4Rec'te 0.0021–0.0029, SASRec'te 0.0016–0.0026. Benzer ve
  0.040'lık farkı açıklamıyor.
- GRU4Rec daha epoch 20'de 0.155–0.159'da. Bu, SASRec'in herhangi bir epoch'ta ulaştığı en yüksek değerden (0.1447) yüksek.
  Fark uzun eğitimden gelmiyor.
- **Seed yayılımı (0.0059, SASRec 0.0027):** GRU4Rec'in eğrisi erken durdurma tetiklendiğinde hâlâ yükseliyordu (son 20
  epoch eğimi +0.0005…+0.0013 / 10 epoch). Ardışık epoch gürültüsü (sd ≈ 0.0015–0.0018) ve sabır 10 ile durma anı rastgeleleşiyor
  (61 / 98 / 117 epoch). s42 ile s1234 epoch 60'ta aynı yerde (koşan maks 0.1758 / 0.1759). Aralarındaki 0.0075 farkın tamamı
  s42'nin epoch 61'de durmasından geliyor. s2020'nin koşan maksimumu epoch 33–60'ta diğerlerinden ≈0.004–0.005 yukarıda. SASRec
  0.137–0.145 platosuna erken ulaştığı için durma anı sonucu daha az etkiliyor.

### c. Girdi yolu ve sızıntı (öncelikli): **GEÇTİ**, arıza ya da sızıntı bulunmadı

Örnek başına denetim, 6 run (3 GRU4Rec + 3 SASRec L50), her biri 6,040 valid hedefi:

| denetim | GRU4Rec (3 seed) | SASRec L50 (3 seed) |
|---|---|---|
| hedef = ham dosyadaki sondan ikinci öğe = `preds_valid`/`valid_per_sample` hedefi | 6,040/6,040 | 6,040/6,040 |
| **hedef, modele giren dizide (`item_seq[:len]`)** | **0** | **0** |
| hedef, kullanıcının eğitim geçmişinde (tekrar tüketim) | 0 | 0 |
| `item_seq_len` = min(eğitim geçmişi, 50) | 6,040/6,040 | 6,040/6,040 |
| `item_seq[:len]` = eğitim geçmişinin son `len` öğesi (P1 bağ kuralı; test öğesi girdide yok) | 6,040/6,040 | 6,040/6,040 |
| dolgu sağda ve 0 | 6,040/6,040 (len 18–50; 4,205 kullanıcıda len = 50) | aynı |
| nedensellik: 1,835 dolgulu satırda dolguya **hedef** yazıldı → `seq_output` maks \|fark\| | 0.0 | 0.0 |
| `gather_indexes(len−1)` ≡ paketli GRU'nun (yalnız gerçek öğeler) son durumu, maks \|fark\| | 4.8e-6 – 5.7e-6 (float32) | — |
| valid hedefleri 6 run'da birebir aynı (K1) | evet | evet |

- **Kod okuma** (RecBole v1.2.1, `9a6f63d8`). Kurulu `gru4rec.py`, `abstract_recommender.py` ve `sequential_dataset.py`
  GitHub `9a6f63d8` ile sha256 düzeyinde aynı. `trainer.py`'de tek fark, PyPI wheel'de bulunmayan `ALSTrainer` sınıfı; `Trainer`
  aynı. `forward` şu sırayla çalışıyor: gömme, dropout, tek yönlü `nn.GRU(batch_first)`, `dense`, `gather_indexes(len−1)`.
  Hedef ya da gelecek öğe girdiye girmiyor. GRU nedensel olduğu için `len−1`'deki çıktı sağ dolgudan etkilenmiyor (yukarıda
  ampirik olarak 0.0). `full_sort_predict` = `seq_output @ item_embedding.weight.T`. `Trainer._full_sort_batch_eval` öğe 0'ı
  −inf yapıyor, sıralı modelde geçmişi maskelemiyor (`history_index` None). Bu yol iki modelde ortak. Mod iki modelde de valid
  **full** ve maskesiz.
- **Mekanik avantaj hipotezi (h10), desteklenmedi.** ML-1M'de hedef hiçbir zaman geçmişte olmadığından, maskesiz full'de top-10'a
  giren her geçmiş öğesi kesin bir ıskadır. GRU4Rec'in top-10'a **daha az** geçmiş öğesi koyması beklenmişti, ama koymuyor:

| model | full | maskeli | maskeli/full | h10 (top-10'daki ort. geçmiş öğesi) | hedeften yukarıdaki ort. geçmiş öğesi |
|---|---|---|---|---|---|
| GRU4Rec | 0.1822 ± 0.0059 | 0.2232 ± 0.0062 | ×1.225 ± 0.006 | 3.326 ± 0.041 (3.374 / 3.300 / 3.306) | 36.9 |
| SASRec L50 | 0.1421 ± 0.0027 | 0.1875 ± 0.0019 | ×1.320 ± 0.015 | 3.289 ± 0.066 (3.265 / 3.238 / 3.364) | 37.5 |

  Değerler betimseldir: kullanıcı düzeyinde eşli yüzdelik bootstrap, 3-seed kullanıcı ortalaması, B = 10,000, rng 20261014.
  Seed varyansı dahil değil.

| G − S | değer | %95 GA | 9 çapraz seed çifti |
|---|---|---|---|
| full NDCG@10 | +0.0401 | [+0.0354, +0.0448] | +0.0312 … +0.0482 (9/9 > 0) |
| maskeli NDCG@10 | +0.0357 | [+0.0307, +0.0409] | +0.0270 … +0.0428 (9/9 > 0) |
| maske kazancı farkı (G − S) | −0.0044 | [−0.0066, −0.0022] | — |
| h10 | +0.037 | [+0.005, +0.069] | — |
| full HR@10 | +0.0499 | [+0.0423, +0.0576] | — |

  Maskeli fark, full farkın %89'u. Yani "maskeli fark full farktan çok küçük" durumu **gözlenmedi**. h10 iki modelde neredeyse
  aynı; GRU4Rec'inki 0.04 fazla. Full'deki üstünlük, maskesiz değerlendirmenin geçmiş öğeleri yüzünden ortaya çıkmıyor. Maske
  (Kang protokolünün dışlaması) altında da +0.036 kalıyor ve K11'in +0.015 eşiğinin üstünde.
- Geçmiş uzunluğu kovaları (3-seed kullanıcı ortalaması, G − S full / maskeli): ≤50 (n=1,874) +0.059 / +0.048; 51–200
  (n=2,605) +0.040 / +0.037; >200 (n=1,561) +0.018 / +0.020. Fark en çok L=50 kırpmasının devreye girmediği kısa geçmişlerde.
  Uzun dizi kırpması farkı açıklamıyor.
- K10 değişmezi: hiçbir kullanıcıda maskeli sıra > full sıra değil (6 run, 0).

### d. Literatür bağlamı: **İNCELE (açıklayıcı bağlam; kapıyı değiştirmez)**
- **Bant test değerlerinden, ölçüm valid'den.** Kapının çıpaları (0.0671 … 0.1648 ve destek değerleri) TEST değerleri. Bizim
  ölçümümüz VALID. Aynı kurulumda SASRec L50'nin valid − test farkı **+0.0080** (0.1421 → 0.1341 ± 0.0034, test/valid 0.944;
  `leaderboard-test.md`). Kartın kendi ön-kayıtlı test/valid beklentisi [0.92, 0.97]. 0.1822 bu beklentiyle **izdüşürülürse**
  0.168–0.177 çıkar. Bu ölçüm değil, aritmetik; test açılmadı. Bu aralık literatür GRU4Rec maksimumunun (Klenitskiy & Vasilev
  T2, CE, L200: 0.1648; Mamba4Rec 0.1642; Chang vd. 0.1605; LRURec 0.15943) yine üstünde, yaklaşık +0.003 ile +0.012 arası.
  Kapının valid/test uyumsuzluğu KIRMIZI'yı tek başına açıklamıyor.
- **RecBole GRU4Rec + CE bu kurulumda.** Klenitskiy'nin GRU4Rec-CE kurulumuna en yakın varyant: tam softmax CE, önek
  artırımı, son konum. Literatür üst ucu 0.1648 L200 ve test değeri. Bizim kurulumumuz L=50, dropout 0.3 ve ayarsız. Kart
  "varsayılan L=50 koşumun bunları geçmesi beklenmez" demişti. Ölçülen valid değer bu ön-kayıtlı beklentiyi aşıyor. Teşhiste
  bunu açıklayan bir arıza bulunmadı.
- **SASRec'in RecBole varsayılanı bu kurulumda zayıf.** SASRec L50 testi 0.1341. Literatürdeki CE ile eğitilmiş SASRec
  değerleri 0.1675 (Chang), 0.1687 (Mamba4Rec, dropout 0.2, L200), 0.1821 (Klenitskiy SASRec+) ve 0.18293 (LRURec).
  Bizim SASRec testimiz, Klenitskiy'deki **BCE** ile eğitilmiş SASRec değerine (0.1341) eşit. Literatürde G/S oranı 0.737–0.973,
  bizde valid 1.282. K11'in G − S kuralı SASRec kolunun literatür düzeyinde olduğunu varsayıyordu. SASRec varsayılanının dropout
  0.5 (hidden ve attn) ile eğitim kaybında yüksek bir platoda kalması (epoch toplamı ≈2,656–2,675, GRU4Rec ≈2,338–2,386) bu
  zayıflıkla **tutarlı**. Ama iki kayıp dropout altında ölçüldüğü için doğrudan kıyaslanamaz. Bu bir açıklama adayıdır,
  gösterilmiş değildir.
- **Hidasi & Czapp 2023.** Üçüncü taraf gerçeklemelerin resmî GRU4Rec'ten sapabildiğini söylüyor (RecBole ve ML-1M o çalışmada
  yok). Buradaki sapma beklenenden **iyi** yönde. RecBole kolu resmî GRU4Rec değil (BPR-max, oturum-paralel mini-batch ve
  örneklenmiş çıktı yok), CE ile tam softmax kullanan bir RNN. Bu kartın "RecBole GRU4Rec ≠ resmî GRU4Rec" sınırlılığını
  değiştirmiyor.

## 3. Genel okuma

**ARIZA BULUNMADI. Değer, gerçek sonuç adayı; kapı sınıfı KIRMIZI kalıyor.** Kartın üst uç listesindeki üç maddeye bakıldı:

| madde | sonuç |
|---|---|
| Geçmiş maskesinin açık kalması | Maske kapalı: iki modelde de full maskesiz ve h10 ≈ 3.3. |
| Mod | İki modelde de valid full. |
| Valid/test karışması | Yok: hedef girdide 0, test öğesi girdide yok, `sizinti_*` 0, hedefler iki modelde aynı. |

Ölçüm CPU'da bit düzeyine yakın yeniden üretiliyor ve config'te model dışı fark yok. KIRMIZI'yı açıklayan iki aday kaldı. Biri
bandın test değerlerinden kurulmuş olması: valid − test ≈ +0.008 bunun bir kısmını karşılıyor ama tamamını değil. Öteki, SASRec
karşılaştırma kolunun RecBole varsayılanında literatürdeki CE ile eğitilmiş SASRec'ten ≈0.035–0.05 düşük olması: K11'in G − S
kuralını bu tetikliyor. İkisi de **sınanmadı**. Bu belge onları yalnızca "tutarlı" diye kaydediyor.

## 4. Kartın kuralına göre ne yapılabilir

Kart kuralına göre şunlar **yasak**: (b), (a) ve (c) yorumu ve sınıflaması; test açılışı (üst uç: "çözülene kadar test
açılmaz"); eşiği gevşetmek; aynı kartta yeniden ayar. Aşağıdaki seçenekler kullanıcı kararı ister. Hepsi yeni kart (H04b) ve
KULLANICI ONAYI gerektirir; (A) hariç.

- **(A) Kartı olduğu gibi kapat.** H04 KIRMIZI kalır. Makalenin Sınırlılıklar bölümüne kartın tek cümlesi girer ("İkinci model
  kolu … replikasyon kapısını geçemedi (val 0.1822); bu nedenle model sıralaması iddiası kurulmadı"). Değer ve bu teşhis Ek'te
  verilir. Ek GPU yok.
- **(B) Karşılaştırma kolunu düzelt (kart ablasyon planı (i)).** Ayarlı SASRec ve ayarlı GRU4Rec, eşit arama bütçesiyle, valid
  üzerinde. SASRec literatür düzeyine (≈0.17–0.18) çıkarsa K11'in G − S tetiği çözülür. A100 maliyeti var; bütçeden kalan
  ≈16.5 sa'nin (17.4 − 0.94) bir kısmı gerekir.
- **(C) Bağımsız gerçekleme ile çapraz doğrulama (kart ablasyon planı (ii)).** Resmî GRU4Rec ya da başka bir CE-RNN
  gerçeklemesi, aynı P1 bölmesi ve değerlendirme köprüsüyle. Değer RecBole'a özgü mü, ayırır. Köprü işçiliği ve GPU gerekir.
- **(D) Valid'e uygun yeni çıpa ile yeni kapı (H04b).** Sonuç görüldükten sonra yazılacağı için **post-hoc** etiketi taşır ve
  "eşik gevşetme" sayılmaması için gerekçesi bağımsız olmalı. Örneğin valid değeri bildiren bir kaynak ya da önceden sabitlenmiş
  bir valid→test dönüşümü. Şef/kullanıcı kararı; yürütücü önermez.
- **(E) Merdiveni yalnız betimsel Ek olarak hesapla.** GRU4Rec için full, maskeli, pop100 ve uni100 valid değerleri, sınıf ve
  iddia olmadan, "KIRMIZI kapı" etiketiyle. Kart (b), (a) ve (c)'nin yorumlanmasını yasaklıyor; hesaplanmalarına izin verilip
  verilmeyeceği kullanıcı kararı.

## Dosyalar
- Betikler ve çıktılar: `varyantlar/H04_teshis/` (`teshis_puanla.py`, `analiz_teshis.py`, `cikti/puan_*.csv`,
  `cikti/ozet_*.json`, `cikti/teshis_ozet.json`, `cikti/k2_tam_s*.json`).
- Kapılar: `sonuclar/beklenti-h04-gru4rec-asama{2,3}.md` (yerel), `*.colab.md` (Colab), `sonuclar/replikasyon-h04.md`.
- Mühür: `sonuclar/muhurlu/H04_MUHUR.json`.
