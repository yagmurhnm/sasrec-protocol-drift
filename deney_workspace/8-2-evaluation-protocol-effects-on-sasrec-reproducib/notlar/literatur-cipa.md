# Literatür Çıpası (K1.5, çıpa modu): SASRec @ MovieLens-1M, RecBole

*Hazırlayan: literatur-arastirmacisi (çıpa modu) · tarih: 2026-10-07 · tüm URL'lere erişim tarihi 2026-10-07*
*Sayılar ondalık NOKTA ile yazıldı (kod argümanlarıyla aynı biçim). "T" = tablo.*

---

## 0. Katalog çıpasının doğrulama sonucu: DOĞRULANAMADI (büyük olasılıkla yanlış)

Katalogda "NDCG@10 0,350 (RecBole) vs 0,348 (orijinal makale)" yazıyor.

- **Orijinal makale 0.348 BİLDİRMİYOR.** Kang & McAuley (ICDM 2018) T3'te ML-1M için HR@10 = 0.8245,
  NDCG@10 = 0.5905 veriyor. Bu değerler her kullanıcı için 100 adet uniform örneklenmiş negatifle
  ölçülmüş. T5'te max uzunluk taraması var (0.480 ile 0.596 arası). Bu tablolarda 0.348 diye bir değer yok.
- **RecBole'un resmî bir "SASRec ML-1M NDCG@10 = 0.350" sonucu bulunamadı.** RecBole deposunda
  `asset/time_test_result/Sequential_recommendation.md` dosyası ML-1M için yalnız süre ve bellek ölçümü
  veriyor (SASRec 69.37 s/epoch); kalite metriği yok. recbole.io sitesi iki denemede de bağlantıyı
  kesti (ECONNRESET), bu yüzden "hyperparameters/leaderboard" sayfaları açılamadı. Bu kısım doğrulanamadı.
- **Bulunan en yakın sayı başka bir metriğe ait.** Hakemsiz bir GitHub deposunda (jeannineshiu, aşağıda
  G1) RecBole SASRec'in ML-1M tam-sıralama sonucu **HR@10** = 0.3467 / 0.3474 / 0.3581 (3 seed, ortalama
  0.3507) olarak geçiyor. Aynı koşumda NDCG@10 = 0.2029 (seed 42). Kataloğun "0,350"si büyük olasılıkla
  **HR@10 ≈ 0.35 değerinin NDCG@10 diye etiketlenmesi** veya tamamen uydurma. Bu açıklama bir
  **varsayım**, kanıtlanmış değil.
- Hakemli literatürde LOO + tam-sıralama protokolündeki SASRec ML-1M NDCG@10 değerleri **0.08 ile 0.19
  arasında** kalıyor (§2). Örneklenmiş-100 protokolünde değerler 0.40 ile 0.60 arasında. 0.350 bu iki
  bandın hiçbirine düşmüyor.
- **Sonuç:** Katalog hedefi ("0,350 üzeri NDCG@10") tam-sıralamada SASRec için hiçbir kaynakta
  görülmemiş bir seviye, örneklenmiş-100'de ise anlamsız derecede düşük. Bu hedef **kullanılmamalı**.
  Ön-kayıtta hedef §3'teki kaynaklı aralıkla değiştirilmeli.

---

## 1. Rakip: orijinal makale ve resmî kodlar

| Kalem | Değer | Doğrulama |
|---|---|---|
| Makale | Kang, W.-C., McAuley, J. "Self-Attentive Sequential Recommendation". 2018 IEEE ICDM, s. 197–206. DOI 10.1109/ICDM.2018.00035. arXiv:1808.09781 | Crossref + arXiv |
| Resmî kod (TF1, Python 2) | https://github.com/kang205/SASRec. **Pin: `e3738967fddab206d6eeb4fda433e7a7034dd8b1`** (2020-09-29, "Create LICENSE"; master'daki son commit, toplam 7 commit). Algoritmayı değiştiren son commit: `2ebe5cacbec6ac2fc21c730876407586ec49403a` (2020-09-15, maske hatası düzeltmesi) | GitHub API |
| Kabul görmüş uygulama (bizim rakibimiz) | RecBole: https://github.com/RUCAIBox/RecBole. **Tag `v1.2.1` → commit `9a6f63d8d4a5b989fe27955a833f813a6d86041e`** (yayın 2025-02-23). Yerelde kurulu `recbole==1.2.1` ile aynı sürüm | GitHub API (refs/tags + releases) |
| RecBole makalesi | Zhao, W.X. vd. CIKM 2021, s. 4653–4664. DOI 10.1145/3459637.3482016 | Crossref |
| Gerekçe (R1) | Konu kartı rakibi "RecBole implementasyonu" diye tanımlıyor. Resmî TF kodu TF1/Py2 gerektirdiği için Colab T4'te pratik değil. RecBole, SASRec'in yaygın kullanılan ve kabul görmüş uygulaması | — |

**RecBole ile orijinal SASRec arasındaki yapısal farklar (R3 protokol eşleme belgesine girecek):**

| Boyut | Orijinal (Kang & McAuley 2018 + resmî kod) | RecBole v1.2.1 varsayılanı |
|---|---|---|
| Kayıp | BCE, her zaman adımında 1 rastgele negatif (makale §III) | `loss_type: 'CE'`, tüm katalog üzerinde softmax (`SASRec.yaml`) |
| Eğitim örneği | Diziden diziye (her pozisyon hedef) | Önek çoğaltma (prefix augmentation): her önek → bir sonraki öğe (`sequential_dataset.py::data_augmentation`); kayıp yalnız son pozisyonda (`gather_indexes`) |
| d (gizli boyut) | 50 | `hidden_size: 64`, `inner_size: 256` |
| Blok / başlık | 2 blok, 1 başlık (resmî kod `num_heads=1`) | `n_layers: 2`, `n_heads: 2` |
| Dropout | ML-1M için 0.2 (README: `--maxlen=200 --dropout_rate=0.2`; resmî kod varsayılanı 0.5) | `hidden_dropout_prob: 0.5`, `attn_dropout_prob: 0.5` |
| Max uzunluk | ML-1M için 200 | `MAX_ITEM_LIST_LENGTH: 50` (`dataset/sample.yaml`) |
| Aktivasyon | ReLU (FFN) | `hidden_act: 'gelu'` |
| lr / batch | 0.001 / 128 | `learning_rate: 0.001` / `train_batch_size: 2048` |
| Epoch / seçim | 201 epoch; her 20 epoch'ta val/test loglanır; **en iyi model seçimi yok** (main.py) | `epochs: 300`, `stopping_step: 10`, `valid_metric: MRR@10` (overall.yaml), en iyi checkpoint test için yüklenir |
| Değerlendirme | 100 uniform negatif; aday kümesi yalnız eğitim öğelerini dışlar (`rated = set(train[u])`), test öğesi + 100 negatif sıralanır | `mode: full` (tüm katalog); sıralı modelde geçmiş öğeler **maskelenmez** (history_index = None) |
| Bölme | Son öğe test, sondan bir önceki val (LOO) | `split: {'LS': 'valid_and_test'}`, `order: TO` (`quick_start_config/sequential.yaml`) |

---

## 2. Literatür değerleri tablosu (SASRec, ML-1M)

Kısaltmalar: LOO = leave-one-out (son öğe test, sondan bir önceki val). Full = tüm katalogda sıralama.
uni100 / pop100 = 100 negatif, uniform veya popülerliğe göre örneklenmiş. 5-core = 5'ten az etkileşimi
olan kullanıcı/öğeler atılır. "BERT4Rec-ön-işl." = BERT4Rec deposundaki hazır ML-1M (6,040 kullanıcı,
3,416 öğe, 999,611 etkileşim).

### 2a. Tam-sıralama (full ranking), LOO (bizim ana protokolümüz)

| # | Kaynak (tablo) | Uygulama | Kayıp | max_len | Filtre | NDCG@10 | HR@10 | Seed/std |
|---|---|---|---|---|---|---|---|---|
| F1 | Qiu vd. 2022, DuoRec (WSDM), **T2** | RecBole tabanlı kod (repo README: "This repo is based on RecBole") | baseline için açık değil | 50 | 5-core | **0.0910** | 0.1904 | SASRec için std yok. Aynı tabloda DuoRec NDCG@10 ±0.0032 |
| F2 | Fan vd. 2021, LightSANs (SIGIR), **T2** | RecBole ("based on ... RecBole") | CE (makalede, LightSANs için) | belirtilmemiş | 836,478 etkileşim, 3,629 öğe (T1). ML-1M'de rating≥3 sayısıyla aynı, **türetilmiş çıkarım** | **0.1121** | 0.2211 | yok |
| F3 | Petrov & Macdonald 2022 (RecSys), **T5(a)** | resmî TF kodunun uyarlaması | BCE | 50 (d=50, 2 blok) | BERT4Rec-ön-işl. | **0.1078** | 0.1993 | belirtilmemiş |
| F4 | Klenitskiy & Vasilev 2023 (RecSys), metin §4 | pmixer PyTorch | BCE, 1 negatif | **50** | BERT4Rec-ön-işl. | **0.1135** | — | "5 seed ortalaması" (kapsamı belirsiz) |
| F5 | Klenitskiy & Vasilev 2023, **T2** | pmixer PyTorch | BCE, 1 negatif | 200 | BERT4Rec-ön-işl. | 0.1341 | 0.2500 | aynı |
| F6 | Petrov & Macdonald 2023, gSASRec (RecSys), **T3** | kendi kodu | BCE, 1 negatif | 200 | BERT4Rec-ön-işl. | 0.131 | 0.247 (R@10) | Bonferroni anlamlılık testi |
| F7 | gSASRec, **T3** | kendi kodu | **Softmax/CE (tam katalog)**, "SASRec-Softmax" | 200 | BERT4Rec-ön-işl. | **0.169** | 0.293 | aynı |
| F8 | gSASRec, **T3** | kendi kodu | gBCE, 256 negatif, t=0.75 | 200 | BERT4Rec-ön-işl. | 0.176 | 0.300 | aynı |
| F9 | Klenitskiy & Vasilev 2023, **T2** ("SASRec+") | pmixer PyTorch | **CE (tam katalog)** | 200 (d=64, 2 blok, 1 başlık, bs 128, lr 1e-3, patience 10) | BERT4Rec-ön-işl. | **0.1821** | 0.3152 | 5 seed (?) |
| F10 | Klenitskiy & Vasilev 2023, **T2** ("SASRec+ 3000") | pmixer | örneklenmiş CE, 3000 negatif | 200 | BERT4Rec-ön-işl. | 0.1857 | 0.3159 | — |
| F11 | Liu vd. 2024, Mamba4Rec (arXiv), **T1** | **RecBole** ("We follow RecBole") | CE | **200**, d=64, dropout **0.2**, 2 katman, bs 2048 | 5-core (6,040 / 3,416 / 999,611) | **0.1687** | 0.2977 | yok |
| G1 | jeannineshiu/sequential-rec-from-sasrec-to-tiger (**hakemsiz GitHub**) | RecBole, dropout 0.2 | README "BCE" diyor; RecBole'da BCE seçeneği yok (yalnız BPR/CE), **tutarsız** | belirtilmemiş | 5-core | 0.2029 (seed 42) | 0.3467; 3 seed ort. **0.3507** | HR RSD ~%1.8 |
| X1 | Klenitskiy & Vasilev 2023, **T3** (literatürden kopyalanmış SASRec NDCG@10) | — | — | — | — | Petrov 0.1078; Du vd. (CBiT) 0.0918; Fan vd. (LightSANs) 0.1121; Qiu vd. (DuoRec) 0.0910 | — | ikincil kaynak |

Çapraz kontrol: F2 için birincil kaynak (LightSANs T2) SASRec NDCG@10 = 11.21 (%) veriyor ve
Klenitskiy T3 ile aynı. LightSANs'ın kendi değeri ise birincil kaynakta 11.45, Klenitskiy T3'te 0.1151.
Bu küçük bir tutarsızlık; rakibimiz için önemi yok.

### 2b. Örneklenmiş-negatif değerlendirme, LOO (protokol ablasyonu için)

| # | Kaynak (tablo) | Örnekleme | Kayıp / max_len | NDCG@10 | HR@10 | Not |
|---|---|---|---|---|---|---|
| S1 | Kang & McAuley 2018, **T3** | **uni100**, kullanıcının eğitim öğeleri hariç | BCE / 200, dropout 0.2 | **0.5905** | **0.8245** | std yok |
| S2 | Kang & McAuley 2018, **T5** | uni100 | BCE / n ∈ {10, 50, 100, 200, 300, 400, 500, 600} | 0.480, **0.557 (n=50)**, 0.571, 0.587 (n=200), 0.593, 0.594, 0.596, 0.595 | — | T3'teki 0.5905 ile T5'teki 0.587 farklı koşumlar |
| S3 | Petrov & Macdonald 2022, **T5(a)** | **pop100** (BERT4Rec protokolü) | BCE / 50 | 0.4033 | 0.6370 (R@10) | aynı modelin full sonucu F3 |
| S4 | Dallmann vd. 2021, **T3** | uni100 / pop100 / full | BPR / belirtilmemiş | — | uni100 **0.798**, pop100 **0.656**, full **0.185** | örneklemeli koşumlar 20 kez tekrarlanmış |
| G1s | jeannineshiu (hakemsiz) | 1+100 (sabitlenmiş negatifler) | RecBole, dropout 0.5 (varsayılan) / 0.2 | 0.5702 / 0.6389 | 0.7768 / 0.8240 | gri literatür |

**Uyarı (protokolü belirsiz kaynak):** Betello vd. 2024 (arXiv:2408.03873, T2–T3) LOO kullandığını ve
"tam sıralama" yaptığını söylüyor, fakat ML-1M SASRec için NDCG@10 = 0.5063 ve Recall@10 = 0.7614
veriyor. Aynı makalede RecBole SASRec için de NDCG@10 ≈ 0.51 var. Bu değerler §2a'daki tam-sıralama
bandının 3–5 katı. Metinde "negatifler örneklenir" ifadesi geçtiği için değerlendirme büyük olasılıkla
örneklenmiş. Bu kaynak **çıpa olarak KULLANILMAZ**. Yalnız "protokol yazımı belirsizliği" örneği
olarak anılabilir.

---

## 3. REPLİKASYON KAPISI ÖNERİSİ

### 3.1 Ana kapı: RecBole v1.2.1 SASRec varsayılanları + LOO + full ranking

**Literatürde birebir eşleşme yok.** RecBole v1.2.1 varsayılanlarıyla (CE, max_len 50, dropout 0.5,
d=64, 2 başlık) ML-1M için LOO+full sonucu yayımlamış bir hakemli kaynak bulunamadı. Kapı bu yüzden iki
uçla tanımlanıyor:

- **Alt uç = 0.0910** (F1, DuoRec T2). RecBole tabanlı kod, max_len 50, 5-core, full. Bizim kurulumumuza
  en yakın RecBole-ailesi değeri. Bunu F3 = 0.1078, F4 = 0.1135 ve F2 = 0.1121 destekliyor; bunların
  hepsi max_len 50 civarındaki full-ranking sonuçları.
- **Üst uç = 0.1687** (F11, Mamba4Rec T1). RecBole, CE, full, LOO, fakat max_len **200** ve dropout
  **0.2**. Literatüre göre bu iki ayar bizim varsayılanlarımızdan (50 ve 0.5) daha iyi sonuç vermeli
  (§5b). Bu yüzden varsayılan koşumun bu değeri geçmesi beklenmez. Tam katalog CE kullanan bağımsız
  F7 = 0.169 de aynı noktayı doğruluyor.

```bash
python .claude/skills/konudan-makale/scripts/replikasyon_kapisi.py --kok deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib \
  --metrik ndcg@10 --yon max \
  --lit 0.0910 --lit-ust 0.1687 --tolerans 0.007 \
  --kaynak "Alt: Qiu vd. WSDM 2022 (DuoRec) T2, RecBole-tabanli, ML-1M 5-core, LOO, full, max_len 50, SASRec NDCG@10=0.0910; Ust: Liu vd. arXiv:2403.03900 (Mamba4Rec) T1, RecBole, CE, LOO, full, max_len 200, dropout 0.2, SASRec NDCG@10=0.1687; destek: Petrov&Macdonald RecSys22 T5a 0.1078, Klenitskiy&Vasilev RecSys23 s.4 0.1135 (len50) / T2 0.1821 (CE, len200), Petrov&Macdonald RecSys23 T3 0.169 (Softmax, len200)"
```

- Kabul (YEŞİL) aralığı: [0.084, 0.1757]. SARI: [0.077, 0.1827]. Bunun dışı KIRMIZI.
- **Tolerans gerekçesi (0.007):** ML-1M SASRec ailesi için NDCG@10 std'si bildiren tek hakemli kaynak
  DuoRec T2 (aynı veri, aynı protokol, RecBole tabanlı): ±0.0032. Bunun ~2 katı 0.0064 ≈ **0.007**
  (deney-sozlesmesi R4: "std'nin ~2 katı"). Gri literatürdeki seed oynaklığı (G1, HR@10'da 0.3467 ile
  0.3581 arası, NDCG ölçeğinde ~±0.004) bu değerle tutarlı.
- **SARI üst sınırının (0.1827) anlamı:** Değer, max_len 200 + tam katalog CE ile bildirilen en yüksek
  SASRec+ sonucuyla (0.1821, F9) neredeyse aynı. Varsayılan ayarlarla (len 50, dropout 0.5) bunun
  üzerine çıkılırsa sızıntı ya da protokol hatası düşünülmeli. İlk bakılacak yerler: geçmiş maskeleme,
  val/test karışması, uni100 modunun yanlışlıkla açık olması.
- **Dar alternatif (bilgi amaçlı):** Kapıyı yalnız max_len 50 değerleriyle kurmak
  (`--lit 0.0910 --lit-ust 0.1135`) sakıncalı. Bu değerler BCE ile ya da eski RecBole sürümleriyle elde
  edilmiş. RecBole'un CE varsayılanı literatüre göre ~%30 daha iyi sonuç verebilir (§5d), bu da yanlış
  bir "KIRMIZI, belirgin iyi" kararına yol açar. Önerilen geniş aralık bu heterojenliği bilinçli olarak
  kapsıyor. Makalede "protokol heterojenliği nedeniyle aralık kapısı" diye açıklanmalı.
- **Ön-işleme ön koşulu (K2 ile):** Kapı 5-core ML-1M varsayıyor (6,040 / 3,416 / 999,611; F11 ve
  Klenitskiy T1 ile aynı). RecBole'un varsayılan `sample.yaml` dosyası filtre uygulamıyor
  (`[0,inf)`), F2 gibi rating≥3 filtresi kullanılırsa veri farklı olur. `data_manifest.md`'deki
  sayılar yukarıdakilerle karşılaştırılmalı.

### 3.2 İkincil çıpa: örneklenmiş-100 protokolü (ablasyonda kullanılacak)

RecBole'da `eval_args.mode: uni100`. Orijinal protokol uni100.

```bash
# Varsayılan max_len 50 ile koşulan uni100 ablasyonu için (S2: orijinal T5, n=50 → 0.557; S1: T3, n=200 → 0.5905)
--metrik ndcg@10 --yon max --lit 0.557 --lit-ust 0.5905 --tolerans 0.02 \
--kaynak "Kang&McAuley ICDM 2018, T5 (n=50: 0.557) ve T3 (n=200: 0.5905), ML-1M, LOO, uni100 (kullanicinin egitim ogeleri haric), BCE"
```

- **Tolerans gerekçesi (0.02):** Orijinal makale std bildirmiyor. T3 (0.5905) ile T5'teki n=200 sonucu
  (0.587) arasındaki fark tekrar koşum oynaklığı için tek ipucu (~0.004). Ancak RecBole ile orijinal
  arasında kayıp (CE ya da BCE), eğitim örneği ve negatif dışlama farkları var. Gri literatürde RecBole
  uni100 sonucu dropout ayarına göre 0.5702 ile 0.6389 arasında oynuyor (G1s). 0.02 bu yüzden
  **zayıf gerekçeli** bir değer. Bu kapı **bilgi amaçlıdır**, manipülasyon fazını açıp kapatmaz.
  RecBole uni100 ile pop100 karıştırılmamalı. pop100 için çıpa S3 (0.4033, max_len 50, BCE,
  Petrov T5a).

---

## 4. Değerlendirme protokolü ayrıntıları

### 4.1 RecBole v1.2.1 SASRec varsayılanları (tag'li dosyalardan, `raw.githubusercontent.com/RUCAIBox/RecBole/v1.2.1/...`)

- `recbole/properties/model/SASRec.yaml`: n_layers 2, n_heads 2, hidden_size 64, inner_size 256,
  hidden_dropout_prob 0.5, attn_dropout_prob 0.5, hidden_act gelu, layer_norm_eps 1e-12,
  initializer_range 0.02, loss_type CE.
- `recbole/properties/overall.yaml`: seed 2020, reproducibility True, epochs 300, train_batch_size 2048,
  learner adam, learning_rate 0.001, `train_neg_sample_args` {uniform, sample_num 1}, eval_step 1,
  stopping_step 10, weight_decay 0.0, metrics [Recall, MRR, NDCG, Hit, Precision], topk [10],
  **valid_metric MRR@10**, eval_batch_size 4096. Genel eval_args varsayılanı RS [0.8, 0.1, 0.1] / RO /
  full.
- `recbole/properties/quick_start_config/sequential.yaml` (sıralı modellerde yukarıdakini ezer):
  `split: {'LS': 'valid_and_test'}`, `order: TO`, `mode: full`, `repeatable: True`.
- `recbole/properties/dataset/sample.yaml`: MAX_ITEM_LIST_LENGTH 50, `load_col: inter: [user_id, item_id]`
  (**timestamp yüklenmiyor**), user/item_inter_num_interval "[0,inf)" (filtre yok), threshold ~,
  rm_dup_inter ~.
- ML-1M atomik dosyası: `https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/MovieLens/ml-1m.zip`
  (`url.yaml`).
- RecBole'un kendi süre benchmark'ındaki ML-1M ayarları (`asset/time_test_result/Sequential_recommendation.md`):
  `val_interval: rating: '[3,inf)'`, user/item `[10,inf)`, MAX_ITEM_LIST_LENGTH 50, valid_metric
  NDCG@10, train_batch_size 4096, epochs 500. Bu ayarlar kalite benchmark'ı değil, karşılaştırmada
  bilinmesi için yazıldı.

**Bizim ana protokol için önerilen açık ayarlar:** `valid_metric: NDCG@10` (varsayılan MRR@10 ana
metrikle uyumsuz), `train_neg_sample_args: ~` (CE için zorunlu, §6-1),
`load_col: inter: [user_id, item_id, rating, timestamp]` (TO sıralaması için zaman gerekli), filtre
5-core (`user_inter_num_interval: "[5,inf)"`, `item_inter_num_interval: "[5,inf)"`). Filtre kararı
K2'de verilir ve yazılır.

### 4.2 Orijinal SASRec (Kang & McAuley 2018, §IV; README; main.py)

- Ön-işleme: rating ya da yorum varlığı örtük geri bildirim sayılır. 5'ten az eylemi olan kullanıcı
  ve öğeler atılır. ML-1M istatistikleri (T2): 6,040 kullanıcı, 3,416 öğe, kullanıcı başına ortalama
  163.5 eylem, toplam 1.0M eylem.
- Bölme: en son eylem test, sondan bir önceki val, geri kalanı eğitim.
- Değerlendirme: kullanıcı başına 100 rastgele negatif. Kod uniform örnekliyor ve kullanıcının eğitim
  öğelerini dışlıyor (`util.py`). ML-1M'de 6,040 < 10,000 olduğu için tüm kullanıcılar değerlendirilir.
  Sıra `argsort().argsort()` ile hesaplanır.
- Hiperparametreler: d = 50, 2 blok, ML-1M için dropout 0.2 ve n = 200, lr 0.001, batch 128, Adam.
  BCE kaybı, her pozisyonda 1 negatif. Resmî kod varsayılanları: maxlen 50, hidden 50, blocks 2,
  heads 1, dropout 0.5, epochs 201, l2_emb 0.

---

## 5. Manipülasyonlar için literatürde bildirilen etki büyüklükleri

| Manipülasyon | Bildirilen etki (kaynak) | Beklenen yön (bizde) | "Görülmemiş kadar iyi / İNCELE" eşiği |
|---|---|---|---|
| **(a) Tam-sıralama ile örneklenmiş-100 karşılaştırması** | Aynı model ve aynı kod: Petrov T5a, NDCG@10 pop100 0.4033 / full 0.1078 → **×3.7**. Orijinal uni100 0.5905 / full BCE len200 0.1341 (F5) → ~×4.4 (farklı kodlar). Dallmann T3 HR@10: SASRec uni100 0.798, pop100 0.656, full 0.185. Dört modelin sırası (GRU, NARM, SASRec, BERT4Rec) üç protokolde birbirinden farklı: full'de GRU (0.224) en iyi, uni100'de SASRec (0.798) en iyi. Krichene & Rendle 2020: örneklenmiş metrikler tam metriklerle tutarsız, "A > B" ilişkisi beklenen değerde bile korunmuyor. Petrov 2022: Steam'de RecBole BERT4Rec örneklenmiş Recall@10'a göre MF-BPR'den %33 kötü, full Recall@10'a göre %86 iyi | uni100 NDCG@10 değeri full değerinin birkaç katı olmalı | Oran (uni100/full) için hakemli bir eşik yok. **Türetilmiş öneri:** oran ×3 ile ×6 arasında beklenir; ×2'nin altı ya da ×8'in üstü İNCELE (yanlış mod, maskeleme hatası) |
| **(b) Max dizi uzunluğu (50 ile 200 karşılaştırması)** | Full, BCE: 0.1135 → 0.1341, **+0.021 (%18)** (Klenitskiy §4 ve T2). uni100: 0.557 → 0.587, **+0.030 (%5.4)**; n = 500'de 0.596 ile tavan (Kang T5). CE'de len 50 ile 200'ü doğrudan karşılaştıran bir sonuç **bulunamadı** | len 200 daha iyi; T4'te bellek ve süre artar (Kang T5: 101 s → 341 s/epoch) | Full ranking'de yalnız uzunluk değişikliğinden **> +0.035** NDCG@10 kazancı (bildirilen en büyük +0.021'in ~1.7 katı) → İNCELE |
| **(c) LOO ile global zamansal bölme karşılaştırması** | Gusak vd. 2025 (Time to Split) T6: 8 veri setinde model sıralamalarının Kendall τ değeri LOO ile GTS-successive arasında **0.71**, GTS-random ile GTS-successive arasında 0.91. ML-1M'de GTS yalnız kullanıcıların %20'sini test eder (T3). Meng vd. 2020: bölme stratejisi sistem sıralamasını belirgin biçimde değiştirebilir. Ji vd. 2023: global zaman çizgisine uyulmaması sızıntıya yol açar, etkisi öngörülemez. **SASRec ML-1M için LOO ile GTS arasındaki mutlak NDCG@10 farkı hakemli kaynakta bulunamadı** | Yön belirsiz. Çift yönlü ve keşifsel olarak ön-kayda alınmalı | Literatür çıpası yok. GTS sonucunun LOO'dan **> +0.03** yüksek çıkması (sızıntı gidince beklenmeyen bir yön) → İNCELE (türetilmiş, kaynaksız eşik) |
| **(d) Kayıp: CE ile negatif örneklemeli kayıp karşılaştırması** | BCE → tam katalog CE: 0.1341 → 0.1821, **+0.048 (%36)** (Klenitskiy T2, len 200). BCE → Softmax: 0.131 → 0.169, **+0.038 (%29)**. BCE → gBCE(256 neg.): 0.131 → 0.176 (**+%34**) (gSASRec T3). 3000 negatifle örneklenmiş CE: 0.1857 | **RecBole varsayılanı zaten CE.** RecBole'da BCE seçeneği yok (`loss_type` ∈ {BPR, CE}). Manipülasyon "CE → BPR, 1 negatif" olur ve beklenen yön **düşüş** (~−0.03 ile −0.05). Ters yönde "iyileştirme" tasarlanacaksa CE'den sonra kolay kazanç kalmamış olabilir | Negatif örneklemeden CE'ye geçişte **> +0.07** kazanç (en büyük +0.048'in ~1.5 katı) → İNCELE. BPR'nin CE'yi geçmesi literatürle çelişir → İNCELE |
| **(e) Diğer kolay kazançlar** | Dropout 0.5 → 0.2: yalnız gri literatür (G1s, RecBole uni100 NDCG@10 0.5702 → 0.6389, +0.069). Kang ve Mamba4Rec ML-1M için 0.2 kullanıyor. Daha uzun eğitim: Petrov 2022'de BERT4Rec'in bildirilen sonuca ulaşması için 30 kata kadar daha uzun eğitim gerekmiş. RecBole'un `stopping_step: 10` ayarı erken durdurabilir. Gizli boyutu büyütme: Betello 2024 (protokolü belirsiz), 256+ boyutta SASRec önde. gBCE ile negatif sayısını artırma: gSASRec | dropout 0.2 ve daha uzun sabır büyük olasılıkla pozitif | Hakemli eşik yok. Tek hiperparametre değişikliğinden full ranking'de > +0.03 kazanç → İNCELE (türetilmiş) |

**Hedef tavanı önerisi (`beklenti.json` için):** Hakemli literatürde ML-1M, LOO, full ranking için
SASRec ailesinin en yüksek değeri 0.1857 (SASRec+ 3000, F10). Başka mimariler biraz daha yüksek:
HSTU-large 0.1893 (Zhai vd. 2024, T4; protokol ayrıntısı bu çalışmada doğrulanmadı), Mamba4Rec 0.1822,
DuoRec 0.1680. Önerilen kural: **SASRec varyantı NDCG@10 > 0.20 (full, LOO) → tavan ihlali, İNCELE.**
G1'deki 0.2029 hakemsiz ve tekil bir sonuç olduğu için bu kuralı değiştirmez, ama eşiğin dar olduğu
not edilmeli.

---

## 6. Bilinen tuzaklar (RecBole + ML-1M)

1. **CE ve negatif örnekleme çakışması:** RecBole v1.2.1'in `configurator.py` dosyası, sıralı modelde
   `loss_type == 'CE'` iken `train_neg_sample_args` None değilse `ValueError` fırlatıyor.
   `overall.yaml` bu değeri {uniform, 1} olarak dolduruyor, bu yüzden config'e açıkça
   `train_neg_sample_args: ~` yazılmalı. BPR varyantında ise bu değer geri verilmeli.
2. **Geçmiş öğeler maskelenmiyor:** Sıralı modellerde `FullSortEvalDataLoader` history_index'i None
   döndürüyor (`general_dataloader.py`). Sonuç olarak test sıralamasında kullanıcının daha önce
   etkileşimde bulunduğu öğeler de aday kalıyor. ML-1M'de tekrar izleme yok, bu yüzden maskeleme
   eklemek metriği yükseltir. Orijinal kod ise negatif adaylardan eğitim öğelerini dışlıyor.
   Ablasyonda bu fark **ayrı bir değişken** olarak tutulmalı.
3. **Padding öğesi 0:** `scores[:, 0] = -inf` (trainer `_full_sort_batch_eval`) ve `padding_idx=0`.
   Özel bir metrik köprüsü yazılırsa 0 numaralı öğe aday kümesinden çıkarılmalı. Konum gömmesinin boyutu
   `MAX_ITEM_LIST_LENGTH` olduğu için max_len değiştirmek parametre sayısını da değiştirir.
4. **Timestamp ve sıralama:** `sample.yaml` timestamp yüklemiyor, oysa `order: TO` zamana göre sıralama
   gerektiriyor. `load_col` mutlaka timestamp içermeli. ML-1M'de aynı saniyeye düşen çok sayıda rating
   var ve rating zamanı izleme zamanı değil (Fan vd. 2024, TOIS). Aynı zaman damgalı öğelerin sırası
   belirsiz, bu da LOO'daki "son öğe"yi etkileyebilir. Sıralamanın kararlı olup olmadığı K2'de
   kontrol edilmeli. Bu nokta **literatürde sayısal olarak bulunamadı**, bir hipotez.
5. **LOO'da zamansal sızıntı:** LOO'da bir kullanıcının test öğesi, başka kullanıcıların eğitim
   etkileşimlerinden daha eski olabilir. Böylece model "gelecekten" öğrenir (Ji vd. 2023; Gusak vd.
   2025: ML-1M LOO test seti günlerin %94.5'ini kapsıyor). Zamansal bölme ablasyonunun gerekçesi bu.
6. **valid_metric uyumsuzluğu:** Varsayılan MRR@10. Erken durdurma ve en iyi checkpoint seçimi ana
   metrik olan NDCG@10'a göre yapılmalı.
7. **Örnekleme modu karışıklığı:** Orijinal SASRec uni100 kullanıyor. BERT4Rec ve Petrov 2022 pop100
   kullanıyor. RecBole'da ikisi de var (`uni100` / `pop100`). Tablolarda hangisinin kullanıldığı mutlaka
   yazılmalı. Ayrıca RecBole'un negatif örneklemesi kullanıcı geçmişini orijinal kodla birebir aynı
   şekilde dışlamayabilir. Bu nokta **doğrulanmadı** (`_neg_sampling` kodu incelenmedi).
8. **Eşitlik (tie) yönetimi:** Orijinal kodda sıra `argsort().argsort()[0]` ile hesaplanıyor. Eşit
   skorlarda sonuç dizin sırasına bağlı. RecBole'da `torch.topk` kullanılıyor. Float skorlarda eşitlik
   nadirdir, ama -inf maskeleri ve fp16/AMP kullanımı eşitlik yaratabilir. `enable_amp: False`
   korunmalı.
9. **Sürüm sapması:** RecBole issue #1196'da aynı config ile v0.2.1'de NDCG@10 = 0.8164, v1.0.1'de
   0.1279 bildirilmiş (özel veri, yanıt yok). Sürüm pinlenmeli (v1.2.1 = `9a6f63d`). Eski
   RecBole-tabanlı makalelerin değerleri (F1, F2) farklı sürümlerden geliyor.
10. **Önek çoğaltma ile seq2seq farkı:** RecBole her öneki ayrı bir örnek olarak eğitiyor. Epoch başına
    örnek sayısı ve süre orijinalden çok farklı. "Epoch" eşleşmesi (R3) bu yüzden birebir yapılamaz,
    farkın nedeni yazılmalı.
11. **Orijinal kodda model seçimi yok:** Resmî TF kodu 20 epoch'ta bir test sonucunu logluyor ve en iyi
    val modelini seçmiyor. Literatürdeki orijinal değerlerin seçim yanlılığı içerip içermediği belirsiz.
12. **ML-1M'nin kendisi:** Fan vd. 2024 (TOIS), ML-1M etkileşimlerinin platformun öneri algoritması ve
    erken dönem davranışlarla şekillendiğini ve dizi sırasının karıştırılmasının sıralı modelleri
    etkilediğini gösteriyor. Makalenin "Sınırlılıklar" bölümünde anılmalı.

---

## 7. Türkçe terim önerileri

tam-sıralama değerlendirmesi (full ranking evaluation) · örneklenmiş metrik (sampled metric) ·
birini-dışarıda-bırak bölmesi (leave-one-out split) · global zamansal bölme (global temporal split) ·
çapraz entropi kaybı (cross-entropy loss) · ikili çapraz entropi (binary cross-entropy, BCE) ·
negatif örnekleme (negative sampling) · aşırı güven (overconfidence) · önek çoğaltma (prefix
augmentation) · tekrarlanabilirlik (reproducibility) / yeniden üretilebilirlik (replicability) ·
zamansal sızıntı (temporal leakage).

---

## 8. Kaynak listesi (URL, erişim tarihi 2026-10-07)

- Kang & McAuley 2018: https://arxiv.org/abs/1808.09781 ; https://ar5iv.labs.arxiv.org/html/1808.09781 (T2, T3, T5) ; DOI https://doi.org/10.1109/ICDM.2018.00035 (Crossref) — 2026-10-07
- Resmî kod: https://github.com/kang205/SASRec ; https://api.github.com/repos/kang205/SASRec/commits ; util.py ve main.py @ e3738967 — 2026-10-07
- RecBole v1.2.1: https://github.com/RUCAIBox/RecBole/releases/tag/v1.2.1 ; https://api.github.com/repos/RUCAIBox/RecBole/git/refs/tags/v1.2.1 ; https://raw.githubusercontent.com/RUCAIBox/RecBole/v1.2.1/recbole/properties/model/SASRec.yaml ; .../properties/overall.yaml ; .../properties/quick_start_config/sequential.yaml ; .../properties/dataset/sample.yaml ; .../properties/dataset/url.yaml ; .../config/configurator.py ; .../data/dataset/sequential_dataset.py ; .../data/dataloader/general_dataloader.py ; .../trainer/trainer.py ; .../model/sequential_recommender/sasrec.py — 2026-10-07
- RecBole süre benchmark'ı: https://github.com/RUCAIBox/RecBole/blob/master/asset/time_test_result/Sequential_recommendation.md — 2026-10-07
- RecBole issue'ları: https://github.com/RUCAIBox/RecBole/issues/1196 ; https://github.com/RUCAIBox/RecBole/issues/1289 — 2026-10-07
- Zhao vd. 2021 (RecBole): https://arxiv.org/abs/2011.01731 ; DOI 10.1145/3459637.3482016 (Crossref) — 2026-10-07
- Petrov & Macdonald 2022: https://arxiv.org/html/2207.07483 (T5a) ; DOI 10.1145/3523227.3548487 — 2026-10-07
- Klenitskiy & Vasilev 2023: https://arxiv.org/html/2309.07602 (T1, T2, T3, §4) ; DOI 10.1145/3604915.3610644 — 2026-10-07
- Petrov & Macdonald 2023 (gSASRec): https://arxiv.org/html/2308.07192 (T3) ; DOI 10.1145/3604915.3608783 — 2026-10-07
- Krichene & Rendle 2020: DOI 10.1145/3394486.3403226 (Crossref) ; https://www.ijcai.org/proceedings/2021/651 (genişletilmiş özet) — 2026-10-07
- Dallmann vd. 2021: https://arxiv.org/abs/2107.13045 ; https://ar5iv.labs.arxiv.org/html/2107.13045 (T3) ; DOI 10.1145/3460231.3475943 — 2026-10-07
- Ji vd. 2023: https://arxiv.org/abs/2010.11060 ; DOI 10.1145/3569930 — 2026-10-07
- Meng vd. 2020: https://arxiv.org/abs/2007.13237 ; DOI 10.1145/3383313.3418479 — 2026-10-07
- Gusak vd. 2025: https://arxiv.org/html/2507.16289v1 (T3, T6) ; DOI 10.1145/3705328.3748164 — 2026-10-07
- Fan vd. 2024 (TOIS): https://arxiv.org/abs/2307.09985 ; DOI 10.1145/3675163 — 2026-10-07
- Sun vd. 2019 (BERT4Rec): DOI 10.1145/3357384.3357895 (Crossref) — 2026-10-07
- Qiu vd. 2022 (DuoRec): https://ar5iv.labs.arxiv.org/html/2110.05730 (T2) ; https://github.com/RuihongQiu/DuoRec ; DOI 10.1145/3488560.3498433 — 2026-10-07
- Fan vd. 2021 (LightSANs): https://www.microsoft.com/en-us/research/?p=749731 (PDF, T1, T2) ; DOI 10.1145/3404835.3462978 — 2026-10-07
- Liu vd. 2024 (Mamba4Rec): https://arxiv.org/abs/2403.03900 ; https://arxiv.org/html/2403.03900 (T1) — 2026-10-07
- Betello vd. 2024: https://arxiv.org/html/2408.03873v1 (T2, T3; yalnız uyarı amaçlı) — 2026-10-07
- Zhai vd. 2024 (HSTU): https://arxiv.org/html/2402.17152 (T4; yalnız tavan bağlamı, protokol doğrulanmadı) — 2026-10-07
- Gri literatür G1: https://github.com/jeannineshiu/sequential-rec-from-sasrec-to-tiger (hakemsiz) — 2026-10-07
