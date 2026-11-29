# H04 — İkinci model kolu: SASRec → GRU4Rec (RecBole 1.2.1 varsayılanları, ML-1M P1, 3 seed) ve aynı protokol merdiveni

*Ön-kayıt tarihi: 2026-10-14. Saat için dosyanın mtime'ı esas alınır; M1 denetimi mtime ile yapılır.
Bu kart koşumdan ÖNCE yazıldı ve sonradan değiştirilmez. Düzeltme gerekirse yeni kart açılır (H04b).*

> **KULLANICI ONAYI: 2026-10-14 (sınırlılık çözümü B1).** Kaynak `orkestrasyon_durumu.md`, 2026-10-14 karar satırı:
> "B1 ikinci model: GRU4Rec … ML-1M P1, RecBole 1.2.1 varsayılan, 3 seed, Colab A100'de kullanıcı koşar; önce ön-kayıtlı
> kart H04". Kart kapsamı genişletiyor: konu.md "SASRec dışı modeller yeniden koşulmaz" diyordu, kullanıcı bunu
> değiştirdi. Protokol, bölme ve veri **değişmiyor**. Ek protokol onayı gerekmez.
>
> **Ön-kayıt durumu:** GRU4Rec'in bu workspace'te hiçbir koşumu yok: eğitim, valid ya da test yapılmadı. Kartı
> yazarken SASRec'in bütün valid ve test sonuçlarını biliyordum. Bunlar karşılaştırma kolunun **bilinen** değerleri;
> beklentilere girdi olarak, açıkça girdiler. GRU4Rec beklentileri literatürden ve bu bilinen SASRec değerlerinden türetildi.
>
> **Kart türü: BULGU kartı (A12).** TUT/ÖLDÜR ikiliği uygulanmaz. Sonuç ön-kayıtlı bulgu kurallarıyla (B-a, B-b, B-c)
> sınıflanır. Leaderboard'da ayrı **model** satırına yazılır. Sonraki kartların ebeveyni olamaz ve konu.md'deki
> "Δ<0.003" durma kuralına katılmaz.
>
> **Test:** GRU4Rec'in test kümesi hiç görülmedi. Valid kararları sabitlendikten sonra **tek** test açılışı yapılır
> (§Test planı). Bu, çalışmanın üçüncü test açılışıdır ve yalnız GRU4Rec'i kapsar. SASRec testleri ilk açılışta
> görülmüştü (beyan, D1).

| Alan | İçerik |
|---|---|
| Ebeveyn varyant | **Birincil (donanım-eşli): `baseline_L50`**. SASRec, RecBole 1.2.1 (commit `9a6f63d8`), L=50, Colab A100-SXM4-80GB, TF32/AMP kapalı, batch 2048. run: `baseline_L50_tam_s42`, `baseline_L50_tam_s1234`, `baseline_L50_tam_s2020`. val NDCG@10 0.1447 / 0.1424 / 0.1393 = **0.1421 ± 0.0027**. **İkincil: `baseline`** (T4). run: `baseline_ithal_s{42,1234,2020}`, 0.1426 ± 0.0012. Gerekçe: karar.md I-2 (A100−T4 farkı n=3'te ayırt edilemedi, ama seed std'si iki kat), H03 öncülü (birincil taban donanım-eşli kol). Ortak tarif (`runs/baseline_L50_tam_s42/h03_ayrinti.json` → `config_dict`): `load_col inter [user_id, item_id, timestamp]`, `train_neg_sample_args: null`, `epochs 300`, `stopping_step 10`, `valid_metric NDCG@10`, `MAX_ITEM_LIST_LENGTH 50`, `train_batch_size 2048`, `enable_amp false`, `reproducibility true`. P1: LS valid_and_test, TO, group_by user, full. Filtresiz (6,040 / 3,706 / 1,000,209), ml-1m.inter sha256 `e943abb9…`. |
| Değişen tek şey | `model: SASRec` → `model: GRU4Rec`. Model hiperparametreleri RecBole 1.2.1 `GRU4Rec.yaml` varsayılanlarından gelir: `embedding_size 64`, `hidden_size 128`, `num_layers 1`, `dropout_prob 0.3`, `loss_type CE`. `config_dict`'te başka anahtar değişmez. |
| Mekanizma (neden işlesin?) | Tek modelle protokol merdiveni yalnız **seviye kaymasını** ölçebilir. "Protokol model sıralamasını korur/değiştirir mi?" sorusu ve "oran modelin tam sıralama gücüne bağlı" itirazı (hakem R17) ikinci bir model ister. Bu iki soru bu çalışmanın açık sınırlılığı (karar.md §9-2). Kuramsal dayanak iki parça. (i) Örneklenmiş metrik, modelin tam sıra dağılımının monoton ve doygun bir dönüşümüdür (Krichene & Rendle 2020). R9 bunu bu kurulumda analitik olarak doğruladı (mekanik pay 0.983–1.011). Tam sıralamada daha zayıf olan model, orta sıralarda (11–300) daha çok kütle taşıdığı için örneklenmiş protokolde **orantısal olarak** daha çok şişmeli. Bu, aynı çalışmadaki alt grup bulgusunun (K3) model düzeyindeki karşılığıdır. (ii) Geçmiş maskesinin kazancı, modelin tam sıralamada top-10'a koyduğu geçmiş öğesi sayısıyla (h10) belirlenir (hata-analizi Z3, §4.2). İki mimari bu eğilimde farklıysa maske iki modele farklı yarar. Bu durumda model farkının büyüklüğü ve işareti maskeyle değişebilir; H03'te L200−L50 farkı −0.0041'den −0.0007'ye inmişti. SASRec'in artık bağlantısı son öğe gömmesini doğrudan çıktıya taşır, girdi ve çıktı gömmeleri iki modelde de paylaşılır (RecBole). Bu yüzden zayıf öncül h10_SASRec ≥ h10_GRU4Rec yönünde. |
| Kaynak | Tam sıralama, LOO, ML-1M GRU4Rec NDCG@10 (test, literatür): **DuoRec T2** 0.0671 (SASRec 0.0910; RecBole-tabanlı, L50, 5-core). **Mamba4Rec T1** 0.1642 (SASRec 0.1687; RecBole, L200, dropout 0.2). **Chang vd. 2023 T2** 0.1605 (SASRec 0.1675; RecBole varsayılan değerlendirme protokolü, ayarlı, Softmax). **LRURec T3** 0.15943 (SASRec 0.18293; kendi kodu, CE, L200, ayarlı). **Klenitskiy & Vasilev 2023 T2** 0.1648 (CE, L200; aynı tabloda SASRec-BCE 0.1341, SASRec+ CE 0.1821). Örneklenmiş: **Kang & McAuley 2018 T3** uni100 (geçmiş dışlanmış = Kang protokolü) GRU4Rec 0.3381, GRU4Rec+ 0.5513, SASRec 0.5905. **Sun vd. 2019 (BERT4Rec) T2** pop100 GRU4Rec+ 0.4064, SASRec 0.4368. **Dallmann vd. 2021 T3** HR@10, GRU / SASRec: full 0.224 / 0.185, pop100 0.628 / 0.656, uni100 0.768 / 0.798. Burada sıra full ile örneklenmiş protokoller arasında dönüyor (SASRec BPR ile eğitilmiş); NDCG bildirilmemiş. **Hidasi & Czapp 2023** (RecSys): 6 üçüncü taraf GRU4Rec gerçeklemesi kusurlu ya da eksik özellikli. RecBole ve ML-1M o çalışmada **yok**; burada yalnız "RecBole GRU4Rec ≠ resmî GRU4Rec" uyarısı için. **Petrov & Macdonald 2022**: GRU4Rec'i kendisi koşmuyor (T7'de Dallmann'dan kopya GRU4Rec+ R@10 0.224); çıpa olarak kullanılmadı. URL'ler §Kaynakça'da (erişim 2026-10-14). |
| Ana metrik + yön | `val_ndcg@10` (`max`), split: **validation** (P1 valid, 6,040 kullanıcı). Erken durdurma ve en iyi checkpoint seçimi valid full (maskesiz) NDCG@10 ile, SASRec'le aynı. Merdiven (full, maskeli, pop100, uni100, + ikincil Kang) aynı checkpoint'lerle **valid'de** ölçülür. Kararlar valid'le verilir. Test ayrı ve tek açılış. |
| Beklenen etki (yön + büyüklük) | §Birincil hipotezler. Özet: **(b)** full'de SASRec önde, Δ_full = S − G ∈ **[−0.003, +0.028]**, merkez **+0.011**. Kaynak: CE/RecBole literatüründe beş kaynağın beşinde SASRec önde, +0.0045 ile +0.0239 arası. Dört protokolde sıra korunur (S1 ya da S2), olasılık ≈ 0.75. Sıra dönüşü (S3) ≈ 0.08. **(a)** GRU4Rec'in örneklenmiş/full oranları SASRec'inkinden büyük: uni100/full **[×4.0, ×5.4]**, merkez ×4.45 (SASRec L50 ×4.27); pop100/full **[×3.20, ×4.05]**, merkez ×3.49 (SASRec ×3.37). Olasılık ≈ 0.6. **(c)** maskeli/full GRU4Rec **[×1.15, ×1.55]**, merkez ×1.30 (SASRec ×1.32). Yön zayıf öncül: δ_mask ≤ 0, olasılık ≈ 0.55. Mekanizma testi (Δ_mask − Δ_full işareti = h10_S − h10_G işareti) olasılık ≈ 0.8. |
| Literatürde görülmemiş kadar iyi eşiği | GRU4Rec val full NDCG@10 > **0.1788** → İNCELE. Bu, kapının SARI üst ucu: literatür GRU4Rec maksimumu 0.1648 + 2 × 0.007. **G − S (full) > +0.015** → İNCELE: CE/RecBole kaynaklarının hiçbirinde GRU4Rec önde değil; bakılacak yer sızıntı, maskenin açık kalması, yanlış mod. uni100/full ∉ [×2.5, ×8] ya da pop100/full > ×6 → İNCELE (H01 kuralı). Herhangi bir seed'de pop100 ≥ uni100 → DUR. Herhangi bir kullanıcıda maskeli sıra > full sıra → DUR: maske yalnız hedef dışı öğeleri çıkarır, sırayı kötüleştiremez. Kang ortalaması < RecBole uni100 ortalaması → İNCELE (R12 K2 kuralı). |
| Bütçe | **A100 duvar saati (GPU-saat):** merkez **≈2.8**, aralık 1.0–6.3; kart üst sınırı **8.0** (kural K7). Kalan çalışma bütçesi ≈17.4 (30 − H02 6.54 − H03 6.1). Süre modeli: SASRec L50 A100 sıralı epoch eğitimi 51.2–52.9 s (`baseline_kisa_onucus_s*`, `baseline_L50_duman_s2020`). Aynı ayarda T4 73.6 s (×1.4). Epoch süresi büyük ölçüde model dışı (RecBole veri yükleyici, ~480 batch/epoch). GRU4Rec'in örnek başına FLOP'u SASRec L50 ile aynı mertebede (GRU 50 adım × 3·(64·128 + 128·128) ≈ 3.7 M ileri; çıktı katmanı aynı, 64 × 3,707). Beklenen A100 epoch süresi **30–70 s, merkez 45 s** (ölçülmedi; ön-uçuşta ölçülür). Toplam epoch (en iyi + 10 sabır) varsayımı **35–150, merkez 75**. Klenitskiy'de GRU4Rec en iyi epoch 90, SASRec 53; bizim SASRec L50 toplamları 34–67. **Tam:** 3 × 75 × 45 s ≈ 2.8 sa (aralık 3 × 35 × 30 s = 0.9 sa … 3 × 150 × 50 s = 6.3 sa). Eşzamanlı koşum verim kazandırmıyor (H03: 6 koşum paralelde epoch ≈ 340 s ≈ 6 × 52 s), bütçe sıralı toplam gibi sayılır. **Ön-uçuş:** ≈0.15 sa (GRU4Rec 2 seed × 3 epoch + SASRec ortam kontrolü 1 × 3 epoch). **Duman:** yerel CPU, GPU 0. GRU4Rec 1 epoch + SASRec 1 epoch, tahmini 10–30 dk. **Merdiven (valid) ve test:** yerel CPU, GPU 0. Valid ≈20–40 dk, test 12 koşum ≈15–30 dk. |
| Öldürme kuralı (kill) | Bu bir bulgu kartı; kurallar **kapı ve geçerlilik** kurallarıdır, ayrıntı §Kapılar. **K1** split ya da veri kimliği tutmazsa DUR. **K2** config farkı modelden başka bir şey içeriyorsa DUR. **K3** duman aralığı. **K4** ön-uçuş süre kapısı: A100 sıralı `epoch_sure_sn` > **80 s** → tam başlamaz, kullanıcı kararı. **K5** SASRec ortam eşliği (bayrak, DUR değil). **K6** replikasyon kapısı YEŞİL [0.0601, 0.1718], SARI [0.0531, 0.1788]; KIRMIZI'da (b) ve (a) yorumlanmaz, teşhis edilir. **K7** kümülatif A100 > 8.0 sa → DUR, kullanıcı kararı. **K8** bit-bit aynı seed'ler → İHLAL. **K9** aynı seed'de negatif sha256 SASRec L50 ile aynı değilse İNCELE. **K10** mekanik değişmezler. **K11** görülmemiş eşikleri. |
| Yan etkiler / izlenecek ikincil metrikler | Her protokolde val HR@10 ve MRR@10. En iyi ve toplam epoch, `epoch_sure_sn`, `egitim_sure_sn`, `tepe_bellek_mb`, `param_sayisi` (beklenen **319,232** = öğe gömmesi 3,707 × 64 + biassız GRU 3 · (64·128 + 128·128) + dense 128 × 64 + 64; RecBole `gru4rec.py` GRU'yu `bias=False` kuruyor). **h10:** full top-10'daki ortalama geçmiş öğesi sayısı; SASRec ebeveyn 3.360 / 3.333 / 3.332, L50 3.265 / 3.238 / 3.364. Maskeyle top-10'a giren kullanıcı sayısı. Geçmiş uzunluğu kovaları (≤50, 51–200, >200) ve float32 bağ kovası (bağ yok / bağ 3–9) için full ve uni100. **R9 tipi analitik beklenti:** full sıradan uni100/pop100 beklenen NDCG@10, mekanik pay. **R11 tipi:** 5 negatif çekilişle uni100/pop100 sd (iki model). **Kang basamağı** (R12 yolu, 5 çekiliş + analitik), hem GRU4Rec hem SASRec `baseline_L50` için (L50'nin Kang değeri yok, ilk kez ölçülür, yalnız valid). Kullanıcı düzeyinde hit çevirme (S ile G aynı kullanıcıda farklı mı). Test/valid oranı. |
| Ablasyon planı | Bulgu kartı; ablasyon yok. Sonraki kartlar, hepsi ayrı kart ve KULLANICI ONAYI ister: **(i)** ayarlı GRU4Rec ve ayarlı SASRec, aynı arama bütçesiyle (M3; "varsayılana karşı varsayılan" sınırını kaldırır). **(ii)** Resmî GRU4Rec PyTorch gerçeklemesi (Hidasi). RecBole'a bağlılığı ayırır, ama değerlendirme köprüsü gerekir. **(iii)** Üçüncü model, Pop (≈0 GPU). İki modelle "sıralama" tek bir farkın işareti; üç modelle Kendall τ kurulabilir. **(iv)** H02 P2 bölmesinde GRU4Rec. Bu kart (i)–(iv)'ün hiçbirini koşmaz. |

## Birincil hipotezler (ön-kayıtlı; VALID; betikle sınıflanır)

**Gösterim.** s ∈ {42, 1234, 2020}. S_{p,s} = SASRec `baseline_L50` (A100), G_{p,s} = GRU4Rec, p ∈ {full, maskeli, pop100, uni100}
(+ ikincil Kang). Değerler RecBole val NDCG@10'dur. Yuvarlanmamış seed metrikleri `preds_valid.csv` / kullanıcı csv'lerinden
yeniden hesaplanır (R15 dersi). Oran R_{x,p,s} = x_{p,s} / x_{full,s}. Δ_p = ort_s S_{p,s} − ort_s G_{p,s}.
**GA_p:** kullanıcı düzeyinde eşli yüzdelik bootstrap. Kullanıcı başına NDCG@10 her modelde 3 seed üzerinden ortalanır,
6,040 kullanıcı, B = 10,000, rng 20261014. Seed varyansı bu GA'ya **girmez**.
**Tam ayrışma_p:** 9 çapraz seed çiftinin (S_{p,i}, G_{p,j}) 9'unda aynı işaret, yani min(birinin seed'leri) > maks(diğerininki).
İki mimari arasında "aynı seed" eşlemesi nominaldir; konum ve gömme tabloları farklı olduğu için RNG akışı ayrışır (R15).
Bu yüzden karar ölçütü çapraz çiftlerdir. Seed-eşli t ve Welch t betimsel olarak raporlanır. Birincil karşılaştırma kolu
`baseline_L50`; aynı hesap `baseline_ithal` (T4) ile ikincil olarak tekrarlanır.

**Protokol başına karar (betikle):** "S önde" ⇔ Δ_p > 0 ∧ GA_p sıfırı dışlar ∧ tam ayrışma_p.
"G önde" ⇔ simetriği. Diğer durumlar "ayırt edilemez".

### (b) Model sıralaması protokol boyunca korunur mu? [ana soru]

**Ön-kayıtlı sonuç sınıfları** (4 protokol: full, maskeli, pop100, uni100; Kang ikincil, sınıfa girmez):
- **S1 "sıra korunur, tam":** dört protokolde de "S önde".
- **S2 "sıra korunur, çözünürlük kaybı":** hiçbir protokolde "G önde" yok; en az bir "S önde" ve en az bir "ayırt edilemez" var.
- **S3 "sıra dönüşü":** en az bir protokolde "S önde" **ve** en az birinde "G önde". **"Sıra dönüşü" ifadesi yalnız bu sınıfta kullanılır.**
- **S4 "ters sıra":** hiçbir protokolde "S önde" yok; en az birinde "G önde".
- **S5 "ayırt edilemez":** dört protokolün dördünde "ayırt edilemez".

**Ön-kayıtlı olasılıklar:** S1 0.45 · S2 0.30 · S3 0.08 · S4 0.05 · S5 0.12.

**Sayısal beklentiler** (Δ = S − G, valid):

| protokol | SASRec L50 A100 (bilinen) | GRU4Rec beklenen, merkez [aralık] | Δ merkez [aralık] | dayanak |
|---|---|---|---|---|
| full | 0.1421 ± 0.0027 | 0.131 [0.115, 0.142] | **+0.011** [−0.003, +0.028] | CE/RecBole kaynakları: göreli açık g = 1 − G/S ∈ [0.027 (Mamba4Rec), 0.263 (DuoRec)]; ayarlı CE kaynakları 0.027–0.128; merkez g = 0.08 |
| maskeli | 0.1875 ± 0.0019 (×1.32) | 0.170 [0.13, 0.22] | +0.018 [−0.020, +0.050] | (c)'ye bağlı |
| pop100 | 0.4789 ± 0.0057 (×3.37) | 0.456 [0.36, 0.50] | +0.023 [−0.020, +0.115] | BERT4Rec T2 pop100 +0.030; Dallmann HR pop +0.028 |
| uni100 | 0.6074 ± 0.0028 (×4.27) | 0.583 [0.46, 0.63] | +0.024 [−0.020, +0.145] | Kang T3 (Kang protokolü) +0.039; Dallmann HR uni +0.030 |
| Kang (ikincil) | L50 ölçülecek; ebeveyn 0.6403 (×4.49) | GRU uni100 + [+0.015, +0.045] | — | R12: ebeveynde Kang − uni100 = +0.0297 ± 0.0011, analitik +0.0293 |

Türetme (örneklenmiş satırlar): G_p ≈ S_p × (1 − e·g), e = örneklenmiş protokolün full açığına esnekliği.
e ∈ [0, 1.2] alındı. Bu çalışmadaki L200−L50 kıyasında uni100 e ≈ 0 ve pop100 e ≈ 0.25 ölçüldü. Dallmann'da e < 0 (sıra
dönüşü). Kang T3 ve BERT4Rec T2'deki örneklenmiş göreli açıklar (%6.6, %7.0) e ≈ 1 ile uyumlu. Aralıklar genişlik
bakımından dürüst tutuldu. Kararı yön sınıfları veriyor, aralık değil. Aralık dışı ölçüm **beklenti ihlali** olarak
raporlanır; kart kapanmaz.

### (a) Merdiven oranları GRU4Rec'te farklı mı? [oran ile güç ilişkisi]

- δ_p = ort_s R_{G,p,s} − ort_s R_{S,p,s}, p ∈ {pop100, uni100} (birincil). Kang ikincil.
- **Karar:** "G oranı büyük" ⇔ δ_p ≥ +τ_p ∧ oranlarda tam ayrışma (9/9). "G oranı küçük" simetriği. Diğerleri "ayırt edilemez".
  Eşik τ_uni100 = **0.15**, τ_pop100 = **0.10**. Bunlar SASRec L50 seed oran sd'sinin (×0.06 / ×0.03) ~2.5–3 katı.
- **Ön-kayıtlı beklenti** (koşul: (b)'de full kararı "S önde"): R_G^uni100 **[×4.0, ×5.4]**, merkez ×4.45
  (δ merkez +0.18). R_G^pop100 **[×3.20, ×4.05]**, merkez ×3.49 (δ merkez +0.12). Türetme R_G = R_S × (1 − e·g)/(1 − g), aynı e ve g.
  "Her iki protokolde G oranı büyük" ≈ 0.45. "En az birinde" ≈ 0.6. "En az birinde G oranı küçük" ≈ 0.15.
  Koşul tutmazsa (full'de G önde ya da ayırt edilemez) yön beklentisi tersine döner ya da tanımsız olur; ölçülen yine raporlanır.
- **Eşdeğer okuma:** δ_p > 0 ⇔ örneklenmiş protokolde göreli model açığı full'dekinden küçük
  ((S_p − G_p)/S_p < (S_full − G_full)/S_full). Makalede bu "örneklenmiş protokol model farkını göreli olarak sıkıştırır"
  biçiminde de yazılabilir, ama yalnız ölçülen iki model için.
- **Mekanik tutarlılık (ön-kayıtlı, ikincil, R9 yolu):** GRU4Rec'in uni100/pop100 değerleri kendi full sıra dağılımından
  analitik olarak beklenir. Mekanik pay = (beklenen − full)/(gözlenen − full) ∈ **[0.97, 1.03]** beklenir (SASRec'te R9 0.983–1.011).
  Tutarsa oran farkının tamamı full sıra dağılımının biçimiyle açıklanır; protokol ile model arasında ayrı bir etkileşim gerekmez.
  [0.95, 1.05] dışı → İNCELE (uygulama hatası şüphesi).
- **Dayanak:** Dallmann T3'te full'de güçlü olan GRU'nun HR oranları daha küçük (uni/full ×3.43, pop/full ×2.80) SASRec'e göre
  (×4.31 / ×3.55). Bu çalışmada full'de daha zayıf olan kollar ve popülasyonlar daha büyük oran veriyor: L200 ×4.40 / L50 ×4.27
  (valid); P2 test popülasyonu ×5.41 / P1 ×4.30; alt gruplarda tail ×6.55 / head ×3.93. Hepsi aynı yönde. İki modelle bu ilişki
  yalnız "tutarlı/tutarsız" diye okunabilir, "gösterilmiş" denemez.

### (c) Geçmiş maskesi iki modele farklı mı etki eder?

- M_{x,s} = maskeli_{x,s} / full_{x,s}. δ_mask = ort M_G − ort M_S (SASRec L50 ×1.32 ± 0.02, ebeveyn ×1.32).
- **Karar:** "farklı" ⇔ |δ_mask| ≥ **0.05** ∧ oranlarda tam ayrışma. Diğer durumlar "ayırt edilemez".
- **Ön-kayıtlı beklenti:** M_G ∈ **[×1.15, ×1.55]**, merkez ×1.30. Zayıf öncül δ_mask ≤ 0, olasılık 0.55. Bu iki yönlü bir soru;
  zayıf öncül karar değil.
- **Mekanizma testi (ön-kayıtlı, daha güçlü iddia):** h10_x = full top-10'daki ortalama geçmiş öğesi sayısı. |h10_S − h10_G| ≥ 0.3
  ise **sign(Δ_maskeli − Δ_full) = sign(h10_S − h10_G)** beklenir, olasılık 0.8. Yani top-10'una daha çok geçmiş öğesi koyan model
  maskeden daha çok yararlanır. Öncül H03: L200'ün h10'u +0.07 fazlaydı ve L200−L50 farkı maskeyle −0.0041'den −0.0007'ye çıktı.
  |h10 farkı| < 0.3 ise test "sınanamaz" diye raporlanır.
- **Bağ:** (c) "farklı" çıkarsa (b)'de full ile maskeli arasındaki sınıf değişimi bu mekanizmayla yazılır.

## Kapılar ve geçerlilik kuralları (betikle; ölçeklendirme disiplini M8: duman → ön-uçuş → tam)

- **K1, split ve veri kimliği:** `python -I scripts/split_dogrula.py --ws . --protokol P1_LOO` rc ≠ 0 → DUR. ml-1m.inter sha256
  `e943abb9…` değilse DUR. Hedef sayıları train/valid/test = 982,089 / 6,040 / 6,040 değilse DUR. `sizinti_valid` ve `sizinti_test`
  0 değilse DUR.
- **K2, tek değişken:** Nihai config (`config.final_config_dict`), yol, cihaz ve seed dışında `baseline_L50_tam_s42` ile
  karşılaştırılır. Fark `model` ve GRU4Rec.yaml'ın 5 anahtarından başka bir şey içeriyorsa DUR (rc=6 kalıbı). GRU4Rec anahtarları
  64 / 128 / 1 / 0.3 / CE değilse DUR. `config_dict`'e model hiperparametresi yazılmaz; özellikle `hidden_size` yazılmaz, çünkü iki
  model yaml'ında farklı. `param_sayisi` ≠ 319,232 → İNCELE: nedeni bulunmadan tam aşama başlamaz.
- **K3, duman (aşama 1):** Yerel CPU, s2020, 1 epoch. rc ≠ 0, NaN/inf kayıp → DUR. GRU4Rec val NDCG@10 ∉ **[0.02, 0.13]** → DUR.
  Aynı kuyruktaki SASRec referansı (`H04ref_SASRec_duman_s2020`) ∉ [0.068, 0.073] → DUR: ortam ya da veri yolu farkı, önceki CPU
  değeri 0.0706. CPU süre oranı GRU/SASRec > 3.0 → İHLAL, teşhis.
- **K4, ön-uçuş süre kapısı (aşama 2):** A100, s42 ve s1234, 3 epoch, **sıralı (paralel = 1)**. `epoch_sure_sn` > **80 s** →
  tam aşama **başlamaz**, kullanıcı kararı. Gerekçe: tam bütçe 6.0 sa / (3 seed × 90 epoch) ≈ 80 s. val NDCG@10 ∉ [0.04, 0.16] → DUR.
  İki seed bit-bit aynı → DUR (R5).
- **K5, ortam eşliği (aşama 2, bayrak):** Aynı oturumda `H04ref_SASRec_onucus_s42` (SASRec L50, 3 epoch, sıralı) koşulur. Değeri
  `baseline_kisa_onucus_s42` = 0.1092 (epoch 2) ile karşılaştırılır. |fark| > 0.003 → **ORTAM FARKI bayrağı**, DUR değil. Bu
  durumda (b)'deki karşılaştırmalar makalede "donanım-eşli, ortam-eşli değil" diye etiketlenir. Torch/CUDA/GPU modeli
  (`A100-SXM4-80GB` ya da `40GB`) her koşumda damgalanır.
- **K6, replikasyon kapısı (aşama 3 sonrası, valid ort n=3):** §Replikasyon kapısı.
- **K7, bütçe:** H04'ün kümülatif A100 duvar saati > **8.0 sa** → DUR, kullanıcı kararı. Seed başına `egitim_sure_sn` > 9,000 s →
  İHLAL kaydı (H02 kalıbı), kart kapanmaz, `beklenti-ihlali.md` §4 ile kapatılır. `stopping_step`/`epochs` **değiştirilmez**:
  değiştirmek ikinci bir değişken olur, yeni kart gerekir.
- **K8, seed:** Tam aşamada iki seed'in val metrikleri bit-bit aynıysa İHLAL (R5).
- **K9, negatif eşliği:** uni100/pop100'de seed s için GRU4Rec negatiflerinin sha256'sı SASRec `baseline_L50` seed s ile aynı
  olmalı (aynı veri ve seed; H03'te L50 = L200). Değilse İNCELE: karar ölçütü değişmez, ama "aynı negatifler" cümlesi kurulamaz.
- **K10, mekanik değişmezler:** Her kullanıcıda maskeli sıra ≤ full sıra, değilse DUR. Her seed'de pop100 < uni100, değilse DUR.
  Kang 5 çekiliş ortalaması ile analitik beklenti arasında |z| ≤ 3, değilse İNCELE (R12 kuralı).
- **K11, görülmemiş eşikleri:** üst tablodaki satır. İNCELE açılırsa (b), (a) ve (c) yorumlanmaz.
- **Bulgu kuralları:** B-a, B-b ve B-c yukarıda. Her biri `varyantlar/H04_ortak/analiz.py` ile **valid** girdiden betikle hesaplanır.
  Betik ve parametreleri (B, rng, eşikler) ilk merdiven koşumundan önce mühürlenir.

## Replikasyon kapısı (ön-kayıtlı; RecBole GRU4Rec, ML-1M, LOO, full)

- **Literatür aralığı:** alt **0.0671** (DuoRec T2: RecBole-tabanlı, L50, 5-core, full; bizim L=50 kurulumuna en yakın RecBole-ailesi
  değeri). Üst **0.1648** (Klenitskiy & Vasilev T2: CE, L200, full). Destek: Mamba4Rec 0.1642, Chang vd. 0.1605, LRURec 0.15943.
  Üst uçtaki kaynakların hepsi L=200 ve/veya ayarlı. Varsayılan L=50 koşumun bunları geçmesi beklenmez.
- **Tolerans 0.007:** SASRec kapısıyla aynı gerekçe (DuoRec ±0.0032 × ~2). YEŞİL **[0.0601, 0.1718]**, SARI **[0.0531, 0.1788]**,
  dışı KIRMIZI.

```bash
# <SCRATCH> = yalnız runs/H04_gru4rec_tam_s{42,1234,2020}/ kopyalarını içeren geçici kök (aşağıdaki uyarı)
python .claude/skills/konudan-makale/scripts/replikasyon_kapisi.py --kok <SCRATCH> \
  --metrik val_ndcg@10 --yon max --lit 0.0671 --lit-ust 0.1648 --tolerans 0.007 \
  --baseline H04_gru4rec \
  --kaynak "GRU4Rec ML-1M LOO full NDCG@10. Alt: Qiu vd. WSDM 2022 (DuoRec) T2, RecBole-tabanli, L50, 5-core = 0.0671. Ust: Klenitskiy&Vasilev RecSys 2023 T2, CE, L200 = 0.1648. Destek: Liu vd. 2024 (Mamba4Rec) T1 0.1642 (RecBole, L200, dropout 0.2); Chang vd. 2023 (arXiv:2310.14079) T2 0.1605 (RecBole); Yue vd. WSDM 2024 (LRURec) T3 0.15943"
# sonra: <SCRATCH>/sonuclar/replikasyon.md → DWS sonuclar/replikasyon-h04.md
```

**Uygulama uyarısı (betik okundu):** `replikasyon_kapisi.py` run'ları `config.json` → `varyant` alanıyla eşler. Duman ve
ön-uçuş run'ları aynı varyant adını taşırsa onları da sayar. Çıktıyı ayrıca **sabit** olarak `<kok>/sonuclar/replikasyon.md`'ye
yazar, yani DWS'de koşulursa SASRec kapı kaydının üzerine yazar. Bu yüzden kapı yalnız tam run'ları içeren bir scratch kökünde
koşulur. `sonuclar/replikasyon.md`'nin sha256'sı koşumdan önce ve sonra aynı olmalı.

- **Göreli bilgi satırı (kapı değil):** literatürde G/S oranı 0.737 (DuoRec), 0.973 (Mamba4Rec), 0.958 (Chang), 0.872 (LRURec),
  0.905 (Klenitskiy, SASRec+'ya göre). Bizde beklenen G/S ∈ [0.80, 1.00].
- **Kang/uni100 bilgi çıpası (kapı değil):** Kang T3 GRU4Rec+ 0.5513 (test, BCE+, L200, Kang protokolü). RecBole uni100 için GRU4Rec
  değeri literatürde **bulunamadı**; uni100'de kapı yok, yalnız K11 oran sınırları var.
- **YEŞİL:** (a), (b), (c) yorumlanır.
- **SARI:** Merdiven ve kararlar hesaplanır ve raporlanır. Her H04 cümlesi "GRU4Rec kolu replikasyon kapısında SARI" kaydını
  taşır. S3/S4 sınıfı tek başına makalede iddia olarak kurulamaz, yalnız betimsel olarak yazılır.
- **KIRMIZI, alt uç (< 0.0531): teşhis sırası.**
  1. K2 yeniden: `loss_type`, `train_neg_sample_args`, `hidden_size` ezilmesi.
  2. Öğrenme eğrisi: en iyi epoch erken mi, kayıp düşüyor mu?
  3. Girdi yolu: sağa dolgu ve `item_seq_len − 1` toplaması; 1 kullanıcıda elle denetim.
  4. Hidasi & Czapp 2023 bağlamı: üçüncü taraf GRU4Rec gerçeklemeleri resmî sürümden sapabilir.
  Teşhis arıza bulursa: düzeltme → duman'dan yeniden (`H04_gru4rec-v2`, M8). Arıza bulmazsa: yeniden ayar **yapılmaz** (yeni kart
  H04b ve KULLANICI ONAYI gerekir). (b) ve (a) yorumlanmaz. **Test açılmaz.** Makaleye Sınırlılıklar'da tek cümleyle girer: "İkinci
  model kolu (RecBole 1.2.1 GRU4Rec varsayılanları) replikasyon kapısını geçemedi (val X); bu nedenle model sıralaması iddiası
  kurulmadı." Değer ve teşhis Ek'te verilir.
- **KIRMIZI, üst uç (> 0.1788):** K11 İNCELE. Bakılacaklar: geçmiş maskesinin açık kalması, mod, valid/test karışması. Çözülene kadar
  test açılmaz.

## Bu kart neyi ölçer, neyi ölçemez

**Ölçer:** RecBole 1.2.1'in iki sıralı modelinin **varsayılan** yapılandırmaları için, aynı ML-1M dosyası, P1 bölmesi ve aynı
değerlendirme köprüleriyle: (i) protokol merdiveni oranlarının modele bağlı olup olmadığı, (ii) iki model arasındaki farkın
işaretinin ve büyüklüğünün dört protokolde korunup korunmadığı, (iii) geçmiş maskesinin iki modele etkisi ve bunun h10
mekanizmasıyla ilişkisi.

**Ölçemez:**
1. **Mimari üstünlüğü.** İki model de ayarlanmadı (M3: "varsayılana karşı varsayılan"). Dropout 0.5 ile 0.3, gizli boyut 64 ile 128
   gibi farklar varsayılanların parçası. "SASRec GRU4Rec'ten iyi/kötü" genel cümlesi kurulamaz. Kurulabilecek cümle: "bu kurulumda
   (RecBole 1.2.1 varsayılanları, ML-1M, L=50) full NDCG@10'u daha yüksek/düşük".
2. **GRU4Rec algoritmasını.** Kol RecBole'un gerçeklemesi; resmî GRU4Rec değil (BPR-max, oturum-paralel mini-batch ve örneklenmiş
   çıktı yok). Hidasi & Czapp 2023 RecBole'u sınamadı; "RecBole GRU4Rec kusurlu" da denemez.
3. **Genel sıralama değişimini.** İki modelle "sıralama" tek bir farkın işaretidir. Kendall τ, ya da "protokol sıralamaları
   değiştirir" genellemesi kurulamaz. Krichene & Rendle ve Dallmann bağlam olarak anılır.
4. **Oran ile güç ilişkisinin genel biçimini.** İki nokta bir eğri değildir. Ancak "tutarlı/tutarsız" denebilir.
5. **Seed gücü.** n=3. Kullanıcı GA'sı seed varyansını içermez. Tam ayrışma ölçütü ancak seed yayılımının ~2 katından büyük farkları
   yakalar (SASRec L50 seed aralığı 0.0054). Full'de |Δ| < ~0.006 olan bir fark "ayırt edilemez" çıkacaktır. Bu bir **güç sınırıdır**,
   "fark yok" kanıtı değildir.
6. **Negatif çekiliş varyansı.** Birincil karar tek çekilişle verilir (R11: çekiliş sd ≈ model seed sd). 5 çekilişli sonuç
   duyarlılık analizi olarak verilir. Sınıf değişirse ikisi de yazılır.
7. **Bölme ve zaman damgası etkisini GRU4Rec için.** Yalnız P1 (float32 TO). H02 (P2) ve ham-saniye kolu bu kartta yok.
8. **Test, karar girdisi değildir.** SASRec testi daha önce görüldü, GRU4Rec testi bu kartla bir kez açılır.

## Dil kuralları (makale ve Sonuç bölümü için bağlayıcı)

- "**anlamlı**" kelimesi yasak (D2, I-6). Kalıp: "kullanıcı düzeyi GA sıfırı dışlıyor (seed varyansı hariç); n=3 seed'de seed
  kümeleri tam ayrışıyor / ayrışmıyor; betimsel seed-eşli p = …".
- "ilk kez" yasak; yerine "aramamızın sınırları içinde önceki çalışma bulamadık".
- "**Sıra dönüşü**" yalnız S3 sınıfında kullanılır. S2'de "bir protokolde fark ayırt edilemez hâle geldi" denir.
- "GRU4Rec daha zayıf model" denmez; yerine "bu kurulumda full NDCG@10'u X daha düşük".
- Oran ile güç: "tutarlı" denir; "gösterir" ya da "kanıtlar" denmez.
- İlk geçişte "RecBole 1.2.1 GRU4Rec gerçeklemesi (varsayılan yapılandırma)".
- Maskeli ve Kang basamakları: maskeli valid post-hoc kökenli, burada **ön-kayıtlı** (bu kartla). Kang **ikincil**, yalnız valid.
- SARI kapıda her H04 cümlesine kapı kaydı eklenir.

## Test planı (tek açılış; valid kararları sabitlendikten SONRA)

1. **Önkoşullar**, sırayla ve zaman damgalı:
   - (i) Kartın Sonuç bölümündeki valid kısmı yazıldı: B-a, B-b, B-c sınıfları ve replikasyon kapısı YEŞİL ya da SARI.
     KIRMIZI ya da İNCELE ise test açılmaz.
   - (ii) `varyantlar/H04_test/` altında `plan.py`, `test_degerlendir.py` (K5 köprüsünün GRU4Rec'e genişletilmiş kopyası),
     `analiz.py` ve `TEST_ONKAYIT.md` yazıldı. Bunların sha256'sı ve 3 `GRU4Rec-best.pth` sha256'sı `sonuclar/muhurlu/H04_MUHUR.json`'a
     mühürlendi.
   - (iii) Kimlik kapısı toleransı ön-kayıtlı (H02 ikinci açılış emsali): her test koşumu önce valid'i yeniden üretir. Koşul:
     metrikler 4 ondalıkta ve kullanıcı ortalaması 6 ondalıkta aynı, kullanıcı sırasında |Δsıra| ≤ 1, top-10 sınırını geçen 0, örnek
     NDCG fark toplamı 0. Fark Colab GPU ile yerel CPU arasındaki float32 farkıdır. Tutmazsa o koşum DURUR.
2. **Koşum:** 12 run `H04_gru4rec-test_{full,maskeli,pop100,uni100}_s{42,1234,2020}`, **yerel CPU**, yeniden eğitim yok, kısıtlı
   unpickler. Maskeli test tanımı K5 ile aynı: test hedefinden önceki bütün öğeler (train + valid) aday dışı, hedef maskelenmez.
   Örneklenmiş protokollerde test negatiflerinin sha256'sı seed başına K5'teki SASRec negatifleriyle aynı olmalı (K9 test sürümü).
   `caffeinate` + AC güç (I-8 dersi).
3. **SASRec test değerleri yeniden hesaplanmaz.** `sonuclar/leaderboard-test.csv` / `test-acilis.json`'dan (`baseline_L50-test_*`,
   `baseline_ithal-test_*`) kullanıcı düzeyinde okunur.
4. **Analiz:** Valid'deki B-a/B-b/B-c kuralları teste aynen uygulanır ve valid'in yanında raporlanır. **Test karar girdisi değildir**
   (D1). Test sınıfı valid'den farklıysa ikisi de yazılır, valid kararı geçerli kalır, test gizlenmez (karar-ek §1.4 emsali).
   Test/valid oranı beklentisi [0.92, 0.97] (SASRec 0.934–0.957); [0.90, 0.98] dışı bayrak, karar değil. Kang testi yapılmaz
   (R12 ile tutarlı, yalnız valid).
5. **Beyan:** "Üçüncü test açılışı; yalnız GRU4Rec; SASRec testleri ilk açılışta görüldü; açılıştan sonra hiçbir seçim değişmedi."
   Çıktılar: `sonuclar/test-acilis-h04.{md,json}`, `sonuclar/leaderboard-test-h04.{md,csv}`. `leaderboard.py --test yalniz` varsayılan
   yolu **kullanılmaz** (önceki test dosyalarının üzerine yazar).

## Uygulama notu (deney-yurutucu için; rakip koduna dokunulmaz)

- **Varyant:** `varyantlar/H04_gru4rec/override.yaml` yalnız `model: GRU4Rec` içerir. README'de beklenen nihai değerler yazılır:
  `embedding_size 64`, `hidden_size 128`, `num_layers 1`, `dropout_prob 0.3`, `loss_type CE`; ortak tarif `baseline_L50` ile aynı.
  SASRec referans kolu `varyantlar/H04ref_SASRec/`: `baseline_L50` ile birebir aynı, yalnız duman ve ön-uçuş için. Ebeveyn olamaz ve
  `baseline` hücresine karışmaz (açık risk ii).
- **Koşucu:** `scripts/h04_egit.py`, `scripts/h03_egit.py`'nin `--model` alan kopyası. L değişmez. Yazması zorunlu alanlar
  (eksikse rc ≠ 0): `epoch_sure_sn`, `epoch_egitim_sn`, `egitim_sure_sn`, `tepe_bellek_mb`, `param_sayisi`, nihai GRU4Rec anahtarları,
  `tf32` (matmul ve **cudnn**), `amp`, torch/CUDA/GPU adı, `paralel_kosum`, `devam_sayisi`, `epoch_kaydi`, `alt_grup`,
  `sizinti_valid/test`, `preds_valid.csv` (kullanıcı başına sıra, geçmiş uzunluğu, top-10).
  - `torch.backends.cudnn.allow_tf32 = False` **GRU için kritik**: cuDNN RNN'i TF32 kullanabilir.
  - Eğitimde `PYTHONHASHSEED = seed`, değerlendirmede 0 (makaledeki kural).
  - Resume `GRU4Rec-last.pth`'den, bütün RNG durumlarıyla (H03 altyapısı).
  - Döngüde test çağrılmaz; `metrics.json`'da `test_` anahtarı olmaz (M4).
  - Varyant adı aşamaya göre ayrı tutulur ya da leaderboard aşama filtresi uygulanır (S-1 dersi): duman/ön-uçuş run'ları
    `H04_gru4rec` tam hücresine karışmamalı.
- **Colab:** `colab/h04-gru4rec-a100.ipynb`, paket `colab/h04-paket.zip`, dönüş `sonuclar/h04-sonuc.zip`.
  - Aşama 1 yerelde, aşama 2 ve 3 A100'de. Ön-uçuş **sıralı**.
  - Tam aşama eşzamanlı koşabilir; paralellik damgalanır, hız yorumlanmaz.
  - **`.done` elle yazılmaz** (H02 s1234 sahte damga dersi). Kesik oturumlar `runs_kesik/`'e.
- **Merdiven (valid, yerel CPU, eğitim yok):**
  - uni100/pop100: H01 köprüsü (`varyantlar/H01_ortak/degerlendir.py`; model sınıfı checkpoint config'inden).
  - maskeli: `sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py` (`RUNLAR`'a GRU4Rec run'ları; K3.5 tanımı: valid'de maske = train öğeleri).
  - Kang: `varyantlar/HAKEM_ortak/revizyon_kontrol.py r12` yolu, GRU4Rec ve `baseline_L50` için, 5 çekiliş + analitik.
  - R9 analitik beklentisi: HAKEM_R9 betiği.
  - R11 tipi 5 çekiliş: uni100/pop100, iki model.
  - h10 ve kovalar: `hata_kirilim.py` `kollar`'a GRU4Rec.
  - Run adları `H04_gru4rec_{full,maskeli,pop100,uni100,kang}_s*`, `baseline_L50_kang_s*`.
- **Mühür:** 3 `GRU4Rec-best.pth` sha256 → `sonuclar/muhurlu/H04_MUHUR.json`. Kart ön-kayıt kopyası
  `sonuclar/muhurlu/H04_kart_onkayit.md`, ilk koşumdan önce.
- **Beklenen süre (A100, ölçülmedi):** 30–70 s/epoch (merkez 45), 35–150 toplam epoch (merkez 75), seed başına ≈0.3–2.1 sa
  (merkez ≈0.9). Tam ≈2.8 sa, ön-uçuş ≈0.15 sa. Tepe bellek < 4 GB beklenir (SASRec L50 1.9 GB).

## beklenti.json girdisi (öneri → `kuyruk/h04-gru4rec.beklenti.json`)

```json
{
  "_aciklama": "H04 — ikinci model (GRU4Rec, RecBole 1.2.1 varsayılanları), P1 LOO full, valid. Aşama 2 epoch_sure_sn kuralı BÜTÇE KAPISIDIR (İHLAL → tam başlamaz, kullanıcı kararı). Aşama 3 aralığı replikasyon kapısı YEŞİL bandıdır; SARI/KIRMIZI ayrımı replikasyon_kapisi.py ile.",
  "metrik": "val_ndcg@10",
  "yon": "max",
  "asama": {
    "1": {
      "aciklama": "DUMAN — yerel CPU, seed 2020, 1 epoch; SASRec referansı (L50) 1 epoch aynı kuyrukta",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "min_kosum", "n": 2},
        {"tur": "aralik", "varyant": "H04ref_SASRec", "alt": 0.068, "ust": 0.073, "kaynak": "önceki çalışma SUREC-RAPORU §1 ve H02/H03 dumanları: yerel CPU epoch 0 valid NDCG@10 = 0.0706"},
        {"tur": "aralik", "varyant": "H04_gru4rec", "alt": 0.02, "ust": 0.13, "kaynak": "türetilmiş akıl sağlığı: alt = şans düzeyinin (HR 10/3706) ~7 katı; üst = 1 epoch'ta beklenen GRU4Rec tam değerinin (≤0.142) altı"},
        {"tur": "sure_orani", "referans": "H04ref_SASRec", "en_cok": 3.0}
      ]
    },
    "2": {
      "aciklama": "ÖN-UÇUŞ — Colab A100, sıralı (paralel=1), H04_gru4rec seed 42 ve 1234 × 3 epoch; H04ref_SASRec seed 42 × 3 epoch (ortam eşliği, K5)",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "farkli_seedler_farkli"},
        {"tur": "kollar_farkli"},
        {"tur": "aralik", "varyant": "H04ref_SASRec", "alt": 0.1062, "ust": 0.1122, "kaynak": "K5 ortam eşliği: baseline_kisa_onucus_s42 = 0.1092 ± 0.003 (İHLAL = ORTAM FARKI bayrağı, DUR değil — şef kararıyla devam)"},
        {"tur": "aralik", "varyant": "H04_gru4rec", "alt": 0.04, "ust": 0.16, "kaynak": "türetilmiş: 3 epoch'ta alt eğitim başarısızlığı sınırı; üst = beklenen tam aralık üstü (0.142) + pay"},
        {"tur": "ikincil_aralik", "metrik": "epoch_sure_sn", "alt": 1, "ust": 80, "kaynak_not": "BÜTÇE KAPISI K4: 6.0 sa / (3 seed × 90 epoch) ≈ 80 s; SASRec L50 A100 sıralı 51.7–52.9 s"}
      ]
    },
    "3": {
      "aciklama": "TAM — Colab A100, 3 seed {42,1234,2020}, erken durdurma valid full NDCG@10 (stopping_step 10, epochs 300)",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "farkli_seedler_farkli"},
        {"tur": "min_kosum", "n": 3},
        {"tur": "aralik", "varyant": "H04_gru4rec", "alt": 0.0601, "ust": 0.1718, "kaynak": "replikasyon kapısı YEŞİL: lit 0.0671 (DuoRec T2) – 0.1648 (Klenitskiy&Vasilev T2) ± 0.007"},
        {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 300, "ust": 9000}
      ]
    }
  }
}
```

Notlar:
- `ikincil_aralik` kuralında `epoch_sure_sn` ve `egitim_sure_sn` koşucuda zorunlu tutulmalı; anahtar yoksa kural sessizce geçer (H03 notu).
- Aşama 2'deki `H04ref_SASRec` aralık kuralı İHLAL verirse kuyruk durur. Bu kural bir bayraktır (K5): şef, ORTAM FARKI
  etiketiyle tam aşamayı elle başlatabilir. Eşik gevşetilmez.
- Merdiven ve analiz bir eğitim kuyruğu değildir; `varyantlar/H04_ortak/analiz.py` ile koşar, K10/K11 kuralları betikte uygulanır.

## Kaynakça (erişim 2026-10-14)

- Kang & McAuley 2018, T3: https://ar5iv.labs.arxiv.org/html/1808.09781 (ML-1M uni100: GRU4Rec 0.3381, GRU4Rec+ 0.5513, SASRec 0.5905 NDCG@10)
- Dallmann vd. 2021, T3: https://ar5iv.labs.arxiv.org/html/2107.13045 (HR@10 GRU 0.224 / 0.628 / 0.768; SASRec 0.185 / 0.656 / 0.798; NDCG yok)
- Sun vd. 2019 (BERT4Rec), T2: https://ar5iv.labs.arxiv.org/html/1904.06690 (pop100 GRU4Rec+ 0.4064, SASRec 0.4368)
- Qiu vd. 2022 (DuoRec), T2: https://ar5iv.labs.arxiv.org/html/2110.05730 (GRU4Rec 0.0671, SASRec 0.0910; L50, 5-core, full)
- Liu vd. 2024 (Mamba4Rec), T1: https://arxiv.org/html/2403.03900 (GRU4Rec 0.1642, SASRec 0.1687; RecBole, L200, dropout 0.2)
- Chang vd. 2023, "To Copy, or not to Copy…", T2: https://arxiv.org/html/2310.14079 (GRU4Rec Softmax 0.1605, SASRec 0.1675; RecBole varsayılan protokol, ızgara aramalı)
- Klenitskiy & Vasilev 2023, T2: https://arxiv.org/html/2309.07602 (GRU4Rec CE L200 0.1648; SASRec BCE 0.1341; SASRec+ 0.1821)
- Yue vd. 2024 (LRURec), T3: https://arxiv.org/html/2310.02367 (GRU4Rec 0.15943, SASRec 0.18293; CE, L200, full)
- Hidasi & Czapp 2023: https://ar5iv.labs.arxiv.org/html/2307.14956 (RecBole ve ML-1M yok); https://github.com/hidasib/GRU4Rec (README uyarısı)
- Petrov & Macdonald 2022: https://arxiv.org/html/2207.07483 (GRU4Rec koşulmamış; T7'de Dallmann'dan kopya)
- RecBole 1.2.1 GRU4Rec: https://raw.githubusercontent.com/RUCAIBox/RecBole/v1.2.1/recbole/properties/model/GRU4Rec.yaml ; https://raw.githubusercontent.com/RUCAIBox/RecBole/v1.2.1/recbole/model/sequential_recommender/gru4rec.py
- Krichene & Rendle 2020: DOI 10.1145/3394486.3403226 (`literatur-cipa.md` §8)

## Sonuç (koşumdan SONRA doldurulur — kart üstü değiştirilmez)

- Koşumlar: `<run_id list>`
- Replikasyon kapısı: <YEŞİL/SARI/KIRMIZI, val ort ± std>
- Ölçülen: <merdiven tablosu valid; Δ_p, GA_p, tam ayrışma; oranlar; h10>
- Bulgu sınıfları: B-b <S1–S5> · B-a <uni100 / pop100> · B-c <farklı / ayırt edilemez; mekanizma testi>
- Test (tek açılış, karar girdisi değil): <…>
- Öğrenilen: <…>
