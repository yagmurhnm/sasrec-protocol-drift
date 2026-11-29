# Yazılım Manifesti — sasrec-protokol-etkisi (Faz 1, tam mod)

*yazilim-analisti, 2026-10-12. Kaynak: standart deney workspace'i (konudan-makale devri), keşif yok.
Önbellek verilmedi (cache_dir yok), yalnız bu kopya yazıldı. Deney workspace'inde hiçbir dosya değiştirilmedi.*

Kısaltmalar:
- `WS` = `/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/yzmakaleuretimskill/deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/`
- `RB` = `/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/lib/python3.9/site-packages/recbole/` (kurulu `recbole==1.2.1`, `__init__.py` `__version__ = "1.2.1"`; kod değiştirilmedi, `rakip/YAMALAR.md` yok)
- `PY` = `/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python`

Satır numaraları 2026-10-12 tarihli dosyalara aittir. Bütün sayılar **VALIDATION** sayısıdır. Test sayıları K5'te üretiliyor (§4.6).

> **GÜNCELLEME 2026-10-13 (kanit-cikarici, Faz 2 ek) — bu manifestin aşağıdaki sayıları Faz 1 anına aittir; güncel değerler kanıt defterindedir:**
> - Damgalı run: **106** (`KAY-038`, 2026-10-13 taraması; tamamı rc=0). K5 ilk test açılışı sonuna kadar **91** (`KAY-028`). Sonrası: H02 ikinci test açılışı 12 (`KAY-036`), D-2 teşhisi 3 (`KAY-037`). Faz 1'deki "49 run" sayısı eskidir.
> - `runs_kesik/`: **34** dizin (`KAY-039`); ilk açılış sonuna kadar 33 (`KAY-029`). Yeni olan `H02_P2-test_pop100_s42_kesik1`: test çıktısı yazılmadan kesilmiş, yeniden koşulmuş (`KAY-040`). Faz 1'deki "31" eskidir.
> - **H02 n=3 TAMAMLANDI** (s1234 dahil): valid P2 örnek-ort 0.1471 ± 0.0010 (`H02-001`), kural 5 KÜÇÜK ETKİ (`KRR-001`). "n=2 / makaleye giremez" ifadeleri (E3, H02 satırı, Belirsizlikler 2, G10) geçersizdir; brief 2026-10-12/13 güncellemesi H02 valid sayılarının makaleye girdiğini söyler.
> - **Test:** K5 ilk açılış 36 koşum (`runs/*-test_*`, `sonuclar/test-acilis.{md,json}`); H02_P2 **ikinci açılış** 12 koşum (`runs/H02_P2-test_*`, `sonuclar/test-acilis-h02.{md,json}`, `leaderboard-test-h02.{md,csv}`). Köprü: `varyantlar/K5_test_H02/test_degerlendir_p2.py`, analiz `varyantlar/K5_test_H02/analiz.py`, kimlik kapısı `varyantlar/K5_test_H02/kapi/`.
> - **D-2 teşhisi (test sonrası, yalnız valid + sentetik):** `varyantlar/D2_teshis/{BEKLENTI.md,teshis.py,duman/}`, `runs/D2_teshis_s{42,1234,2020}/{teshis.json,.done}`, birleşik `sonuclar/D2_teshis.json` (`D2T-*`).
> - **Karar eki:** `sonuclar/karar-ek-2026-10-13.md` (`KRR-*`; D-2 SARI, yeni bayraklar D-5, I-7, I-8).

---

## Genel Bakış

- **Konu (WS/konu.md):** 8.2 / rec-2. MovieLens-1M üzerinde SASRec (RecBole 1.2.1) ile değerlendirme protokolünün raporlanan NDCG@10 ve HR@10 değerlerine etkisi. Rakibi geçme iddiası yoktur. Bu bir analiz makalesidir (brief, K5 çıkışı B).
- **Kod tabanının yapısı:** Model kodu yazılmadı. Rakip, RecBole 1.2.1'in PyPI paketidir ve değiştirilmeden kullanıldı. Workspace'teki kod dört türe ayrılır:
  1. **Köprüler (yalnız çıkarım):** checkpoint yükler, yalnız `eval_args`'ı değiştirir ve valid'i yeniden değerlendirir. Dosyalar: `scripts/ithal_et.py`, `varyantlar/H01_ortak/degerlendir.py`, `varyantlar/H03_ortak/uni100_degerlendir.py`, `sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py`, `varyantlar/K5_test/test_degerlendir.py` (K5, yazılıyor).
  2. **Eğitim koşucuları (Colab):** `scripts/h02_egit.py` (P1/P2 bölme) ve `scripts/h03_egit.py` (L=50/200).
  3. **Orkestrasyon ve denetim:** `scripts/kosum.py` (damga sarmalayıcısı), `scripts/beklenti_kontrol.py` (aşama kapısı), `scripts/split_dogrula.py`, `scripts/muhurle_kaynak.py`.
  4. **Analiz:** `sonuclar/hata-analizi-betik/hata_kirilim.py` ve `varyantlar/H01_ortak/ikincil_analiz.py`.
  5. **Faz 1.5 eklentileri (makale için sonradan eklendi — deney-gelistirici, 2026-10-12/13):** `sonuclar/faz15-betik/` → `g1_pop100_analiz.py`, `g2_nitel_panel.py`, `k35_koken.py`, `ikincil_dogrula.py`, `h02_ikincil/`, `h03_ikincil/` (scratchpad'den kopya), `G1_G2_beklenti.md` (ön-kayıt). Mevcut kod değiştirilmedi. Ayrıntılar: `notes/eksik-kod-uygulama.md`.
- **Envanter** (`analyze_software.py`): 23 kod dosyası, 415 sonuç dosyası (csv/json/log/yaml), **0 figür**. Figürlerin hepsi makale aşamasında üretilecek.
- **`scripts/rakip_kos.py` ve `varyantlar/*/varyant_kos.py` YOK.** Sözleşmedeki bu iki yuvanın görevini şunlar üstleniyor:
  - rakip: `scripts/ithal_et.py`. Yeniden eğitim yok; önceki çalışmanın Colab T4 checkpoint'leri içe aktarıldı.
  - varyantlar: `scripts/kosum.py` + köprü/koşucu betikleri. Komutlar her `runs/<id>/config.json` → `komut` alanında birebir duruyor.
- **Damgalı koşum sayısı:** `WS/runs/` altında 49 run klasörü ve `BILDIRIM.log` var. Kesik oturumlar `WS/runs_kesik/` altında (31 klasör, kapıya girmez). Test (`*-test*`) run'ı henüz yok. *[2026-10-13: eski — 106 run, 34 kesik; yukarıdaki güncelleme kutusu, KAY-028/029/036…039]*

---

## Önerilen Yöntem

Önerilen bir model yok. "Önerilen" katkı bir **protokol duyarlılık çerçevesidir**: aynı SASRec ağırlıkları ya da aynı eğitim tarifi sabit tutulur, protokolün tek bir ekseni değiştirilir, metrik kullanıcı düzeyinde kaydedilir ve alt gruplara kırılır.

`sonuclar/karar.md` henüz yok (K5, bekleniyor). Çerçeve tanımı brief ve `orkestrasyon_durumu.md`'deki 2026-10-12 K5 kararından alındı.

### 1.1 Protokol uzayı: her eksen ve onu üreten kod yolu

| Eksen | Değerler | Değişen config / mekanizma | Üreten kod | Run'lar (valid) | Eğitim? |
|---|---|---|---|---|---|
| **E1 · Aday kümesi (değerlendirme modu)** | full / pop100 / uni100 | yalnız `eval_args.mode` (`varyantlar/{baseline_full_reeval,H01_pop100,H01_uni100}/override.yaml`) | `varyantlar/H01_ortak/degerlendir.py`. Override yalnız `eval_args` içerebilir (s.98). Tek-değişken denetimi s.129–136 (`IZINLI_FARK` s.64, aksi halde rc=6). Değerlendirme s.219 | `h01a{1,2,3}_{full,pop100,uni100}_s{42,1234,2020}` (21 run; aşama 3 = `h01a3_*`) | Hayır (aynı checkpoint) |
| **E2 · Geçmiş maskesi (full)** | maskesiz (RecBole) / maskeli | Skorlar aynı. Sıra, kullanıcının train geçmişindeki öğeler aday kümesinden çıkarılarak yeniden sayılır | `sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py`: geçmiş s.88–100 (float32 + kararlı sıralama, son 2 öğe atılır), skor yolu s.140 (`Trainer._full_sort_batch_eval`), maske s.152–153, `sira_maskeli` s.165 | Damgasız (kosum.py ile koşulmadı). Çıktı `sonuclar/hata-analizi-betik/cikti/maskeli_<run>.csv` ×9 + `maskeli_ozet.json` | Hayır |
| **E3 · Bölme** | P1 LOO (TO, group_by user) / P2 global zamansal RS 8:1:1 (TO, group_by none) | `eval_args.split` + `group_by` | `scripts/h02_egit.py`: `BASE_CONFIG` s.78–88, `P2_EVAL_ARGS` s.91–96 (gömülü; `varyantlar/H02_P2/` YOK), sızıntı sayımı s.211–218, valid değerlendirme s.239, `valid_per_sample.csv` s.266 | `H02_P2_tam_s42`, `H02_P2_tam_s2020` (**n=2**; s1234 yok) *[2026-10-13: n=3 tamamlandı, H02-013…015]* | Evet (sıfırdan, Colab) |
| **E4 · Dizi uzunluğu** | L=50 / L=200 | `MAX_ITEM_LIST_LENGTH` (`varyantlar/H03_len200/override.yaml`, `varyantlar/baseline_L50/override.yaml`) | `scripts/h03_egit.py`: config s.106, TF32 kapalı s.58–59, top-10 s.284, `preds_valid.csv` s.299, `uzunluk_tutarsiz` s.304, kovalar s.308 | `H03_len200_tam_s*`, `baseline_L50_tam_s*` (A100). Ayrıca uni100: `H03_len200_uni100_s*`, `baseline_L50_uni100_s*` | Evet (Colab A100) |
| **E5 · Zaman damgası çözünürlüğü** | float32 (RecBole) / ham saniye | Koşulmadı; yalnız ölçüldü | `scripts/veri_hazirla.py` (manifest V5-d) + `hata_kirilim.py` (`k_bag_f32`, `k_ters_sira`) | — (ham-saniye kolu **kapsam dışı**) | — |
| **E6 · Ortalama birimi** | kullanıcı-ort / örnek-ort | P2'de RecBole örnek-ortalamalı; kullanıcı-ort ikincil | `h02_egit.py` (`val_ndcg@10_kullanici_ort` s.280) | H02 run'ları | — |

### 1.2 RecBole 1.2.1 protokol-kritik satırları (kurulu paket, `RB/`)

| Davranış | Dosya:satır | Ne yapıyor |
|---|---|---|
| **Full ranking'de geçmiş maskesi yok** | `RB/data/dataloader/general_dataloader.py:184` (`class FullSortEvalDataLoader`), `:200` (`is_sequential`), `:258` (`collate_fn`), **`:288`** `return transformed_interaction, None, positive_u, positive_i` | Sıralı modelde `history_index` = `None` |
| | `RB/trainer/trainer.py:521–540` (`_full_sort_batch_eval`): **`:537`** `scores[:, 0] = -np.inf`, **`:538–539`** `if history_index is not None: scores[history_index] = -np.inf` | Yalnız padding (0) dışlanır. Geçmiş öğeler aday olarak kalır (3,706 aday) |
| **float32 zaman damgası** | `ml-1m.inter` başlığı `timestamp:float`. `RB/data/dataset/dataset.py:1806` (`build`) → `:1815`/`:1220–1224` (`_change_feat_format`) → `:2188` (`_dataframe_to_interaction`), **`:2203–2207`** `elif ftype == FeatureType.FLOAT: … new_data[k] = torch.FloatTensor(value)` | Zaman damgası float32'ye çevrilir. ~9.7e8 ölçeğinde çözünürlük 64 sn |
| TO sıralaması dönüşümden SONRA | `RB/data/dataset/dataset.py:1825–1829` (`ordering_args == "TO"` → `self.sort(by=self.time_field)`). `RB/data/dataset/sequential_dataset.py:77` (`data_augmentation`), `:100` `self.sort(by=[uid_field, time_field])` | Sıralama float32 anahtar üzerinde yapılır |
| Bağ kuralı | `RB/data/interaction.py:306` (`sort`), **`:347`** `np.argsort(key, kind="stable")` | Eşit float32 zamanlarda dosya sırası korunur |
| LOO bölme | `RB/data/dataset/dataset.py:1688–1730` (`leave_one_out`, `valid_and_test` → `leave_one_num=2`) | Sondan ikinci = valid, son = test |
| Global oran bölmesi (P2) | `RB/data/dataset/dataset.py:1623` (`split_by_ratio`), `:1845–1849` (RS + group_by none dalı) | — |
| Mod ayrıştırma | `RB/config/configurator.py:548–562` (`_set_eval_neg_sample_args`: `full` / `uni<N>` / `pop<N>`) | — |
| Sıralı modelde `repeatable` zorunlu | `RB/config/configurator.py:380–384` | — |
| **Örnekleyici seçimi** | `RB/data/utils.py:166` (`dataset.build()`), `:169–171` (`create_samplers(config, dataset, built_datasets)`; bölme ÖNCESİ tam veri), `:302–330` (`_create_sampler` → `RepeatableSampler` s.324–329) | Örnekleyici bölme öncesi tam veriyle kurulur |
| Popülerlik tüm veriden | `RB/sampler/sampler.py:399–400` (`_get_candidates_list` = `dataset.inter_feat[item_id]`), `:71–97` (`_build_alias_table`, `Counter`), `:99–120` (`_pop_sampling`) | 994,169 önek→hedef satırı (valid+test hedefleri dahil), 3,702 farklı öğe |
| Uniform aralık | `RB/sampler/sampler.py:396–397` `np.random.randint(1, self.item_num, …)` | Padding hariç tüm öğeler |
| **Geçmiş negatiflerden dışlanmaz** | `RB/sampler/sampler.py:402–408` (`get_used_ids` → boş kümeler), **`:426`** `self.used_ids = np.array([{i} for i in item_ids])` | Yalnız hedef öğe dışlanır. Örnekleme yerine koyarak yapılır |
| Negatiflerin örneklendiği an | `RB/data/dataloader/abstract_dataloader.py:180–215` (`_neg_sampling`) | collate anında, numpy global RNG ile |
| Tekrarlanan negatifler | `RB/trainer/trainer.py:542–560` (`_neg_sample_batch_eval`), **`:558`** `scores[row_idx, col_idx] = origin_scores` | Tekrarlar tek aday sayılır (etkin aday ≤101) |
| SASRec modeli | `RB/model/sequential_recommender/sasrec.py:58` (konum gömmesi `max_seq_length×hidden`), `:75–76` (CE), `:95–103` (`forward`), `:131` (CE logits), `:144–150` (`full_sort_predict`) | Varsayılanlar `RB/properties/model/SASRec.yaml:1–10` (2 katman, 2 başlık, d=64, inner 256, dropout 0.5/0.5, CE) ve `RB/properties/dataset/sample.yaml:44` (`MAX_ITEM_LIST_LENGTH: 50`) |

Kod okuma kayıtları: `WS/sonuclar/replikasyon-kapisi.md` §5 (maske), `WS/varyantlar/H01_pop100/NOT.md` (örnekleyici), `WS/sonuclar/hata-analizi.md` §3b P2 (float32), `WS/data/data_manifest.md` V5-d.

### 1.3 İstatistik bileşenleri
- **Seed kümesi:** {42, 1234, 2020}, her kolda aynı (M5). ort ± std, ddof=1.
- **Kullanıcı düzeyi yüzdelik bootstrap %95 GA:**
  - `hata_kirilim.py:28–29,84–90`: B=5,000, rng 20261012. Kullanıcı metriği önce 3 seed üzerinden ortalanır. Seed varyansı GA'ya girmez.
  - H03/H02 kartlarında B=10,000 (`H03_ikincil.json`, `H02_ikincil.json`).
- **Eşli farklar:** aynı kullanıcı, aynı seed (`hata-analizi-fark.csv`).
- **Leaderboard p-değerleri:** `leaderboard.py`, eşli t, n=3. H01 için anlamsızdır (deterministik protokol farkı; kart Sonuç notu).

---

## Mevcut Karşılaştırma Yöntemleri

### 2.1 Ebeveyn (baseline): `baseline` = `baseline_ithal_s{42,1234,2020}`
- **Tanım:** SASRec, RecBole 1.2.1 varsayılanları artı iki zorunlu override:
  - `train_neg_sample_args: None`
  - `load_col: {inter: [user_id, item_id, timestamp]}`
  - Gerekçe: saf varsayılan çalışmıyor (`data/data_manifest.md` "Saf varsayılan çalışmıyor").
- **Diğer ayarlar:** `epochs: 300`, `stopping_step: 10`, `valid_metric: NDCG@10`, `topk: [10]`. P1 = `{split: {LS: valid_and_test}, order: TO, group_by: user, mode: full}`. Filtresiz (6,040 / 3,706 / 1,000,209).
- **Eğitim:** önceki çalışma (Colab Tesla T4, torch 2.11.0+cu130, Python 3.13). Checkpoint'ler `WS/rakip/checkpoints/seed_*/SASRec-{best,last}.pth`, sha256'lar `WS/sonuclar/muhurlu/MUHUR.json`'da.
- **Yeniden değerlendirme:** `scripts/ithal_et.py` (yerel M3 Pro CPU). Valid s.144; test yalnız `test_kilitli.json`'a yazılır (s.147, s.215).
- **Replikasyon kapısı YEŞİL** (`sonuclar/replikasyon-kapisi.md`):
  - val NDCG@10 0.1426 ± 0.0012 (0.1419 / 0.1440 / 0.1420).
  - Literatür aralığı 0.0910–0.1687, tolerans ±0.007.
  - Kayıtlı ile yeniden hesaplanan arasındaki fark |0| (5 metrik × 3 seed).

### 2.2 Kollar (hepsi ebeveynden tek fark)

| Kol (varyant adı) | Ebeveynden tek fark | Kaynak README / override | Run'lar | val NDCG@10 (n=3) | Durum |
|---|---|---|---|---|---|
| `baseline_full_reeval` (H01 full) | yok (aynı mod, H01 köprüsü) | `varyantlar/baseline_full_reeval/` | `h01a3_full_s*` | 0.1426 ± 0.0012 | yeniden üretim kapısı |
| **H01 a1/a2/a3** | aşama 1 = duman (s42), aşama 2 = ön-uçuş = tam (3 seed), aşama 3 = mekanik tekrar (3 seed). Aşama 2 ve 3'ün preds dosyaları bayt bayt aynı | `hipotezler/H01.md` Sonuç | `h01a{1,2,3}_*` | — | 21/21 rc=0 |
| `H01_pop100` | `eval_args.mode` = pop100 | `varyantlar/H01_pop100/{README,NOT}.md`, `override.yaml` | `h01a3_pop100_s*` | 0.4832 ± 0.0030 (×3.39) | **ön-kayıtlı**, aralıkta |
| `H01_uni100` | `eval_args.mode` = uni100 | `varyantlar/H01_uni100/` | `h01a3_uni100_s*` | 0.6105 ± 0.0015 (×4.28) | **RETROSPEKTİF** (keşifsel etiketli) |
| Maskeli yeniden puanlama (K3.5) | full skorlar, train geçmişi aday dışı | `sonuclar/hata-analizi.md` §3 Z3, §3b P1 | 9 checkpoint (`maskeli_ozet.json`) | ebeveyn 0.1888 (×1.32; seed 0.1893 / 0.1885 / 0.1888); L50 0.1875; L200 0.1868 | damgasız, ön-kayıtsız (post-hoc) |
| `H02_P2` | bölme P1 → P2 (RS 8:1:1, group_by none), sıfırdan eğitim | `hipotezler/H02.md` (varyant klasörü yok) | `H02_P2_tam_s42` (T4), `H02_P2_tam_s2020` (T4 + A100 karışık) | 0.1474 ± 0.0011 (**n=2**, örnek-ort); kullanıcı-ort 0.1258 | **TAMAMLANMADI**: makaleye sayı GİREMEZ (brief) *[2026-10-13: eski — n=3 0.1471 ± 0.0010 (H02-001), KÜÇÜK ETKİ; test ikinci açılış H02-017…]* |
| `baseline_L50` | ebeveynle aynı ayar, A100'de yeniden eğitim (donanım-eşli kontrol, ebeveyn olamaz) | `varyantlar/baseline_L50/` | `baseline_L50_tam_s*` | 0.1421 ± 0.0027; A100−T4 −0.0005 | kontrol |
| `H03_len200` | `MAX_ITEM_LIST_LENGTH` 50 → 200 (+9,600 parametre) | `varyantlar/H03_len200/` | `H03_len200_tam_s*` | 0.1381 ± 0.0010. Δ ebeveyn −0.0046, Δ L50 −0.0041 [GA −0.0066, −0.0017]; maskeli Δ −0.0007 [−0.0035, +0.0020] | **ÖLDÜRÜLDÜ** (kural 1); "başarısız denemeler" bölümüne |
| `baseline_L50_uni100`, `H03_len200_uni100` | uni100 modu, A100 checkpoint'i | `varyantlar/H03_ortak/README.md` | `*_uni100_s*` | 0.6074 ± 0.0028 / 0.6078 ± 0.0026 (Δ +0.0005; Kang T5 +0.030) | ikincil |
| `baseline_L50_pop100`, `H03_len200_pop100` **(makale için sonradan eklendi — deney-gelistirici, Faz 1.5 G1)** | pop100 modu, A100 checkpoint'i (köprü `uni100_degerlendir.py` + `H01_pop100/override.yaml`, ikisi de değiştirilmedi) | `sonuclar/G1_pop100.md`, `sonuclar/faz15-betik/G1_G2_beklenti.md` | `*_pop100_s*` (kuyruk `faz15-g1-pop100`) | 0.4789 ± 0.0057 / 0.4755 ± 0.0033. L200−L50 kullanıcı-eşli −0.0034 [−0.0061, −0.0009] | ikincil, ön-kayıtlı (E1–E4 tuttu) |
| (geçersiz) sızıntılı zaman kesiti | önceki çalışma, LOO train ile eğitilmiş | `replikasyon-kapisi.md` §6 | içe aktarılmadı | test 0.0950 / 0.0955 | **GEÇERSİZ** (%97.6 sızıntı); başarısız denemeler bölümü |

**Duman ve ön-uçuş run'ları** (makaleye girmez, deney kaydı için):
- `baseline_duman_s2020`: 0.0706, CPU, 1 epoch. Varyant adı yanlışlıkla `baseline`.
- `H02_P2_duman_s2020`: 0.0645.
- `H02_P2_onucus_s{42,1234}`: 0.1089 / 0.1077.
- `baseline_kisa_onucus_s{42,1234}`: A100 için 0.1092 / 0.1097; T4 için `colab/h02-sonuc/runs/` altında.
- `H03_len200_duman_s2020`, `H03_len200_onucus_s*`, `baseline_L50_duman_s2020`.

**Literatür karşılaştırması (yeniden koşulmaz):**
- RecBole ile Kang & McAuley arasındaki yapısal farklar tablosu (taslaktaki Tablo 1): `WS/notlar/literatur-cipa.md` §1.
- Literatür değerleri: aynı dosyanın §2a/§2b bölümleri. Bib: `WS/notlar/references-cekirdek.bib`.

---

## Değerlendirme Metrikleri ve Çıktı Dosyaları

### 3.1 Metrikler
Valid hedef başına `sira_0` = hedeften **kesin büyük** skorlu aday sayısı (0 tabanlı). Kaynak: `degerlendir.py:196`, `h03_egit.py` s.280 civarı.

| Metrik | Tanım (tek hedefli LOO) | Notlar |
|---|---|---|
| NDCG@10 | `1/log2(sira_0+2)` (sira_0<10 ise), yoksa 0; kullanıcılar üzerinden ortalama | RecBole resmî değeri (4 ondalık). Köprüler kullanıcı-bazlı yeniden hesabı RecBole ile karşılaştırır: \|fark\| ≤ 1e-4, aksi halde rc=7 (`degerlendir.py:243–246, 307–309`) |
| HR@10 (= Recall@10, LOO'da) | `1[sira_0 < 10]` | — |
| MRR@10 | `1/(sira_0+1)` (sira_0<10 ise) | — |
| Precision@10 | HR@10/10 | raporlanmaz |
| Oran | örneklenmiş / full (NDCG) | `H01_ikincil.json` → `ozet.oran_*`; `hata-analizi-fark.csv` → `oran` |
| Negatif tanıları | `neg_gecmiste_oran`, `kullanici_gecmiste_neg_var_oran`, `neg_tekrar_oran`, `ort_aday_sayisi` | `degerlendir.py:270–276` |
| Ortalama birimi (P2) | örnek-ort (RecBole) ve `val_ndcg@10_kullanici_ort` | P1 kullanıcı-ort (6,040), P2 örnek-ort (99,416 örnek / 1,135 kullanıcı) |

**Eşit skorlar:** `esit_skor_sayisi` kaydedilir. Top-10 içinde eşit skorlu hedef sayısı 0 (`h01_tani.json` → `kullanici_bazli_kontrol`). GPU ağırlıklarının CPU skorunda 2 kullanıcıda ±1 sıra farkı var (top-10 dışında).

### 3.2 Çıktı dosyaları ve şemaları

**Koşum başına (`WS/runs/<run_id>/`, `scripts/kosum.py` sözleşmesi):**

- **`config.json`** (`kosum.py:296–302`): `run_id, varyant, seed, etiket, ebeveyn, hipotez, kuyruk, asama, kural, komut[], cwd, baslangic, makine, kaynak_turu (egitim|ithal|yeniden_degerlendirme), zorunlu_anahtar[], python, platform, sarmalayici`.
- **`.done`** (`kosum.py:353–362`): `{rc, sure_sn, bitis, metrics_var, metrics{…}, [eklenen_bos_anahtarlar], [hata]}`.
  - rc kodları: 99 = metrics.json yok, 94 = test anahtarı sızdı, 97 = GPU yok, 95 = erken durdurma, 96 = yetim.
  - **İstisna:** `H02_P2_tam_s42/.done` elle yazılmış kısa biçimde (`{"rc":0,"metrics":{"val_ndcg@10":0.1466}}`). Ayrıntı Belirsizlikler bölümünde.
- **`metrics.json`** (düz sözlük):
  - Ortak anahtarlar: `val_{ndcg,hit,recall,mrr,precision}@10`, `egitim_sure_sn, epoch_sure_sn, tepe_bellek_mb, cihaz, param_sayisi` (içe aktarım ve yeniden değerlendirme run'larında süre/bellek `null`), `en_iyi_epoch`.
  - `alt_grup`: `val_ndcg@10_gecmis_{le50,51_200,gt200}` + `n_*`. H01 köprüsünde ayrıca `hedefpop_q1..q4`.
  - H01 köprüsü: `degerlendirme_mod, degerlendirme_sure_sn, val_ndcg@10_kullanici_bazli, ort_aday_sayisi`, örneklenmiş modda negatif tanıları.
  - H02 (`h02_egit.py`): `val_ndcg@10_kullanici_ort, val_ornek_sayisi, val_kullanici_sayisi, ornek_ndcg_resmi_farki, toplam_epoch, epoch_egitim_sn, devam_sayisi, protokol, sizinti_valid, sizinti_test`.
  - H03 (`h03_egit.py`): yukarıdakilere ek olarak `uzunluk_tutarsiz, MAX_ITEM_LIST_LENGTH, paralel_kosum, tf32, amp`.
  - uni100 köprüsü: `negatif_sha256`.
  - **Hiçbir valid metrics.json'da `test_` anahtarı yok** (M4; `kosum.py:74–77` rc=94 koruması).
- **`preds_valid.csv`** (6,040 satır):
  - `baseline_ithal_*`, `H03_len200_tam_*`, `baseline_L50_tam_*`: `user_id, hedef_item_id, sira_0, esit_skor_sayisi, ndcg@10, hit@10, girdi_uzunlugu, gecmis_uzunlugu, top10_item_id` (boşlukla ayrılmış 10 token; **maskesiz** top-10).
  - `h01a*_*`: `user_id, hedef_item_id, sira_0, esit_skor_sayisi, aday_sayisi, ndcg@10, hit@10, rr@10, girdi_uzunlugu, gecmis_uzunlugu, hedef_train_pop[, neg_gecmiste, neg_benzersiz]`. **Top-10 listesi yok.**
  - `*_uni100_s*` (H03): ilk 10 sütun, `hedef_train_pop` yok.
- **`valid_per_sample.csv`** (H02, 99,416 satır): `user_id, hedef_item_id, sira_0, esit_skor_sayisi, ndcg@10, hit@10, girdi_uzunlugu`.
- **Diğer dosyalar:**
  - `h01_tani.json`: config farkı, örnekleyici açıklaması, negatif tanısı, `full_gecmis_maskesi`, popülerlik çeyrek sınırları, ortam.
  - `h03_ayrinti.json` / `h02_ayrinti.json`: `config_dict, veri_kurulum_sn, bu_oturum_fit_sn, epoch_kaydi[{epoch, egitim_sn, kayip, paralel, valid_sn, valid_ndcg@10}], cihazlar, hedef_sayilari, tf32, gecmis_maskeleme, torch, python, platform`. `epoch_kaydi` epoch başına eğitim eğrisi verisini taşır.
  - `ithal_dogrulama.json`.
  - `test_kilitli.json` (yalnız `baseline_ithal_*`): önceki test full 0.1333 / 0.1368 / 0.1329; kart ve kapı okumaz.
- **`WS/runs/BILDIRIM.log`:** BAŞLADI/BİTTİ satırları ve zamanları.

**Toplu sonuç dosyaları (`WS/sonuclar/`):**

| Dosya | Şema / içerik | Üretici |
|---|---|---|
| `leaderboard.csv` | Her run için bir satır: `run_id, varyant, seed, hipotez, ebeveyn, etiket, sure_sn, makine, bitis` + bütün metrics anahtarları (39 sütun). `H02_P2_tam_s42` YOK (kısa damga) | skill `leaderboard.py` |
| `leaderboard.md` | varyant × (n, ort ± std, min/max, Δ, p, durum). H02 satırı ve Notlar **elle** yazıldı | `leaderboard.py` + elle |
| `replikasyon.md`, `replikasyon-kapisi.md` | kapı tablosu, içe aktarım, mühür, protokol farkları (§4), maske kod okuması (§5), geçersiz deneme (§6) | `replikasyon_kapisi.py` + rakip-kurucu |
| `hata-analizi.md` | K3.5 raporu: Z1–Z6, P1–P2, H01/H03 kırılımları, önerilen kırılımlar (§5) | deney-tahlilci |
| `hata-analizi-kirilim.csv` (672 satır) | `eksen, kova, n, kol, metrik, s42, s1234, s2020, ort, std, ga95_alt, ga95_ust`. Kollar: `full_maskesiz, full_maskeli, uni100, pop100, L50_A100, L50_A100_maskeli, L200_A100, L200_A100_maskeli`. Eksenler: `k_tum, k_uzunluk, k_uzunluk3, k_kademe, k_hedefpop_q, k_zaman, k_bosluk, k_etkin, k_gecmis_top10, k_bag_f32, k_ters_sira` | `hata_kirilim.py:203` |
| `hata-analizi-fark.csv` (420 satır) | `eksen, kova, n, karsilastirma, metrik, s42, s1234, s2020, fark_ort, std, ga95_alt, ga95_ust, oran`. Karşılaştırmalar: `full_maskeli−full_maskesiz`, `uni100−full_maskesiz`, `pop100−full_maskesiz`, `L200−L50` (maskesiz ve maskeli) | `hata_kirilim.py:223` |
| `hata-analizi-kararlilik.csv` | `kol, eksen, kova, n, hit_3/3, hit_2/3, hit_1/3, hit_0/3, hit_kararsiz_orani, ndcg_kullanici_std_ort, log_sira_std_medyan` | `hata_kirilim.py:255` |
| `hata-analizi-kullanici.csv` (6,040 satır) | kullanıcı öznitelikleri (kova etiketleri, boşluk, bağ, ters sıra) + `ndcg_{full_maskesiz,full_maskeli,uni100,pop100,L50_A100,L200_A100}_ort` | `hata_kirilim.py:319` |
| `hata-analizi-betik/cikti/maskeli_<run>.csv` ×9 | `user_id, hedef_item_id, sira_maskesiz, sira_preds, sira_maskeli, gecmis_ustte, gecmis_top10, hedef_gecmiste, valid_ts, son_egitim_ts, ilk_egitim_ts` | `maskeli_yeniden_puanla.py:171` |
| `…/cikti/maskeli_ozet.json`, `ozet.json` | run başına maskesiz/maskeli NDCG/HR ve ort. geçmiş-top10; raporun tekil sayıları | aynı betikler |
| `H01_ikincil.json` | `asama, run_ids, seed{42,1234,2020: 24 alan}, ozet{seed_sirasi_*, oran_*}` | `varyantlar/H01_ortak/ikincil_analiz.py` |
| `H02_ikincil.json` | v2 (2026-10-12 23:51, n=3): `kural5, isaret_donusu, kapilar, …, seed{42,1234,2020}, denetim, ornek_dagilimi, ana, delta, …, float32_kesit_denetimi, _bootstrap` | deney-yurutucu. Analiz çekirdeğini `sonuclar/faz15-betik/h02_ikincil/analiz3.py` ve `f32_sinir.py` üretiyor (ortak alanlar birebir eşit). Anlatı/kapı anahtarları elle birleştirilmiş, betikleri yok (bkz. Belirsizlikler 9) |
| `H03_ikincil.json` | `ana{ithal,L50,L200}, delta, delta_yuvarlanmamis_*, alt_grup_full, kullanici_esli_full, uni100, sure_onucus_sirali` | deney-yurutucu. Betikler sonradan `sonuclar/faz15-betik/h03_ikincil/` dizinine kopyalandı ve yeniden üretim bayt düzeyinde aynı (`faz15-betik/ikincil_yeniden_uretim.json`) |
| `G1_pop100.json` / `.md` **(makale için sonradan eklendi — deney-gelistirici)** | `kollar{ithal,L50,L200}.seed/ort/std`, `denetim{negatif_sha256_*, aday_sayisi_*, sinama_ebeveyn_s42}`, `delta`, `kullanici_esli{L200_eksi_L50, L200_eksi_ithal, L50_eksi_ithal}{val_ndcg@10, val_hit@10, val_mrr@10}{tum, gecmis_*}{n, fark_ort, ga95}`, `baglam_diger_protokoller_L200_eksi_L50`, `beklenti_denetimi` | `sonuclar/faz15-betik/g1_pop100_analiz.py` |
| `G2_nitel_panel.csv` / `.md` **(makale için sonradan eklendi — deney-gelistirici)** | 80 satır (4 kullanıcı × {maskesiz, maskeli} × top-10): `kategori, user_id, liste, konum, item_id, film_adi, yil, tur, skor, gecmiste, hedef_mi, hedef_item_id, hedef_film_adi, hedef_sira0_maskesiz, hedef_sira0_maskeli, gecmis_ustte_d, gecmis_top10_maskesiz_g, gecmis_uzunlugu`. MD: ön-kayıtlı seçim ölçütü (seed 20261012), küme büyüklükleri, figür başlığı cümlesi | `sonuclar/faz15-betik/g2_nitel_panel.py` |
| `muhurlu/K35_MASKELI_KOKEN.json` **(makale için sonradan eklendi — deney-gelistirici)** | K3.5 maskeli çıktılarının (9 CSV + `maskeli_ozet.json` + log) sha256/mtime değerleri, üretici betik ve komut, girdi mühürleri (9/9 eşleşti), bağımsız yeniden üretim (`tum_esit: true`) | `sonuclar/faz15-betik/k35_koken.py` |
| `beklenti-<kuyruk>-asama{1,2,3}[.colab].md` | aşama kapısı raporları (h01-eval-mode, h02-p2-split, h03-len200) | `beklenti_kontrol.py` |
| `duman-h03-t4.json`, `duman-h03-yerel-cpu.json` | epoch süresi ve bellek ölçümü (T4: L50 73.6 s, L200 335.7 s, ×4.56; tepe 1,917 / 9,506 MB) | `scripts/duman_sure.py` |
| `muhurlu/{MUHUR,H02_MUHUR,H03_MUHUR}.json`, `*_kart_onkayit.md`, `kaynak/` | sha256 mühürleri, ön-kayıt kopyaları, önceki çalışma | `muhurle_kaynak.py` + içe aktarım |
| `requirements-colab{,-h02,-h03}.lock` | Colab ortam kilitleri | — |

**K5 test (ÜRETİLİYOR, paralel ajan; bu manifest yazılırken mevcut değil):**
- Beklenen dosyalar: `sonuclar/leaderboard-test.*`, `sonuclar/test-acilis.md`, `runs/*-test*`.
- Köprü `varyantlar/K5_test/test_degerlendir.py` (2026-10-12 20:08'de oluştu, 434 satır). Protokoller `full | maskeli | pop100 | uni100` (s.73–76).
- Önce valid kontrolü yapılır (`--kontrol-valid`, uyuşmazlıkta rc=9), sonra test.
- Çıktılar: `metrics.json` (`test_*` + `kontrol_valid_*`), `preds_test.csv` (`sira_maskesiz, sira_maskeli, gecmis_ustte, gecmis_top10_maskesiz, hedef_gecmiste`), `test_tani.json`.
- **Maske tanımı valid ile test arasında farklı:** valid'de maske = train öğeleri; test'te maske = train + valid öğeleri. İkisinde de hedef maskelenmez ve L penceresiyle kırpılmaz (s.14–18).
- `sonuclar/karar.md` da henüz yok.

---

## Veri Setleri

- **MovieLens-1M** (`WS/data/data_manifest.md`, `data_manifest.json`; üretici `scripts/veri_hazirla.py` + `scripts/manifest_yaz.py`):
  - Ölçek: 6,040 kullanıcı, 3,706 öğe, 1,000,209 etkileşim. Filtresiz (`[0,inf)`; 5-core değil).
  - Kaynak: RecBole atomik `data/ml-1m/ml-1m.inter`, sha256 `e943abb9…b389`. GroupLens `ratings.dat` ile satır sırası dahil birebir aynı. Resmî MD5 eşleşti.
  - İndirme: RecBole S3 adresi 403 döndü; resmî Google Drive aynası kullanıldı.
- **Yükleme:** RecBole `create_dataset` + `data_preparation`. `load_col` user/item/timestamp; rating yüklenmez. SequentialDataset önek çoğaltması 994,169 örnek üretir.
- **Bölmeler** (parmak izleri `data/splits/ml-1m_P1_LOO.json`, `ml-1m_P2_TO_RS811.json`; denetim `scripts/split_dogrula.py`, rc=3):
  - **P1 LOO:**
    - train 982,089 / valid 6,040 / test 6,040.
    - Seed'den bağımsız (3 seed'de aynı parmak izi).
    - Global zamansal sızıntı (V5-b): valid örneklerinin %99.98'inden sonra en az bir başka train etkileşimi var; ortalama pay %44.9.
  - **P2 RS 8:1:1:**
    - train 795,337 / valid 99,416 (1,135 kullanıcı, 2000-12-02 – 2000-12-30) / test 99,416 (1,206 kullanıcı, 26 ay).
    - Sızıntı (c) = 0. Ham saniyeye göre valid/test sınırında 1 örnek yanlış tarafta.
  - **P2b (TS):** bilgi amaçlı; koşulmadı.
  - **5-core:** yalnız sayıldı (3,416 öğe); koşulmadı, kapsam dışı.
- **float32 ölçümleri** (V5-d, `hata-analizi.md` P2):
  - Zaman damgalarının %98.4'ü yuvarlanıyor. Benzersiz zaman sayısı 458,455'ten 166,779'a düşüyor.
  - Kullanıcı içi ardışık çiftlerde float32 bağı %73.03.
  - Ham saniye sırasına göre valid hedefi farklı olan kullanıcı: **1,978 / 6,040 (%32.7)**. Test hedefi için 1,191.
- **Lisans:** GroupLens kullanım koşulları. Yeniden dağıtım yasak (`data/` .gitignore'da). Harper & Konstan 2015 atfı zorunlu.

---

## Çalıştırma Talimatı

Hepsi workspace kökünden çalıştırılır (`cd WS`). Uzun koşumlar (eğitim) Colab'dadır. Yerel komutların hepsi CPU üzerinde ve run başına 5 dakikanın altında sürer.

```bash
PY=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
cd /Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/yzmakaleuretimskill/deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib

# 0) Veri + manifest + split doğrulama
$PY -I scripts/veri_hazirla.py --ws . && $PY -I scripts/manifest_yaz.py --ws .
$PY -I scripts/split_dogrula.py --ws . --protokol P1_LOO          # P2 için: --protokol P2_TO_RS811

# 1) Ebeveyn içe aktarım + replikasyon kapısı (~10 s/seed)
$PY -I scripts/muhurle_kaynak.py --ws . --onceki ../../../
for s in 42 1234 2020; do
  $PY scripts/kosum.py --kok . --run-id baseline_ithal_s$s --varyant baseline --seed $s --kaynak-turu ithal \
    --hipotez K3 --asama 3 --etiket "SASRec RecBole 1.2.1 P1 LOO full, içe aktarım" \
    -- $PY scripts/ithal_et.py --seed $s --out {RUN_DIR}/metrics.json
done
$PY ../../.claude/skills/konudan-makale/scripts/replikasyon_kapisi.py --kok . --metrik val_ndcg@10 --yon max \
   --lit 0.0910 --lit-ust 0.1687 --tolerans 0.007 --kaynak "notlar/literatur-cipa.md §3.1"

# 2) H01 protokol merdiveni (aynı ağırlık; full ~10 s, uni100/pop100 ~55–69 s / run)
for kol in baseline_full_reeval:full H01_uni100:uni100 H01_pop100:pop100; do V=${kol%%:*}; M=${kol##*:}
  for s in 42 1234 2020; do
    $PY scripts/kosum.py --kok . --run-id h01a3_${M}_s$s --varyant $V --seed $s --kaynak-turu yeniden_degerlendirme \
      --hipotez H01 --ebeveyn baseline_ithal_s$s --kuyruk h01-eval-mode --asama 3 --etiket "H01 $M" \
      -- $PY varyantlar/H01_ortak/degerlendir.py --override varyantlar/$V/override.yaml --seed $s --out {RUN_DIR}/metrics.json
  done; done
$PY scripts/beklenti_kontrol.py --kok . --kuyruk h01-eval-mode --asama 3
$PY varyantlar/H01_ortak/ikincil_analiz.py 3            # -> sonuclar/H01_ikincil.json

# 3) H03 ikincil uni100 (A100 checkpoint'leri; L50 ~53 s, L200 ~213 s / run)
for R in baseline_L50 H03_len200; do for s in 42 1234 2020; do
  $PY scripts/kosum.py --kok . --run-id ${R}_uni100_s$s --varyant ${R}_uni100 --seed $s --kaynak-turu yeniden_degerlendirme \
    --hipotez H03 --ebeveyn ${R}_tam_s$s --kuyruk h03-uni100 --asama 3 --etiket "H03 ikincil uni100" \
    -- $PY varyantlar/H03_ortak/uni100_degerlendir.py --ckpt ckpt/${R}_tam_s$s/SASRec-best.pth --cfg runs/${R}_tam_s$s/h03_ayrinti.json \
       --override varyantlar/H01_uni100/override.yaml --muhur sonuclar/muhurlu/H03_MUHUR.json --seed $s --out {RUN_DIR}/metrics.json
done; done

# 4) Geçmiş-maskeli yeniden puanlama (9 checkpoint, toplam ~2 dk CPU) + kırılımlar (~20 s)
$PY sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py --tmp <scratch_dizini>
$PY -I sonuclar/hata-analizi-betik/hata_kirilim.py

# 4b) Faz 1.5 (makale için sonradan eklendi — deney-gelistirici; yalnız valid, CPU)
#  G1 pop100: L50 ~75 s, L200 ~215 s / run (CPU başka işle paylaşılmazsa)
for R in baseline_L50 H03_len200; do for s in 42 1234 2020; do
  $PY scripts/kosum.py --kok . --run-id ${R}_pop100_s$s --varyant ${R}_pop100 --seed $s --kaynak-turu yeniden_degerlendirme \
    --hipotez H03 --ebeveyn ${R}_tam_s$s --kuyruk faz15-g1-pop100 --asama 3 --etiket "Faz1.5 G1" \
    -- $PY varyantlar/H03_ortak/uni100_degerlendir.py --ckpt ckpt/${R}_tam_s$s/SASRec-best.pth --cfg runs/${R}_tam_s$s/h03_ayrinti.json \
       --override varyantlar/H01_pop100/override.yaml --muhur sonuclar/muhurlu/H03_MUHUR.json --seed $s --out {RUN_DIR}/metrics.json
done; done
$PY sonuclar/faz15-betik/g1_pop100_analiz.py                       # -> sonuclar/G1_pop100.{json,md}
$PY sonuclar/faz15-betik/g2_nitel_panel.py --tmp <scratch>         # -> sonuclar/G2_nitel_panel.{csv,md} (~30 s)
$PY sonuclar/faz15-betik/k35_koken.py --yeniden-uret --tmp <scratch>   # -> sonuclar/muhurlu/K35_MASKELI_KOKEN.json (~2-5 dk)
$PY sonuclar/faz15-betik/ikincil_dogrula.py --tmp <scratch>        # -> sonuclar/faz15-betik/ikincil_yeniden_uretim.json (~20 s)

# 5) Eğitim (Colab; yerelde KOŞULMAZ). Komutlar runs/<id>/config.json -> komut alanında birebir duruyor:
#   H02:  python scripts/h02_egit.py --ws <WS> --protokol P2 --seed <s> --epochs 300 --ckpt-dir ckpt/H02_P2_tam_s<s> --out-dir {RUN_DIR} --gpu-zorunlu
#   H03:  python scripts/h03_egit.py --ws <WS> --L {50|200} --seed <s> --epochs 300 --ckpt-dir ckpt/<run> --out-dir {RUN_DIR} --gpu-zorunlu --paralel N
#   (kosum.py --zorunlu-anahtar epoch_sure_sn tepe_bellek_mb ile sarmalanır; defterler colab/h02-p2-bolme.ipynb,
#    colab/h03-len200-a100.ipynb; paket üreticileri scripts/h02_defter_yap.py, scripts/h03_defter_yap.py)

# 6) Durum / kapı
$PY scripts/kosum.py --kok . durum
$PY scripts/beklenti_kontrol.py --kok . --kuyruk h03-len200 --asama 3
```

**Ortam:**
- Yerel: macOS arm64 (M3 Pro), Python 3.9.6, torch 2.8.0 CPU, recbole 1.2.1, numpy 1.26.4, pandas 2.3.3 (`env/ortam-yerel.md`, `env/requirements.lock`).
- Colab: Python 3.13, torch 2.11.0+cu130, recbole 1.2.1 `--no-deps`, NumPy-2 takma ad yaması ve `torch.load(weights_only=False)` (yama defterde, rakip kodunda değil).
- Determinizm:
  - `PYTHONHASHSEED`: köprülerde 0, eğitim koşucularında seed değeri.
  - `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `reproducibility: True`.
  - H03'te TF32/AMP kapalı.

---

## Donanım ve Süre Kayıtları

| İş | Donanım | Ölçülen süre / kaynak |
|---|---|---|
| Baseline eğitimi (önceki çalışma, 3 seed) | Colab T4 | Makine ölçümü yok. Ekran görüntülerinden ~99–110 s/epoch, 53+61+66 epoch, **~5–5.5 GPU-saat (tahmin)**. metrics.json'da `egitim_sure_sn` = null (`rakip/KURULUM.md`) |
| İçe aktarım (3 run) | M3 Pro CPU | ~10 s/run |
| H01 (21 run) | M3 Pro CPU | ~16 dk duvar saati, 0 GPU |
| H02 ön-uçuş | T4 | 79.0 / 79.1 s/epoch; 3 epoch |
| H02 tam s42 | T4 | 103 epoch, `egitim_sure_sn` 8,182, 76.8 s/epoch eğitim, 1,918 MB |
| H02 tam s2020 | T4 (epoch 0–75) + A100-40GB (76–147) | 148 epoch, 9,257 s; devam 3 |
| H02 toplam | — | ≈5.35 saat epoch toplamı (alt sınır). s1234 tamamlanırsa ≈7.4–8.7 sa, kart üst sınırı 7.0 (kullanıcı aşımı onayladı) |
| H03 T4 dumanı | T4 | L50 73.6 s, L200 335.7 s/epoch (×4.56) → bütçe kapısı İHLAL → A100'e geçildi |
| H03 tam (6 koşum eşzamanlı) | A100-SXM4-80GB | ≈6.1 sa duvar (aşama 1+2: 0.36 sa, tam: 5.73 sa). Ön-uçuşta epoch L50 51–53 s, L200 85–86 s (×1.65). Tepe bellek 1,918 / 9,507 MB. Devam 1–3 |
| H03 uni100 (6 run) | M3 Pro CPU | 53 / 213 s per run |
| Maskeli yeniden puanlama | M3 Pro CPU | 9 checkpoint, ~2 dk |
| hata_kirilim.py | M3 Pro CPU | ~20 s |

**Bütçe:** başlangıçta ~20 GPU-saat, 2026-10-09'da ~30'a uzatıldı. 6 tur sınırı vardı; fiilen **1 tur** (H01–H03) koşuldu (`konu.md`, `orkestrasyon_durumu.md`).

---

## Belirsizlikler/Eksikler

1. **Test kilidi:** K5'te tek açılış planlandı (baseline + H03 kolları; 4 protokol). Bu manifest yazılırken test run'ı yoktu, köprü yeni oluşturulmuştu (**üretiliyor**). Daha önceki test temasları:
   - `ithal_et.py` test full'ü `test_kilitli.json`'a yazdı (önceki raporla tutarlılık için; kartlar okumadı).
   - Önceki çalışmanın test uni100 değeri 0.5780 orkestra dışında ölçülmüştü.
   - H02 testi s1234'ten sonra **ikinci, ayrı bir açılış** olacak; makalede beyan edilmeli (brief).
2. **H02 n=2:** *[2026-10-13: çözüldü — s1234 tamamlandı, n=3; s42 damgası şef tarafından yeniden kuruldu (I-5)]* `H02_P2_tam_s1234` tamamlanmadı (karantina `runs_kesik/H02_P2_tam_s1234_kesik4`). Ayrıca:
   - `H02_P2_tam_s42/.done` elle üzerine yazılmış. 0.1466 değeri metrics.json ve BILDIRIM ile tutarlı, ama `leaderboard.py` bu run'ı atlıyor ve `leaderboard.csv`'de yok.
   - s2020 karışık donanımda eğitildi (T4 + A100).
   - Aşama 3 kapısı İHLAL.
   - Kullanıcının "0.1467 ± 0.0015" özeti doğrulanamadı.
   - **Brief gereği H02 sayısı makaleye giremez.**
3. **Ön-kayıt durumu:**
   - uni100 kolu RETROSPEKTİF (keşifsel).
   - Maskeli ve alt grup kırılımları post-hoc (K3.5); ön-kayıtlı değil.
   - Ön-kayıtlı olanlar: pop100, H02, H03.
   - Kart mtime'ları günlükte kayıtlı (`gunluk/deney-gunlugu.md` Kayıt notları).
4. **Seed sayısı 3**, her kolda {42, 1234, 2020}. GA'lar seed varyansını içermez. H03 A100 L50 kolunun seed std'si (0.0027) T4'ün yaklaşık iki katı. Kullanıcıların %9.6'sının hit durumu seed'e göre değişiyor.
5. **Karışık donanım:**
   - Ebeveyn T4'te eğitildi.
   - H03 kolları A100'de (donanım-eşli kontrol: Δ −0.0005).
   - H02'de s42 T4, s2020 T4+A100.
   - Bütün değerlendirmeler CPU'da (bit düzeyinde aynı; 2 kullanıcıda ±1 sıra, top-10 dışında).
6. **Maskeli değerlendirme damgasız:** `maskeli_yeniden_puanla.py` kosum.py ile koşulmadı (`.done`/`config.json` yok). Kanıt zinciri CSV ve `maskeli_ozet.json` üzerinden kurulur. **Güncelleme (Faz 1.5, deney-gelistirici):** köken dosyası `sonuclar/muhurlu/K35_MASKELI_KOKEN.json` yazıldı. Çıktılar değiştirilmemiş betikle bağımsız olarak yeniden üretildi ve 10 dosyanın hepsi bayt düzeyinde aynı çıktı. Girdi checkpoint'lerinin 9'u da mühürle eşleşti. Damga yine yok, ama artık yeniden üretilebilirlik kanıtı var. Valid maskesi train öğeleri, test maskesi train+valid öğeleri (K5 köprüsü); makalede tanım bu farkla birlikte yazılmalı.
7. **0.1888 (maskeli)** literatür üst ucunu (0.1687) aşıyor. Yalnız protokol farkı olarak sunulmalı, SOTA olarak sunulamaz (brief).
8. **RecBole örneklenmiş modları literatür tanımından farklı:** geçmiş dışlanmıyor, yerine koyarak örnekleme yapılıyor, pop100 popülerliği tüm veriden (valid+test hedefleri dahil) sayılıyor. Kang & McAuley uni100 ise eğitim öğelerini dışlıyor (`literatur-cipa.md` §1). Kang ile doğrudan kıyas bu yüzden protokol uyuşmazlığı taşıyor.
9. **Analiz betikleri (Faz 1.5'te kısmen kapatıldı):** betikler scratchpad'den `sonuclar/faz15-betik/h0{2,3}_ikincil/` dizinlerine değiştirilmeden kopyalandı. Denetim: `faz15-betik/ikincil_dogrula.py` → `ikincil_yeniden_uretim.json`.
   - **H03_ikincil.json:** bayt düzeyinde yeniden üretildi.
   - **H02_ikincil.json:** analiz çekirdeği `analiz3.py` ile yeniden üretiliyor. 12 anahtarın 11'i birebir eşit. `ana` anahtarında ortak alanlar eşit; betik bir alan fazla üretiyor ve bu alan dosyadan çıkarılmış. `float32_kesit_denetimi.olcum` için de ortak alanlar eşit. Buna karşın 12 anlatı/kapı anahtarının (`kural5, isaret_donusu, kapilar, butce, donanim, s42_damga, v1_*` …) üretici betiği **yok**: bunlar elle birleştirilmiş. Makalede H02 sayısı zaten kullanılmıyor (brief).
10. **Leaderboard elle düzeltildi:** `leaderboard.md`'deki H02 satırı ve Notlar elle yazıldı. `leaderboard.py` aşama filtrelemiyor. Yeniden koşulursa H02_P2 yanlış hesaplanır (kuru koşumda n=3, 0.1216).
11. **Varyant adı çakışmaları:** `baseline_duman_s2020` varyant adı olarak `baseline` taşıyor. `baseline_kisa` adı H02'de (T4) ve H03'te (A100) ayrı run'lar için kullanıldı.
12. **Kart ile kod arasında uyuşmazlık:** H02 kartı `varyantlar/H02_P2/override.yaml` diyor, ama bu dosya yok; P2 ayarı `h02_egit.py:91` içine gömülü.
13. **Deney günlüğü güncel değil:** `gunluk/deney-gunlugu.md` yalnız tur 0 ve H01 satırlarını içeriyor. H02, H03, K3.5 ve K5 satırları ile bütçe sayacı güncellenmemiş. Bu bilgiler şimdilik `orkestrasyon_durumu.md` ve kartların Sonuç bölümlerinde.
14. **Kayıt açıkları:**
    - Seed 42 checkpoint'inin kökeni (Drive zip tarihleri) doğrulanmadı.
    - Colab'daki aşama 1/2 kapı raporları tam aşamadan sonra damgalanmış (yerel tekrar aynı sonucu verdi; şeffaflık notu).
    - Zip DOS mtime kayması açıklanamadı.
15. **Kapsam dışı kartlar:**
    - ham-saniye (float64) bölme kolu
    - 5-core
    - H03b (L=100)
    - H04 (ikinci model: GRU4Rec/Pop)
    - negatif sayısı taraması (uni50/500/1000)
    - H02 ablasyonları (a)/(b)/(c)
    - dropout etkileşimi
16. **Katalog çıpası:** "0.350 NDCG@10" doğrulanamadı; hedef olarak kullanılmaz (`literatur-cipa.md` §0).

---

## Eksikler (boşluk analizi; taslak figür/tablo planına göre)

| # | Taslaktaki öğe | Hazır olan | Eksik | Maliyet tahmini |
|---|---|---|---|---|
| G1 ✔ (valid pop100 tamamlandı: `sonuclar/G1_pop100.*`, deney-gelistirici Faz 1.5) | **Tablo 2 / Şekil 1 test sütunları** (kol × 4 protokol, valid+test) | Valid tarafı tam: full/maskeli/pop100/uni100 ebeveyn için; L50/L200 için full/maskeli/uni100 | Test: K5 **üretiliyor**. Valid'de **pop100 yalnız ebeveyn için var**; L50/L200 pop100 valid run'ı yok | pop100 valid ×6 run CPU (~1–4 dk/run, köprü hazır: `uni100_degerlendir.py` + `H01_pop100/override.yaml`) |
| G2 ✔ (veri hazır: `sonuclar/G2_nitel_panel.*`; figür betiği Faz 2/4'te yazılacak) | **Nitel panel** (kullanıcı başına maskesiz ve maskeli top-10) | Maskesiz top-10: `preds_valid.csv` → `top10_item_id` (ebeveyn, L50, L200). Film adları `data/ml-1m/ml-1m.item`'da | **Maskeli top-10 listesi hiçbir yerde kaydedilmedi** (maskeli CSV'de yalnız sayılar var; K5 `preds_test.csv`'de de yok). Panel betiği ve kullanıcı seçim kuralı yok | Küçük betik: seçilen kullanıcılar için maskeli top-k (CPU, saniyeler), ardından tablo/figür betiği |
| G3 | **Şekil 2** (alt grup × protokol şişme ısı haritası) | **Valid için hazır:** `hata-analizi-fark.csv` (`oran` sütunu; 11 eksen × uni100/pop100/maskeli) | Figür betiği yok. Test karşılığı için K5 `preds_test.csv` üzerinde `hata_kirilim.py` muadili gerekir | Figür betiği; test kırılımı için betik uyarlaması (CPU, ~20 s) |
| G4 | **Şekil 3** (geçmiş kovalarında L50 ve L200, maskesiz/maskeli) | Hazır: `hata-analizi-kirilim.csv` (`k_uzunluk`, `k_uzunluk3` × `L50_A100[_maskeli]`, `L200_A100[_maskeli]`) ve `hata-analizi-fark.csv` | Yalnız figür betiği | yok |
| G5 | **Tablo 1** (RecBole ve Kang protokol farkları) | `notlar/literatur-cipa.md` §1 + `replikasyon-kapisi.md` §4 + `H01_pop100/NOT.md` | Yok (metin derlemesi) | — |
| G6 | **Tablo 3** (replikasyon kapısı) | `sonuclar/replikasyon.md`, `replikasyon-kapisi.md` | Yok | — |
| G7 | **Deney kaydı bölümü** (kart sayısı, tur, GPU-saat, kuyruk/koşum id'leri, devam sayıları) | Dağınık halde: `.done` damgaları, `BILDIRIM.log`, kart Sonuç bölümleri, `orkestrasyon_durumu.md` | **Bütçe/tur eğrisi verisi yok** (fiilen tek tur var). Günlük güncel değil. Koşum × donanım × GPU-saat × devam sayısı tablosunu üreten betik yok | `runs/*/config.json` + `.done` + `*_ayrinti.json` üzerinden bir toplama betiği (saniyeler) |
| G8 | Eğitim eğrisi (isteğe bağlı) | `epoch_kaydi` (H02/H03, epoch başına valid NDCG ve kayıp) | Ebeveyn T4 eğrisi workspace'te yok (yalnız önceki çalışmanın PDF/ekran görüntüleri) | — |
| G9 | **Ablasyon** (Q1 beklentisi) | Kazanan varyant olmadığı için `ablasyon.csv` yok. Ablasyon rolünü protokol merdiveni üstleniyor (aynı ağırlık, tek eksen değişimi) | İsteğe bağlı ucuz ayrıştırmalar: (a) **Kang-uyumlu örneklenmiş protokol** (uni100/pop100, kullanıcı geçmişi negatiflerden dışlanmış; RecBole ile literatür tanım farkını ölçer); (b) negatif sayısı doz-yanıtı (uni50/500/1000). İkisi de yalnız değerlendirme. **Kullanıcı onayı gerekir** (kapsam/protokol değişikliği) | CPU, yeniden eğitim yok, ~1 dk/run |
| G10 | Bulgu 5 (H02) | n=2 | s1234 (Colab) + H02 test açılışı | kullanıcıda *[2026-10-13: kapandı — n=3 valid + ikinci test açılışı yapıldı]* |
| G11 | `sonuclar/karar.md` | — | K5 çıktısı bekleniyor | şefte |
| G12 | Figürlerin tamamı | — | Workspace'te 0 figür var; hepsi Faz 2/4'te üretilecek | — |

**Orkestratörün kullanıcıya sorması önerilen konular:**
- G1: L50/L200 pop100 valid run'ları eklensin mi? Şekil 1'de 4 protokol × 3 kol isteniyorsa gerekli.
- G2: Maskeli top-10 nitel panel betiği yazılsın mı?
- G9(a): Kang-uyumlu örneklenmiş protokol kolu açılsın mı? Protokol değişikliği olduğu için kullanıcı onayı şart.
