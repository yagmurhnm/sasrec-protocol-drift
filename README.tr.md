<div align="center">

# Aynı Ağırlıklar, Dört Protokol

**RecBole SASRec'in MovieLens-1M'deki NDCG@10 değerinin değerlendirme protokolüne duyarlılığı**

[English](README.md) · **Türkçe**

[![Lisans: MIT](https://img.shields.io/badge/lisans-MIT-blue.svg)](LICENSE)
![RecBole 1.2.1](https://img.shields.io/badge/RecBole-1.2.1-informational)
![PyTorch 2.8 / 2.11](https://img.shields.io/badge/PyTorch-2.8%20de%C4%9Ferlendirme%20%C2%B7%202.11%20e%C4%9Fitim-informational)
![Veri: MovieLens-1M](https://img.shields.io/badge/veri-MovieLens--1M-informational)
![Ön-kayıt](https://img.shields.io/badge/%C3%B6n--kay%C4%B1t-sha256%20m%C3%BCh%C3%BCrl%C3%BC-success)

</div>

Bu depo, aşağıdaki makalenin kodunu, yapılandırmalarını, ön-kayıt belgelerini, checkpoint'lerini ve kullanıcı
düzeyindeki sonuçlarını içerir:

> Y. B. Tuğcu, U. Asıl. *Aynı Ağırlıklar, Dört Protokol: RecBole SASRec'in MovieLens-1M'deki NDCG@10 Değerinin
> Değerlendirme Protokolüne Duyarlılığı.* Makale, henüz yayımlanmadı.

<p align="center">
  <img src="docs/figures/tr/fig1_protocol_ladder.svg" width="100%"
       alt="Çubuk grafik. Aynı SASRec checkpoint'leri test NDCG@10'da tam sıralamada 0.1343, geçmiş maskeli 0.1808, 100 popüler negatifle 0.4550, 100 rastgele negatifle 0.5780 alıyor. Aynı eksende, dizi uzunluğunun ön-kayıtlı 50'den 200'e değişimi tam sıralama değerini -0.0051 oynatıyor; bu, protokol farkından yaklaşık 87 kat küçük.">
</p>

## Tek paragrafta

SASRec, RecBole 1.2.1'in varsayılan yapılandırmasıyla, filtrelenmemiş MovieLens-1M üzerinde (6,040 kullanıcı,
3,706 öğe, leave-one-out bölmesi) üç seed ile (42, 1234, 2020) eğitildi. Ardından checkpoint'ler **donduruldu**
ve dört değerlendirme protokolüyle yeniden puanlandı. Modelde hiçbir şey değişmedi, ama raporlanan test NDCG@10
değeri **0.1343 ile 0.5780 (×4.30)** arasında değişiyor. Kıyas için: çalışmadaki tek ön-kayıtlı *model*
değişikliği (en uzun dizi uzunluğu 50 → 200) tam sıralama test NDCG@10'unu **−0.0051** oynattı. Yani protokol
seçimi sayıyı bu model değişikliğinin yaklaşık **87 katı** kadar oynatıyor.

## Bir bakışta temel bulgular

| # | Bulgu | Sayı | Durum |
|---|---|---|---|
| 1 | Aynı checkpoint'ler, dört protokol: test NDCG@10 | 0.1343 → 0.1808 → 0.4550 → 0.5780 | ön-kayıtlı¹ |
| 2 | Ön-kayıtlı L = 50 → 200, tam sıralama, test | −0.0051 [−0.0074, −0.0028], seed-eşli *p* = 0.073 | ön-kayıtlı, **öldürüldü** |
| 3 | Protokol farkı ÷ model değişikliği | 0.4437 / 0.0051 ≈ **87 kat** | türetilmiş |
| 4 | Bağımsız eğitilmiş üç kol, aynı protokol | en fazla 0.0069 ayrışıyor | ön-kayıtlı¹ |
| 5 | L200 − L50 farkının işareti tam sıralama ile uni100 arasında dönüyor (test) | −0.0051 ve +0.0016 [−0.0008, +0.0040] | ön-kayıtlı |
| 6 | Kullanıcı alt gruplarında örneklenmiş/tam oranı (uni100, doğrulama) | ×3.18 ile ×12.84 arası | keşifsel |
| 7 | Global zamansal bölme (P2) ve leave-one-out (P1), test | −0.0436 [−0.0520, −0.0350]; büyük kısmı popülasyon etkisi | ön-kayıtlı (full) |
| 8 | RecBole zaman damgalarını float32 olarak saklıyor | %98.4'ü yuvarlanıyor; kullanıcıların %32.7'sinin doğrulama hedefi değişirdi | ölçüm |

¹ Post-hoc eklenen geçmiş maskeli protokol ve ebeveyn kolun uni100 değeri hariç; bu değer hipotez kartı
yazılmadan önce ölçülmüştü (keşifsel). Makale tablolarının her satırı ön-kayıt durumunu taşır; bkz.
[Ön-kayıt ve mühürler](#ön-kayıt-ve-mühürler). Köşeli parantezler kullanıcı düzeyinde %95 bootstrap güven
aralığıdır ve seed varyansını içermez; *p* değerleri seed-eşlidir (*n* = 3), betimseldir ve çoklu karşılaştırma
düzeltmesi yapılmamıştır.

## Sonuçlar

### 1 · Protokol merdiveni (aynı ağırlıklar)

| Protokol | Neyin içinde sıralanıyor | Test NDCG@10 (ort. ± std, 3 seed) | × full |
|---|---|---|---|
| **full** | 3,706 öğenin tamamı; geçmişteki öğeler aday kümesinde kalır (RecBole varsayılanı) | 0.1343 ± 0.0021 | ×1 |
| **maskeli**ᴾᴴ | kullanıcının hedeften önce etkileşime girdiği öğeler hariç tüm öğeler (hedefin kendisi kalır) | 0.1808 ± 0.0014 | ×1.35 |
| **pop100** | hedef + popülerliğe göre, yerine koyarak çekilen 100 negatif (ortalama 97.2 farklı aday) | 0.4550 ± 0.0015 | ×3.39 |
| **uni100**ᴷ | hedef + tekdüze, yerine koyarak çekilen 100 negatif (ortalama 99.7 farklı aday) | 0.5780 ± 0.0021 | ×4.30 |

Ebeveyn kol (T4, L = 50). ᴾᴴ post-hoc, ᴷ keşifsel. Üç kolun doğrulama, HR@10 ve MRR@10 değerleri:
[`tab_merdiven.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_merdiven.tex),
[`tab_merdiven_hr_mrr.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_merdiven_hr_mrr.tex);
makinece okunur hâli: [`merdiven.csv`](makale_workspace/sasrec-protokol-etkisi/evidence/merdiven.csv).

Özgün SASRec değerlendirmesi (Kang ve McAuley, 2018: tekdüze negatifler, eğitim öğeleri negatiflerden
dışlanır) aynı checkpoint'lerde doğrulamada daha da yüksek bir değer verir: RecBole uni100'ün 0.6105'ine karşı
0.6403 (+0.0297 ± 0.0011, 3/3 seed).

### 2 · Üç kol: seviyeyi eğitim koşumu değil protokol belirliyor

<p align="center">
  <img src="docs/figures/tr/fig2_three_arms.svg" width="100%"
       alt="Bağımsız eğitilmiş üç SASRec kolunun (T4'te L 50 ebeveyn, A100'de L50, A100'de L200) dört protokoldeki test NDCG@10 değerleri. Her protokolde üç çubuk neredeyse eşit; protokoller arasında yaklaşık 0.13'ten 0.58'e çıkıyor.">
</p>

| Test NDCG@10 | full | maskeli | pop100 | uni100 |
|---|---|---|---|---|
| Ebeveyn (T4, L = 50) | 0.1343 | 0.1808 | 0.4550 | 0.5780 |
| L50 (A100) | 0.1341 | 0.1780 | 0.4520 | 0.5751 |
| L200 (A100) | 0.1290 | 0.1758 | 0.4481 | 0.5767 |

Ön-kayıtlı H03 hipotezi, L = 200'ün doğrulama NDCG@10'unu +0.007 ile +0.026 arasında *artırmasını* bekliyordu
(literatür: Kang ve McAuley 2018; Klenitskiy ve Vasilev 2023). Değer doğrulamada 0.0041, testte 0.0051 düştü ve
kartın öldürme kuralı hipotezi sonlandırdı. uni100'de aynı fark pozitife döner (+0.0016, aralık 0'ı kapsar).
Yani bir model karşılaştırmasının işareti protokole bağlı olabilir.

### 3 · Şişme her kullanıcı grubunda aynı değil

<p align="center">
  <img src="docs/figures/tr/fig3_subgroup_inflation.svg" width="100%"
       alt="Dokuz kullanıcı alt grubunda örneklenmiş doğrulama NDCG@10'unun tam sıralamaya oranı. 100 rastgele negatifle oran, hedefi geçmişteki 3–9 öğeyle aynı float32 zaman damgasını paylaşan kullanıcılarda 3.18, son geçmiş öğesi hedeften 30 günden fazla önce olan kullanıcılarda 12.84. Nadir hedeflerde 6.55, popüler hedeflerde 3.93.">
</p>

Örneklenmiş metrikler en çok zayıf alt grupları şişiriyor: öğe kuyruğundan gelen hedefler (popüler öğelerdeki
×3.93'e karşı ×6.55), hedefi son etkileşiminden 30 günden fazla sonra gelen kullanıcılar (×12.84) ve geç
tarihli doğrulama hedefleri (×7.49). Bu yüzden alt gruplar arasındaki karşılaştırmalar ve farklı alt gruplarda
güçlü modellerin karşılaştırması örneklenmiş bir protokolde değişebilir. Test kümesinde şişme sırası 4/4
kontrolde korunuyor ([`tab_altgrup.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_altgrup.tex)).
Bu analiz keşifseldir.

### 4 · Başka bir bölme: leave-one-out ve global zamansal

<p align="center">
  <img src="docs/figures/tr/fig4_split.svg" width="100%"
       alt="Tam sıralama NDCG@10. Doğrulama: P1 leave-one-out 0.1426, P2 global zamansal örnek ortalaması 0.1471, P2 kullanıcı ortalaması 0.1261. Test: P1 0.1343, P2 örnek ortalaması 0.0907, P2 kullanıcı ortalaması 0.0819.">
</p>

H02'de SASRec global zamansal 8 : 1 : 1 bölmesinde (P2) yeniden eğitildi. Doğrulamada leave-one-out'a göre örnek
ortalamalı fark +0.0045 [−0.0053, +0.0141] çıktı; ön-kayıtlı |Δ| ≥ 0.01 iddiası **desteklenmedi**. Testte fark
−0.0436 [−0.0520, −0.0350]. Bu farkın büyük kısmı *kimin* değerlendirildiğinden geliyor: P2 yalnız son zaman
dilimindeki 1,206 aktif kullanıcıyı puanlıyor. Leave-one-out modelinin kendisi de bu kullanıcılarda 0.0681,
diğerlerinde 0.1508 alıyor (popülasyon bileşeni −0.0662). Dolayısıyla bu fark model ya da bölme kalitesinin bir
ölçüsü değil ([`tab_h02.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_h02.tex)).

### 5 · Sayıyı oynatan daha küçük ayrıntılar

<details>
<summary><b>RecBole 1.2.1'de float32 zaman damgaları</b></summary>

| MovieLens-1M'de ölçüm | Değer |
|---|---|
| float32 dönüşümüyle değişen zaman damgası (en büyük kayma) | %98.4 (32 sn) |
| Benzersiz zaman: ham saniye → float32 | 458,455 → 166,779 |
| Kullanıcı içi ardışık çiftlerde eşit zaman: saniye / float32 | %53.21 / %73.03 |
| float32 bağı içinde ham saniyesi azalan çift | %25.9 |
| Ham saniyeyle doğrulama hedefi değişecek kullanıcı | 1,978 / 6,040 (%32.7) |
| Ham saniyeyle test hedefi değişecek kullanıcı | 1,191 / 6,040 (%19.7) |

Kaynak: [`tab_float32.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_float32.tex).
</details>

<details>
<summary><b>Özgün SASRec ve RecBole 1.2.1 varsayılanları</b></summary>

| Boyut | Özgün (Kang ve McAuley) | RecBole 1.2.1 (bu çalışma) |
|---|---|---|
| Kayıp | BCE, adım başına 1 negatif | CE (tam katalog softmax) |
| *d* / blok / başlık | 50 / 2 / 1 | 64 / 2 / 2 |
| Dropout / en uzun dizi *L* | 0.2 / 200 | 0.5 / 50 |
| Öğrenme oranı / batch | 0.001 / 128 | 0.001 / 2048 |
| Model seçimi | sabit epoch, en iyi model seçimi yok | doğrulama NDCG@10, erken durdurma (10) |
| Değerlendirme | uni100, eğitim öğeleri aday değil | full: 3,706 aday, geçmiş maskelenmez |

Kaynak: [`tab_protokol_farklari.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_protokol_farklari.tex).
</details>

<details>
<summary><b>İkinci model (GRU4Rec), yalnız betimsel</b></summary>

GRU4Rec (RecBole varsayılanları) aynı doğrulama merdiveninden geçirildi. Replikasyon kapısı **kırmızı** yandı
(0.1822, kartın üst sınırı 0.1788'in üstünde). Bu yüzden hiçbir karar kuralı uygulanmadı ve test kümesi hiç
açılmadı. Betimsel olarak GRU4Rec her protokolde SASRec L50'nin önünde, ama fark tam sıralamada +0.0401 iken
pop100'de yalnız +0.0163. GRU4Rec'in pop100/full oranı ×2.72, SASRec'inki ×3.37.
Kaynak: [`tab_ek_gru4rec.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_ek_gru4rec.tex).
</details>

<details>
<summary><b>Replikasyon kapısı ve başarısız denemeler</b></summary>

Ebeveyn checkpoint'ler, hiçbir hipotez koşulmadan önce replikasyon kapısından geçti: doğrulama NDCG@10
0.1426 ± 0.0012, yeniden puanlamada üç seed'de de kayıtlı değerden fark 0.0000; test değeri 0.1343, literatür
aralığı 0.0910–0.1687 etrafında önceden sabitlenmiş [0.084, 0.1757] bandının içinde
([`tab_replikasyon.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_replikasyon.tex)).
Önceki keşifsel veya kapsam dışı bırakılan koşumlar (desteklenmeyen H03, sızıntılı eski bir zaman kesiti değerlendirmesi, desteklenmeyen H02 etki büyüklüğü iddiası ve kapsam dışı bırakılan bir ara kayıt)
[`tab_basarisiz.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_basarisiz.tex) dosyasında belgelenmiştir.
</details>

## Ön-kayıt ve mühürler

| Kart | Soru | Ön-kayıt | Sonuç |
|---|---|---|---|
| [H01](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H01.md) | aynı checkpoint'lerde full → örneklenmiş protokoller | pop100 evet; uni100 retrospektif (karttan önce ölçüldü) | yukarıdaki merdiven |
| [H02](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H02.md) | leave-one-out → global zamansal bölme | evet (yalnız tam sıralama) | \|Δ\| ≥ 0.01 desteklenmedi |
| [H03](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H03.md) | en uzun dizi 50 → 200 | evet | öldürüldü (kural 1) |
| [H04](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H04.md) | ikinci model (GRU4Rec) aynı merdivende | evet | kapı kırmızı, yalnız betimsel |

Her kart, beklenen etki büyüklüğü ve durma kuralları ilgili koşumlardan önce yazıldı ve
[`sonuclar/muhurlu/`](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/muhurlu)
altında sha256 özetleriyle mühürlendi. Test kümesi SASRec kolları için bir kez, ikinci kez yalnız P2 kolu için
açıldı. Damgalı 138 koşumun tamamı 0 çıkış koduyla bitti.

```bash
python tools/verify_seals.py   # mühürlü özetlerden kaçı bu depodaki bir dosyayla eşleşiyor
sha256sum -c SHA256SUMS        # dağıtılan her dosyanın bütünlüğü (macOS: shasum -a 256 -c SHA256SUMS)
```

Eşleşmeyen mühürlü özetler dağıtılmayan dosyalara aittir: ham Colab zip arşivleri, heartbeat dosyaları ve
[`REDACTIONS.md`](REDACTIONS.md)'de anlatıldığı gibi düzenlenen dosyalar. İstenirse paylaşılabilir.

## Yeniden üretme

1. **Ortam.** Yerel değerlendirme: Python 3.9.6, PyTorch 2.8.0 (CPU), RecBole 1.2.1
   ([`env/requirements.lock`](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/env/requirements.lock)).
   Colab'da GPU eğitimi: Python 3.13, PyTorch 2.11.0 + CUDA 13.0, RecBole 1.2.1
   (`sonuclar/requirements-colab*.lock`). RecBole değiştirilmeden kullanıldı (tag v1.2.1, commit `9a6f63d8`).
2. **Veri.** Betik MovieLens-1M'i kendisi indirir (RecBole atomik dosyaları ve GroupLens arşivi), resmî MD5 ve
   SHA256 değerlerini kontrol eder ve bölmeleri yazar:
   ```bash
   python -I deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/scripts/veri_hazirla.py \
          --ws deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib
   ```
   Sonucu [`data/data_manifest.md`](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/data/data_manifest.md) ile karşılaştırın.
3. **Yeniden puanlama.** `rakip/checkpoints/` (ebeveyn kol) ve `ckpt/` (A100 kolları, P2, GRU4Rec) altındaki
   checkpoint'ler `scripts/` ve `varyantlar/` altındaki betiklerle her protokolde yeniden puanlanabilir. Her
   koşumun komutu birebir `runs/<run_id>/config.json` ve `stdout.log` dosyalarında kayıtlı.
4. **Tablolar.** LaTeX tablolarını dağıtılan `evidence.json`'dan yeniden üretin; çıktı `evidence/tables/`
   altındaki dosyalarla byte düzeyinde aynıdır:
   ```bash
   python -I makale_workspace/sasrec-protokol-etkisi/evidence/scripts/build_tables.py
   ```
   `build_evidence.py`, `evidence.json`'ın kendisini koşum klasörlerinden kurar. Koşumlar arasında hedef öğe
   ID'lerini çapraz kontrol ettiği için düzenlenmemiş kullanıcı dosyalarına ihtiyaç duyar; bunlar 2. ve 3.
   adımlarla yerelde üretilir.
5. **Bu README'deki şekiller.** `python -I tools/make_readme_figures.py`, `docs/figures/{en,tr}/*.svg`
   dosyalarını `merdiven.csv`, `evidence.json` ve makalenin şekil verilerinden yeniden çizer; şekillerdeki hiçbir
   sayı elle yazılmadı.

Kayıtlı yolların bir kısmı deneylerin koştuğu makinelerin mutlak yollarıdır (yerel bir macOS makinesi ve Colab'da
`/content/drive/...`). Yeniden koşarken bunları uyarlamak gerekir.

## Depo yapısı

Üst düzeydeki iki çalışma alanı, betiklerin yazıldığı klasör yapısını korur; içlerindeki göreli yollar
değişmeden çözülür. Aşağıda `DWS`, `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/`
klasörüdür.

| Yol | İçerik |
|---|---|
| `DWS/scripts/` | veri hazırlama, eğitim, içe aktarım ve değerlendirme betikleri |
| `DWS/varyantlar/` | varyant başına yapılandırmalar, değerlendirme betikleri, loglar ve beklenti dosyaları |
| `DWS/hipotezler/` | durma kuralları ve sonuçlarıyla ön-kayıtlı hipotez kartları H01–H04 |
| `DWS/kuyruk/` | her hipotez koşulmadan önce yazılan makinece okunur beklenti dosyaları |
| `DWS/sonuclar/muhurlu/` | mühürlü ön-kayıt kartları ve sha256 mühür manifestleri (`*MUHUR*.json`) |
| `DWS/sonuclar/` | karar raporları, test açılış kayıtları, leaderboard'lar, hata analizi, kontrol çıktıları |
| `DWS/runs/<run_id>/` | damgalı her koşum için bir klasör: `config.json`, `metrics.json`, `stdout.log`, kullanıcı sonuçları, `.done` |
| `DWS/runs_kesik/` | koşum kaydı için saklanan kesilmiş eğitim oturumları |
| `DWS/ckpt/` | A100 kollarının (L50, L200), P2 kolunun ve GRU4Rec koşumlarının checkpoint'leri |
| `DWS/rakip/checkpoints/` | içe aktarılan ebeveyn checkpoint'ler (Colab T4, önceki çalışma) |
| `DWS/notlar/` | replikasyon kapısında kullanılan literatür çıpa değerleri |
| `DWS/colab/` | GPU eğitiminde kullanılan Colab defterleri ve dışa aktarılan koşum klasörleri |
| `DWS/env/`, `DWS/sonuclar/requirements-colab*.lock` | yerel ve Colab paket listeleri |
| `DWS/data/data_manifest.*` | hazırlanan verinin sağlama toplamları ve istatistikleri (verinin kendisi yok) |
| `makale_workspace/sasrec-protokol-etkisi/evidence/` | kanıt çıkarımı (`build_evidence.py` → `evidence.json`), tablo üretimi (`build_tables.py` → `tables/*.tex`), `merdiven.csv` |
| `makale_workspace/sasrec-protokol-etkisi/figures/data/` | makale şekillerinin verileri |
| `docs/figures/{en,tr}/` | bu README'nin şekilleri (üretilmiş) |
| `tools/` | `verify_seals.py`, `make_readme_figures.py` |

### Koşum kimlikleri

| Makalede | `DWS/runs/` altındaki koşum öneki |
|---|---|
| Ebeveyn kol (T4, L = 50): içe aktarım ve replikasyon | `baseline_ithal_s*` |
| Ebeveyn kol, doğrulama merdiveni (H01 aşama 1–3) | `h01a1_*`, `h01a2_*`, `h01a3_{full,pop100,uni100}_s*` |
| Ebeveyn kol, test | `baseline_ithal-test_{full,maskeli,pop100,uni100}_s*` |
| L50 kolu (A100) | `baseline_L50_{tam,pop100,uni100}_s*`, `baseline_L50-test_*` |
| L200 kolu (A100) | `H03_len200_{tam,pop100,uni100}_s*`, `H03_len200-test_*` |
| P2 kolu (global zamansal bölme) | `H02_P2_tam_s*`, `H02_P2-test_*` |
| GRU4Rec (ikinci model) | `H04_gru4rec_*`, `H04ref_SASRec_*`, `H04_betimsel_s*` |
| Dizi uzunluğu teşhisi | `D2_teshis_s*` |
| Sınırlılık ve ek kontroller (eğitimsiz) | `SINIR_A*`, `HAKEM_R*` |

Sonekler: `_duman` duman testi, `_onucus` ön-uçuş, `_tam` tam eğitim, `-test_<protokol>` test kümesi
değerlendirmesi.

## Depoda olmayanlar

- **MovieLens-1M** (ham dosyalar, atomik dosyalar, bölmeler): lisansı yeniden dağıtıma izin vermiyor.
- **Kullanıcı sonuç dosyalarındaki öğe ID'leri ve zaman damgaları**: aynı nedenle çıkarıldı (162 dosya,
  [`REDACTIONS.md`](REDACTIONS.md)'de listeli).
- **Özgün SASRec kodu**: [kang205/SASRec](https://github.com/kang205/SASRec) adresinde (commit `e3738967`); bu
  depoda yalnız kurulum notları (`DWS/rakip/KURULUM.md`) ve içe aktarılan ebeveyn checkpoint'ler var.
- Ham Colab zip arşivleri.

## Atıf

Makale yayımlanana kadar lütfen depoya atıf verin (GitHub'daki "Cite this repository" düğmesi
[`CITATION.cff`](CITATION.cff) dosyasını okur):

```bibtex
@misc{tugcu2026sameweights,
  author       = {Tuğcu, Yağmur Betül and Asıl, Ufuk},
  title        = {Same Weights, Four Protocols: Sensitivity of {RecBole} {SASRec}'s {NDCG@10}
                  on {MovieLens-1M} to the Evaluation Protocol},
  year         = {2026},
  howpublished = {\url{https://github.com/yagmurhnm/sasrec-protocol-drift}},
  note         = {Code, configurations and results. Manuscript}
}
```

## Lisans

Kod ve belgeler: MIT (bkz. [`LICENSE`](LICENSE)). MovieLens-1M kendi
[lisansına](https://grouplens.org/datasets/movielens/1m/) tabidir.
