# Veri Manifesti — MovieLens-1M (8.2 · rec-2)

*Bu dosya `scripts/manifest_yaz.py` tarafindan `data/data_manifest.json`'dan uretildi; icindeki her sayi `scripts/veri_hazirla.py` kosumunun ciktisidir. Sayi bicimi: binlik ayirici virgul, ondalik ayirici nokta (notlar/literatur-cipa.md ile ayni).*

- **Indirme + hazirlama komutu:** `cd <WS> && python -I scripts/veri_hazirla.py --ws .` (sonra `python -I scripts/manifest_yaz.py --ws .`)
- **Kosum zamani (UTC):** 2026-10-07T18:21:12+00:00 · **Ilk indirme (UTC):** RecBole 2026-10-07T18:10:42+00:00, GroupLens 2026-10-07T18:10:45+00:00
- **Hedef makine:** yerel Apple M3 Pro (darwin/arm64), CPU (veri isi GPU gerektirmez); ayni betik Colab'da aynen kosar.
- **Ortam:** proje venv'i `/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv` · Python 3.9.6 · recbole 1.2.1 · torch 2.8.0 · pandas 2.3.3 · numpy 1.26.4
- `data_path` = `WS/data`, RecBole dataset adi = `ml-1m` (atomik dosyalar `data/ml-1m/ml-1m.{inter,item,user}`).

## Kaynaklar ve indirme (V1)

| Kaynak | URL | Sonuc |
|---|---|---|
| RecBole resmi atomik zip | https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/MovieLens/ml-1m.zip | HATA: HTTPError: HTTP Error 403: Forbidden |
| RecBole resmi atomik zip | https://drive.usercontent.google.com/download?id=1sqgFpwHNWNPaMlVFHbQQXIRaAN9i3KUJ&export=download&confirm=t | OK |
| GroupLens orijinal zip | https://files.grouplens.org/datasets/movielens/ml-1m.zip | OK |
| GroupLens resmi MD5 | https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5 | OK |

- RecBole 1.2.1'in `recbole/properties/dataset/url.yaml` dosyasindaki ml-1m adresi (S3) **403 Forbidden** donuyor (2026-10-07). Bu yuzden betik, RecBole'un veri deposu [RUCAIBox/RecSysDatasets](https://github.com/RUCAIBox/RecSysDatasets) README'sinde verilen **resmi Google Drive klasorundeki** (`1so0lckI6N6_niVEYaBu-LIcpOdZf99kj`) `ProcessedDatasets/MovieLens/ml-1m.zip` dosyasini (dosya kimligi `1sqgFpwHNWNPaMlVFHbQQXIRaAN9i3KUJ`) urllib ile indirir. Klasor listesi gdown ile cikarildi; betigin kendisi gdown'a bagimli degildir. S3 adresi ileride yeniden acilirsa betik once onu dener.
- Elle indirilmis dosya yok; arsivler `data/raw/` altinda, indirme gunlugu `data/raw/indirme_kaydi.json`.
- Arsivler yol-gecisi korumali acilir; yalniz beklenen uye adlarina izin verilir.

## Butunluk (V2)

| Dosya | Bayt | SHA256 | MD5 | Resmi hash |
|---|---|---|---|---|
| raw/grouplens_ml-1m.zip | 5,917,549 | `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` | `c4d9eecfca2ab87c1945afe126590906` | resmi MD5 `c4d9eecfca2ab87c1945afe126590906` -> **ESLESTI** |
| raw/recbole_ml-1m.zip | 5,857,569 | `b7f51d429a07560b0d0edcd9fb4b23b3ca8bf537062d8e5145898d55328de328` | `2dc00d2f7b384fc460a5dec4d0127ef8` | yayinlanmamis (RecBole hash yayinlamiyor) |

Acilan dosyalar:

| Dosya | Bayt | SHA256 |
|---|---|---|
| ml-1m/README.md | 1,901 | `a6c23e9d5328281ffdb48691e33d7d5a337b44bc3b506351dff814c1a5db8679` |
| ml-1m/ml-1m.inter | 21,593,561 | `e943abb91013a54c385828fdf5ab4ce49e957ca3a772adb30cde2a7d5539b389` |
| ml-1m/ml-1m.item | 155,909 | `6eff097333db47adf003039eb90cb6ab13978fa9577d915d2366e4d073844dc3` |
| ml-1m/ml-1m.user | 110,277 | `bbc7b4f8d3204d00e0465cf1451b8e8bae2c9e94378292223603c229cf2df09f` |
| raw/grouplens/ml-1m/README | 5,577 | `2d5ddce86ccbd247207456165827b4b9ddf27282bca93807d4c763e28414f133` |
| raw/grouplens/ml-1m/movies.dat | 171,308 | `0140fc2356357c1a851d0f52e893a1e4d3696df632c4141cea8d5bc3d621f0b9` |
| raw/grouplens/ml-1m/ratings.dat | 24,594,131 | `506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f` |
| raw/grouplens/ml-1m/users.dat | 134,368 | `1dc3a95300cb19f7c10e027daf29b8cdf1d908dab65b5edfb45950aa389a10a3` |

Toplam: data/ altinda 14 dosya (manifest dosyalari haric), 63,677,296 bayt. Tam liste en altta.

## Capraz dogrulama: RecBole atomik dosyasi <-> GroupLens orijinali

| Kontrol | Sonuc |
|---|---|
| ratings.dat satir / ml-1m.inter satir | 1,000,209 / 1,000,209 |
| (user,item,rating,timestamp) kume esitligi | **True** |
| satir sirasi birebir ayni | **True** (tie-break dosya sirasina bagli oldugu icin onemli) |
| ml-1m.inter basligi | `user_id:token	item_id:token	rating:float	timestamp:float` |
| movies.dat / ml-1m.item satir, item_id kumesi esit | 3,883 / 3,883, True |
| users.dat / ml-1m.user satir, user_id kumesi esit | 6,040 / 6,040, True |

Sonuc: RecBole atomik `ml-1m.inter`, GroupLens `ratings.dat`'in kayipsiz ve sira-koruyan bir donusumudur (RecSysDatasets `conversion_tools` ML1MDataset ile ayni alanlar). Asagidaki ham istatistikler iki kaynak icin aynidir.

## Ham istatistik (filtresiz)

| Olcu | Deger | Beklenen |
|---|---|---|
| Kullanici | 6,040 | 6,040 |
| Oge (en az 1 etkilesimli) | 3,706 | 3,706 (movies.dat'ta 3,883 film var) |
| Etkilesim | 1,000,209 | 1,000,209 |
| Yogunluk / seyreklik | %4.468 / %95.532 | — |
| Kullanici basina etkilesim min / q25 / medyan / ort. / q75 / maks | 20 / 44 / 96 / 165.60 / 208 / 2,314 | min 20 (README) |
| Oge basina etkilesim min / q25 / medyan / ort. / q75 / maks | 1 / 33 / 123.5 / 269.89 / 350 / 3,428 | — |
| 20'den az etkilesimli kullanici | 0 | 0 |
| 5'ten az etkilesimli oge / tek etkilesimli oge | 290 / 114 | — |
| Zaman araligi (UTC) | 2000-04-25 23:05:32 UTC — 2003-02-28 17:49:50 UTC | 2000–2003 |
| Yila gore etkilesim | 2000: 904,757, 2001: 68,058, 2002: 24,046, 2003: 3,348 | — |

Rating dagilimi:

| Rating | 1 | 2 | 3 | 4 | 5 | Ortalama |
|---|---|---|---|---|---|---|
| Sayi | 56,174 | 107,557 | 261,197 | 348,971 | 226,310 | 3.582 |
| Oran | %5.6 | %10.8 | %26.1 | %34.9 | %22.6 | — |

SASRec/RecBole sirali kurulumunda rating kullanilmaz (her etkilesim ortuk geri bildirim); `threshold` = `None`, rating alani yuklenmez.

## RecBole 1.2.1 SASRec on-islemesi (Config'ten cikarilan gercek degerler)

**Saf varsayilan calismiyor (bulgu):**

1. Hicbir override olmadan `Config(model='SASRec', dataset='ml-1m')` -> `ValueError: train_neg_sample_args [{'distribution': 'uniform', 'sample_num': 1, 'alpha': 1.0, 'dynamic': False, 'candidate_num': 0}] should be None when the loss_type is CE.` SASRec'in varsayilan `loss_type: CE`'si, overall.yaml'daki `train_neg_sample_args` (uniform, 1 negatif) ile celisiyor; RecBole'un SASRec belge ornegi de `train_neg_sample_args: None` veriyor.
2. Yalniz `train_neg_sample_args=None` ile: ml-1m icin RecBole'da veri-kumesi yaml'i yok (yalniz ml-100k.yaml var), bu yuzden `dataset/sample.yaml` devreye giriyor ve `load_col = {'inter': ['user_id', 'item_id']}` oluyor. create_dataset calisiyor (kalan alanlar ['user_id', 'item_id']), fakat `build()`/`data_preparation()` `ValueError: [timestamp] is not exist in interaction [The batch_size of interaction: 1000209 ...]` hatasi veriyor; timestamp yuklenmedigi icin sirali veri kurulamiyor.

**Bu yuzden kullanilan (minimal, RecBole belgesindeki sirali-model ayari) override:** `train_neg_sample_args: None` ve `load_col: {inter: [user_id, item_id, timestamp]}` (RecBole docs `running_different_models.rst` -> Sequential Recommendation). Baska hicbir veri ayari degistirilmedi.

| Ayar | Deger (Config'ten okunan) |
|---|---|
| `load_col` | `{"inter": ["user_id", "item_id", "timestamp"]}` |
| `rm_dup_inter` | `null` |
| `val_interval` | `null` |
| `filter_inter_by_user_or_item` | `true` |
| `user_inter_num_interval` | `"[0,inf)"` |
| `item_inter_num_interval` | `"[0,inf)"` |
| `threshold` | `null` |
| `normalize_all` | `null` |
| `MAX_ITEM_LIST_LENGTH` | `50` |
| `eval_args` | `{"split": {"LS": "valid_and_test"}, "order": "TO", "group_by": "user", "mode": {"valid": "full", "test": "full"}}` |
| `repeatable` | `true` |
| `train_neg_sample_args` | `{"distribution": "none", "sample_num": "none", "alpha": "none", "dynamic": false, "candidate_num": 0}` |
| `eval_neg_sample_args` | `null` |
| `metrics` | `["Recall", "MRR", "NDCG", "Hit", "Precision"]` |
| `topk` | `[10]` |
| `valid_metric` | `"MRR@10"` |
| `seed` | `2020` |
| `loss_type` | `"CE"` |
| `MODEL_TYPE` | `"ModelType.SEQUENTIAL"` |

Sonuc: RecBole varsayilaninda **filtre yok** (`[0,inf)`, 5-core uygulanmaz, tekrar silme yok). create_dataset ciktisi (RecBole'un kendi raporu):

```
ml-1m
The number of users: 6041
Average actions of users: 165.5975165562914
The number of items: 3707
Average actions of items: 269.88909875876953
The number of inters: 1000209
The sparsity of the dataset: 95.53358229599758%
Remain Fields: ['user_id', 'item_id', 'timestamp']
```

RecBole sayilari padding id'si (0) dahil: gercek kullanici = 6,040, gercek oge = 3,706, etkilesim = 1,000,209 -> ham sayilarla birebir ayni (filtre olmadigi icin kayip yok).

RecBole `SequentialDataset.data_augmentation` her kullanicinin (kullanici, zaman) sirali dizisinden n-1 ornek uretir (hedef = 2. ... n. etkilesim; gecmis en fazla `MAX_ITEM_LIST_LENGTH`=50). Toplam ornek = 1,000,209 - 6,040 = 994,169. Asagidaki split sayilari bu **hedef ornek** sayilaridir.

## Split (V3, V4)

ML-1M'in resmi bir train/valid/test bolmesi yoktur; bolmeler RecBole'un deterministik (zaman sirali, rastgelelik icermeyen) kurallariyla uretilir. Seed'den bagimsiz oldugu olculdu (asagida). Her koşum oncesi `python -I scripts/split_dogrula.py --ws . --protokol P1_LOO` (veya `P2_TO_RS811`) RecBole'un o an urettigi bolmenin parmak izini `data/splits/*.json` ile karsilastirir; farkta cikis kodu 3.

### P1 — Leave-one-out (RecBole sirali varsayilani, ANA protokol)
`eval_args = {"split": {"LS": "valid_and_test"}, "order": "TO", "group_by": "user", "mode": {"valid": "full", "test": "full"}}`

| Bolum | Ornek (hedef etkilesim) | Kullanici | Farkli hedef oge | Zaman araligi (gercek, UTC) | Kaynak |
|---|---|---|---|---|---|
| train | 982,089 | 6,040 | 3,701 | 2000-04-25 23:05:32 UTC — 2003-02-28 17:49:08 UTC | RecBole LS valid_and_test, TO; deterministik; `data/splits/ml-1m_P1_LOO.json` |
| valid | 6,040 | 6,040 | 1,907 | 2000-04-26 01:26:28 UTC — 2003-02-28 17:49:08 UTC | RecBole LS valid_and_test, TO; deterministik; `data/splits/ml-1m_P1_LOO.json` |
| test | 6,040 | 6,040 | 1,806 | 2000-04-26 01:26:28 UTC — 2003-02-28 17:49:50 UTC | RecBole LS valid_and_test, TO; deterministik; `data/splits/ml-1m_P1_LOO.json` |

Etkilesim duzeyinde: train 988,129 etkilesim (her kullanicinin ilk etkilesimi yalniz gecmis olarak kullanilir, hedef olmaz; 988,129 - 6,040 = 982,089 train ornegi: True), valid 6,040, test 6,040; her bolumde 6,040 kullanici. Bagimsiz referans uygulamam (pandas) ile RecBole'un valid/test hedefleri birebir ayni: valid True, test True.

### P2 — Global zamansal bolme (protokol ablasyonu)
`eval_args = {"split": {"RS": [0.8, 0.1, 0.1]}, "order": "TO", "group_by": null, "mode": {"valid": "full", "test": "full"}}` (RecBole yerlesik: tum hedef ornekler zamana gore kararli siralanir, konumsal %80/%10/%10 kesilir; ozel betik gerekmez). Bir test orneginin gecmisi (item_id_list) o kullanicinin daha onceki etkilesimleridir; bu girdi olarak mesrudur.

| Bolum | Ornek | Kullanici | Farkli hedef oge | Zaman araligi (gercek, UTC) | Kaynak |
|---|---|---|---|---|---|
| train | 795,337 | 5,403 | 3,658 | 2000-04-25 23:05:32 UTC — 2000-12-02 17:23:15 UTC | RecBole RS [0.8,0.1,0.1], TO, group_by none; `data/splits/ml-1m_P2_TO_RS811.json` |
| valid | 99,416 | 1,135 | 3,298 | 2000-12-02 17:23:15 UTC — 2000-12-30 02:48:58 UTC | RecBole RS [0.8,0.1,0.1], TO, group_by none; `data/splits/ml-1m_P2_TO_RS811.json` |
| test | 99,416 | 1,206 | 3,407 | 2000-12-30 02:48:09 UTC — 2003-02-28 17:49:50 UTC | RecBole RS [0.8,0.1,0.1], TO, group_by none; `data/splits/ml-1m_P2_TO_RS811.json` |

P2 notlari: test 1,206 kullanicidan 197 tanesinin train'de hic hedef ornegi yok (18,774 test ornegi bu kullanicilara ait); 98 test orneginin hedef ogesi train hedeflerinde hic yok (valid'de 17). Kullanici basina test ornegi medyan 39, maks 1,014 -> P2 metrikleri az sayida cok aktif kullanicinin agirligini tasir; P1 ile kiyasta kullanici-ortalamali ve ornek-ortalamali farki not edilmeli. Ayrica ML-1M etkilesimlerinin buyuk cogunlugu 2000 yilinda (yukaridaki yil tablosu): train/valid kesimleri 2000-12-02 ve 2000-12-30; test penceresi ~26 aylik seyrek bir kuyruktur.

### P2b — RecBole `TS` (bilgi amacli, kullanilmasi onerilmez)
`eval_args = {"split": {"TS": [0.8, 0.1, 0.1]}, "order": "TO", "group_by": "user", "mode": {"valid": "full", "test": "full"}}`: global %90 persentil sinirindan sonrasi test, oncesi kullanici bazinda 8:1.

| Bolum | Ornek | Kullanici |
|---|---|---|
| train | 792,608 | 6,014 |
| valid | 102,144 | 6,015 |
| test | 99,417 | 1,206 |

TS'de valid kullanici-ici bolundugu icin valid, global test'ten once ama baska kullanicilarin train'iyle ayni donemde kalir; P2 (RS+TO+none) daha temiz bir global zamansal protokoldur.

### Bilgi: 5-core on-isleme ile P1 (literaturdeki on-isleme)
Override `{"user_inter_num_interval": "[5,inf)", "item_inter_num_interval": "[5,inf)"}` -> RecBole: kullanici 6,040, oge 3,416, etkilesim 999,611. LOO ornekleri: train 981,491, valid 6,040, test 6,040. (Pandas ile yinelemeli 5-core: 6,040 / 3,416 / 999,611.)

### Validation (V4)
P1'de valid = her kullanicinin sondan ikinci etkilesimi (6,040 ornek); model secimi ve erken durdurma (`valid_metric: MRR@10`, overall.yaml `stopping_step: 10`) yalniz valid uzerinde. Test (son etkilesim) kilitli: dongu boyunca metrics.json'a test metrigi yazilmaz (M4). P2'de valid = global zaman siralamasinda %80–%90 dilimi. Not: RecBole LOO'da test ornegi, valid ogesini gecmisinde girdi olarak gorur (standart LOO davranisi; sizinti degil).

## Sizinti denetimi (V5)

Bolme turu: **P1 = kullanici bazli leave-one-out (zaman sirali)**, **P2 = global zamansal**. Test kumesi yalnizca sayim icin okundu.

| # | Denetim | Sonuc |
|---|---|---|
| (a) | P1: test ogesi ayni kullanicinin train'inde | **0** |
| (a) | P1: valid ogesi ayni kullanicinin train'inde | 0 |
| (a) | P1: test ogesi = ayni kullanicinin valid ogesi | 0 |
| (a') | P1: test hedef ogesi train'de hic gorulmemis (soguk oge) | 1 |
| (b) | P1: en az bir **baska kullanicinin** train etkilesiminden zamanca ONCE olan test ornegi | **6,039 / 6,040 (%99.98)** |
| (b) | P1: bir test orneginden SONRA gelen train etkilesimlerinin payi (ortalama / medyan) | %44.49 / %44.31 |
| (b) | P1: train'in en az yarisi kendisinden sonra olan test ornegi | %43.38 |
| (b) | P1: test zamanlari min / medyan / maks; train maks | 2000-04-26 01:26:28 UTC / 2000-11-17 23:07:00 UTC / 2003-02-28 17:49:50 UTC; 2003-02-28 17:49:08 UTC |
| (b) | P1: valid icin ayni olcu (en az 1 sonraki train) | %99.98, ortalama pay %44.91 |
| (b) | P2: train maks <= valid min <= ... (gercek saniye) | train<=valid: True; valid<=test: False (test min'den sonraki valid ornegi: 1; test min'den sonraki train ornegi: 0) |
| (b) | P2: float32 zaman damgasiyla (RecBole'un gordugu) sira | train<=valid: True; valid<=test: True |
| (c) | Tekrar eden (user,item) cifti | **0** (tam satir tekrari 0) |
| (c) | P2: test (user,item) train'de de var | 0 |
| (d) | Kullanici ici ardisik ciftlerde ayni timestamp (saniye) | 529,046 / 994,169 (%53.21) |
| (d) | Ayni, RecBole'un float32 zaman damgasiyla | 725,992 / 994,169 (%73.03) |
| (d) | Son saniyesinde >1 etkilesimi olan kullanici (test ogesi saniye duzeyinde belirsiz) | 2,544 / 6,040 |
| (d) | Son float32 kovasinda >1 etkilesimi olan kullanici (RecBole icin test belirsiz) | 3,664 / 6,040 |
| (d) | Test ve valid hedefi ayni saniyede olan kullanici | 2,201 |
| (d) | Tie'lar ters cozulse (ayni float32 kovasinda dosya sirasi ters) test / valid ogesi degisen kullanici | 3,664 / 4,122 |
| (d) | Saniye-cozunurluklu dogru LOO ile RecBole LOO arasinda test / valid ogesi farkli kullanici | **1,191 / 1,978** |
| (d) | Seed 2021, 2022, 2020 ile P1 split parmak izleri ayni | **True** |

**(b) yorumu (bulgu, duzeltilmez):** LOO'da test ornekleri neredeyse tamamen (istisna: 1) baska kullanicilarin train etkilesimlerinden zamanca once gelir; ortalama bir test orneginden sonra train'in yaklasik %44.5'u gerceklesmistir. Yani P1'de model, test aninda henuz var olmayan global populerlik/ko-okurrens bilgisiyle egitilir (Ji vd. 2023 tipi zamansal sizinti). Bu, P1 vs P2 protokol ablasyonunun konusudur; P1 RecBole varsayilani oldugu icin oldugu gibi raporlanir.

**(d) yorumu — RecBole'un tie davranisi (onemli bulgu):** RecBole atomik dosyada `timestamp:float` alanini torch **float32**'ye cevirir. ~1e9 buyuklugundeki Unix zamanlarinda float32 cozunurlugu 64 sn'dir: zaman damgalarinin %98.4'u yuvarlanir (maks sapma 32 sn, ortalama 16.0 sn), benzersiz zaman sayisi 458,455'den 166,779'ye duser. Siralama `np.argsort(kind='stable')` ile yapilir (`Interaction.sort`; `data_augmentation` once (user, timestamp), `build` sonra timestamp). Esit (float32) zamanlarda **ml-1m.inter dosya sirasi** belirleyicidir; dosya sirasi kullanici icinde zamana gore sirali degildir (ardisik ciftlerin yalniz %51.3'i zamanca azalmayan). Sonuc: (i) bolme **seed'den bagimsizdir** (3 seed'de ayni parmak izi) ve ayni dosyayla her makinede ayni olur; (ii) fakat 1,191 kullanicida (%19.7) RecBole'un test ogesi, kullanicinin gercekte son saniyesindeki etkilesim degildir; (iii) dosya satir sirasi degisirse (farkli donusturucu, karistirilmis dosya) 3,664 kullanicinin test ogesi degisebilir. Bu, farkli kod tabanlari (or. BERT4Rec on-islemesi) arasindaki LOO test kumelerinin ayni olmadigini gosterir ve tekrarlanabilirlik tartismasina girdi olarak raporlanmalidir. Duzeltme (or. timestamp'i token/int olarak yuklemek) rakibe dokunmak sayilir; yapilacaksa ayri bir varyant karti olarak K4'te ele alinir.

## Lisans ve etik (V6)

- **Lisans:** GroupLens MovieLens-1M kullanim kosullari (acik kaynak lisansi degil; ozel kullanim izni). README `USAGE LICENSE` bolumunden alinti:

> USAGE LICENSE
> ================================================================================
> 
> Neither the University of Minnesota nor any of the researchers
> involved can guarantee the correctness of the data, its suitability
> for any particular purpose, or the validity of results based on the
> use of the data set.  The data set may be used for any research
> purposes under the following conditions:
> 
>      * The user may not state or imply any endorsement from the
>        University of Minnesota or the GroupLens Research Group.
> 
>      * The user must acknowledge the use of the data set in
>        publications resulting from the use of the data set
>        (see below for citation information).
> 
>      * The user may not redistribute the data without separate
>        permission.
> 
>      * The user may not use this information for any commercial or
>        revenue-bearing purposes without first obtaining permission
>        from a faculty member of the GroupLens Research Project at the
>        University of Minnesota.
> 
> If you have any further questions or comments, please contact GroupLens
> <grouplens-info@cs.umn.edu>.

- **Ticari kisit:** ticari / gelir getiren kullanim GroupLens'ten izin olmadan yasak. Bu calisma ticari olmayan akademik arastirmadir.
- **Yeniden dagitim yasak:** `data/` dizini (ham zip'ler, atomik dosyalar, `splits/*.json` — kullanici/oge kimlikleri icerir) **yeniden dagitilmaz**, depoya eklenmez (`WS/.gitignore` -> `data/`). Paylasilan sey yalnizca betikler (`scripts/veri_hazirla.py`, `scripts/manifest_yaz.py`, `scripts/split_dogrula.py`) ve hash'lerdir; okur veriyi resmi URL'den kendisi indirir.
- **Onay/endorsement:** Makalede Minnesota Universitesi / GroupLens onayi ima edilmez.
- **Atif zorunlu:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4, Article 19. DOI 10.1145/2827872. RecBole atomik dosyalari icin RecBole (Zhao vd., CIKM 2021) atfi.
- **Kisisel veri:** kullanicilar anonim sayisal kimliklerdir; `ml-1m.user` demografik alanlar (yas grubu, cinsiyet, meslek, posta kodu) icerir ama SASRec kurulumunda **yuklenmez** (`load_col` yalniz inter). Yeniden-kimliklendirme denenmez.
- MANUEL ONAY GEREKMEZ (GroupLens indirmesi kayitsiz).

## Literaturle uyum

- konu.md: "6.040 kullanici, ~1M etkilesim" -> olculen 6,040 kullanici, 1,000,209 etkilesim: **uyumlu**.
- Gorev tanimindaki beklenen 6,040 / 3,706 / 1,000,209 -> olculen 6,040 / 3,706 / 1,000,209: **sapma yok**. GroupLens resmi MD5 eslesti.
- notlar/literatur-cipa.md replikasyon kapisi **5-core ML-1M (6,040 / 3,416 / 999,611)** varsayar (F11 Mamba4Rec, BERT4Rec on-islemesi). RecBole varsayilani filtre uygulamadigi icin bizim P1 verimiz **3,706 oge / 1,000,209 etkilesim**dir: 290 az-etkilesimli oge (598 etkilesim) fazladan kalir. RecBole'da `user/item_inter_num_interval: "[5,inf)"` ile 5-core sayilari birebir yeniden uretildi (6,040 / 3,416 / 999,611). **K3 karari gerekir:** kapi icin 5-core mu, RecBole varsayilani mi kullanilacak; fark kucuk (oge sayisi %8.5 fazla, etkilesim %0.06 fazla) ama full-ranking aday kumesini buyuttugu icin NDCG@10'u hafifce dusurmesi beklenir — bu bir varsayimdir, olculmedi.
- Kang & McAuley 2018 (SASRec) ML-1M istatistikleri literatur-cipa.md'de tablo olarak yok; karsilastirma K1.5 ciktisina birakildi.

## Belirsizlikler

- RecBole S3 adresi 403 verdigi icin RecBole atomik zip'i Google Drive aynasindan alindi; RecBole bu dosya icin resmi hash yayinlamiyor. Guven, GroupLens orijinaliyle satir satir esitlikten geliyor (resmi MD5 eslesti). Drive dosyasi degisirse SHA256 farki betik kosumunda gorulur (manifestteki deger ile karsilastirin).
- Google Drive indirmesi (`drive.usercontent.google.com ... confirm=t`) Google'in arayuz degisikliklerine karsi kirilgan; Colab'da basarisiz olursa atomik dosya RecSysDatasets `conversion_tools` ile GroupLens zip'inden uretilebilir (capraz dogrulama ayni sonucu vermeli).
- "RecBole SASRec varsayilani" saf haliyle kosmaz (yukarida); kullanilan iki override RecBole belgelerindeki sirali-model ayaridir ama yine de bir karardir ve rakip-kurucu (K3) `KURULUM.md`/`YAMALAR.md`'de ayni ayari kullanmalidir.
- float32 zaman damgasi davranisi RecBole 1.2.1'e ozgudur; Colab'da da recbole 1.2.1 sabitlenmeli, aksi halde LOO test kumesi degisebilir (split_dogrula.py bunu yakalar).
- P2'de hedef ornek bazli metrik (ornek-ortalamali) ile P1'in kullanici-ortalamali metrigi dogrudan ayni olcek degildir; K4 kartinda raporlama birimi yazilmali.

## data/ dizini

| Yol (data/ altinda) | Bayt |
|---|---|
| ml-1m/README.md | 1,901 |
| ml-1m/ml-1m.inter | 21,593,561 |
| ml-1m/ml-1m.item | 155,909 |
| ml-1m/ml-1m.user | 110,277 |
| raw/grouplens/ml-1m/README | 5,577 |
| raw/grouplens/ml-1m/movies.dat | 171,308 |
| raw/grouplens/ml-1m/ratings.dat | 24,594,131 |
| raw/grouplens/ml-1m/users.dat | 134,368 |
| raw/grouplens_ml-1m.zip | 5,917,549 |
| raw/grouplens_ml-1m.zip.md5 | 51 |
| raw/indirme_kaydi.json | 883 |
| raw/recbole_ml-1m.zip | 5,857,569 |
| splits/ml-1m_P1_LOO.json | 299,004 |
| splits/ml-1m_P2_TO_RS811.json | 4,835,208 |
| data_manifest.json, data_manifest.md | (bu manifest) |

Toplam (manifest haric): 63,677,296 bayt. `data/` git'e girmez (`WS/.gitignore`).

