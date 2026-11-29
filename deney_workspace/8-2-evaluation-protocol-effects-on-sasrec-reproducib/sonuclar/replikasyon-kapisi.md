# Replikasyon Kapısı (K3) — YEŞİL

*2026-10-09 · rakip-kurucu (içe aktarım modu) · yeniden eğitim YOK (kullanıcı kararı 2026-10-07)*
*Betik çıktısı: `sonuclar/replikasyon.md` (`replikasyon_kapisi.py`, rc=0). Bu dosya kararın gerekçesi ve kayıtlarıdır.*

## 1. Karar

| | değer |
|---|---|
| Metrik | `val_ndcg@10` (P1: TO + LOO, full ranking, 6,040 kullanıcı). Kapı validation ile koşuldu, test K5'e kadar kilitli (M4) |
| Literatür aralığı | 0.0910 – 0.1687 (`notlar/literatur-cipa.md` §3.1: alt DuoRec T2, üst Mamba4Rec T1) |
| Tolerans | ±0.007 → YEŞİL [0.084, 0.1757] · SARI [0.077, 0.1827] |
| Baseline (n=3) | **0.1426 ± 0.0012** (ddof=1). Seed 42 / 1234 / 2020: 0.1419 / 0.1440 / 0.1420 |
| **Karar** | **YEŞİL.** Ortalama toleranssız literatür aralığının da içinde (alt uçtan +0.052, üst uçtan −0.026). Manipülasyon fazı (K4) açılabilir |

Kapı komutu (çıpa §3.1, birebir):
```bash
python .claude/skills/konudan-makale/scripts/replikasyon_kapisi.py --kok deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib \
  --metrik val_ndcg@10 --yon max --lit 0.0910 --lit-ust 0.1687 --tolerans 0.007 --kaynak "<çıpa §3.1 künyesi>"
```

## 2. İçe aktarım run'ları ve yeniden hesaplama (yerel CPU)

Her run `scripts/kosum.py --kaynak-turu ithal` ile `scripts/ithal_et.py`'yi koşturdu: mühürlü
checkpoint'i yükler (sha256 denetimi), eğitimdeki `config_dict`'i checkpoint'ten okur (yalnız
`data_path`/`checkpoint_dir` değişir), RecBole 1.2.1 `Trainer.evaluate` ile valid (full) hesaplar.

| run_id | Seed | Kayıtlı val NDCG@10 | Yeniden (CPU) | \|fark\| | En iyi / toplam epoch | best.pth sha256 (ilk 16) |
|---|---|---|---|---|---|---|
| `baseline_ithal_s42` | 42 | 0.1419 | 0.1419 | 0.0000 | 41 / 53 | `0e51d004e9a56ba2` |
| `baseline_ithal_s1234` | 1234 | 0.1440 | 0.1440 | 0.0000 | 49 / 61 | `2a973105d36641d5` |
| `baseline_ithal_s2020` | 2020 | 0.1420 | 0.1420 | 0.0000 | 54 / 66 | `63c054fc5bd735f4` |

- Beş valid metriğin (NDCG, Hit, Recall, MRR, Precision @10) beşi de üç seed'de kayıtlı değerle
  aynı (RecBole 4 ondalık yuvarlar). Tolerans 0.001 ve H01 öldürme kuralı 1 (0.0005) sağlandı.
- Bağımsız kontrol: kullanıcı başına sıra (`preds_valid.csv`) üzerinden hesaplanan ortalama NDCG@10
  0.141949 / 0.143952 / 0.141998. RecBole değeriyle fark ≤ 5e-5, yani yuvarlama farkı. Top-10'da eşit skor yok.
- Checkpoint içindeki `best_valid_score` ve `SASRec-last.pth` → `best_valid_result` aynı değerleri
  taşıyor (`finished=True`). Eğitim config'i ile yeniden değerlendirme config'i arasında yol/cihaz
  dışında fark yok (`ithal_dogrulama.json` → `config_farki_yol_cihaz_haric = {}`).
- Test (full, **kilitli**, yalnız önceki raporla tutarlılık için, `runs/*/test_kilitli.json`):
  0.1333 / 0.1368 / 0.1329 → 0.1343 ± 0.0021, RAPOR.md §1 ile 5 metrikte aynı. Kartlar ve kapı bunu okumaz.
- Süre (ölçülen, M3 Pro CPU): run başına ~10 s duvar saati (veri hazırlama ~6 s, valid eval ~0.6 s,
  test eval ~0.5 s). Uzun hesap yok.
- Ortam: Python 3.9.6, torch 2.8.0 (CPU), recbole 1.2.1, numpy 1.26.4, `PYTHONHASHSEED=0`,
  `torch.use_deterministic_algorithms(True)`. Eğitim ortamı (önceki çalışma): Colab Tesla T4, Python 3.13,
  torch 2.11.0+cu130. GPU'da eğitilmiş ağırlıklar CPU'da metrikleri birebir verdi.

## 3. Mühür

- `sonuclar/muhurlu/MUHUR.json`: `kaynak/` altındaki her dosyanın, 6 checkpoint'in (best+last × 3 seed)
  ve workspace dışı ham kanıtların (Drive zip'i, Colab defteri, iki PDF) sha256'sı. Altı checkpoint
  Drive zip üyeleriyle bayt bayt aynı (`zip_ile_ayni: true`).
- `sonuclar/muhurlu/kaynak/`:
  - `zip_seed_42_results.json`: Drive zip'inden bayt bayt kopya
  - `turetilmis_seed_{1234,2020}_results.json`: zip'te bu seed'lerin results.json'ı yok, o yüzden
    `onceki_sonuclar.json` ve `onceki_sampled100_3seed.json`'dan aynı şemayla türetildi. Valid hit@10
    kaynakta olmadığı için yazılmadı
  - `colab_pdf_seed_tablosu.txt`: Colab PDF'indeki 3 seed'lik valid/test tablosunun metni (birincil kanıt)
  - `onceki_*`: önceki çalışmanın sonuç dosyaları (bayt bayt)
- Üretim: `python -I scripts/muhurle_kaynak.py --ws . --onceki ../../../` (mühür üzerine yazmaz;
  farklı içerikle karşılaşırsa durur).

## 4. Protokol farkları (literatür çıpasına göre; kapıyı değiştirmez, makalede yazılmalı)

| Konu | Bizim baseline | Çıpa kaynakları | Etki / not |
|---|---|---|---|
| Ön-işleme | **Filtresiz** (`[0,inf)`): 6,040 kullanıcı / 3,706 öğe / 1,000,209 etkileşim | 5-core (3,416 öğe; F11, Klenitskiy) | Checkpoint'ler filtresiz veriyle eğitildi. 5-core'a geçmek yeniden eğitim gerektirir, bu kararla kapsam dışı. Aday kümesi 290 nadir öğe daha geniş. İçe aktarılan baseline filtresiz. Bir 5-core kolu açmak ayrı bir yeniden-eğitim kararı ister (SIRALAMA.md madde 3, kullanıcı) |
| Kayıp / uzunluk / dropout | CE, max_len 50, dropout 0.5 (RecBole varsayılanı) | Alt uç len 50, üst uç len 200 + dropout 0.2 | Çıpa §3.1'deki aralık bu farkı kapsamak için kuruldu |
| Model seçimi | valid NDCG@10, `stopping_step` 10, en fazla 300 epoch | Kaynaklara göre değişiyor | — |
| Geçmiş maskeleme (full) | **YOK** | Orijinal kod eğitim öğelerini dışlıyor | Kod okunarak çözüldü, bkz. §5 |
| Kapı metriği | validation | Literatür değerleri test | M4 nedeniyle. Kilitli test (0.1343) da YEŞİL aralıkta, karar değişmiyor |

## 5. Çözülen açık nokta: full ranking'de geçmiş maskelenmiyor

RecBole 1.2.1 kodu (`.venv/.../recbole/data/dataloader/general_dataloader.py`,
`FullSortEvalDataLoader.collate_fn`): `is_sequential` iken `return transformed_interaction, None, positive_u, positive_i`,
yani `history_index=None`. `trainer/trainer.py` `_full_sort_batch_eval` (s. 521–540) yalnız
`scores[:, 0] = -inf` (padding) yapıyor. `history_index` None olduğu için geçmiş öğeler aday kalıyor.
**Çıpa §6-2 doğru. Önceki `SUREC-RAPORU.md` §4'teki "izlenen filmler maskelenir" ifadesi RecBole 1.2.1
SASRec için yanlış.** H01'in "Açık protokol notu" bu bulguyla kapanır: full = "geçmiş maskesiz full ranking".

## 6. İçe AKTARILMAYAN: sızıntılı zaman kesiti denemesi (GEÇERSİZ)

Önceki çalışmadaki "zaman kesiti %80/%10/%10 · full" sonuçları (test NDCG@10 seed 42: 0.0950,
seed 2020: 0.0955) **geçersiz** sayıldı ve `runs/`'a alınmadı. Neden: model LOO train'iyle eğitilmiş,
zaman kesiti test çiftlerinin %97.6'sı bu train'de var (`onceki_sonuclar.json` → `gecerli: false`).
Ayrıca bunlar test değerleri. H02 bu değerleri girdi olarak kullanmıyor (kart §Beklenen etki),
P2 kolu sıfırdan eğitilecek.

## 7. Açık köken notları (kapıyı etkilemez)

- Seed 42 checkpoint'inin hangi hesaptaki eğitimden geldiği belirsiz (önceki SUREC-RAPORU §1b). İçe
  aktarılan dosya raporlanan metrikleri birebir veriyor ve sha256 ile mühürlü. Ek gözlem: Drive zip'inde
  `seed_42/*.pth` üye tarihleri 2026-10-04 18:42/19:01, `seed_1234`/`seed_2020` üyeleri ise 2026-10-06.
  Bu, SUREC zaman çizelgesiyle (seed 42 eğitimi 5 Eki) uyuşmuyor. Zip tarihinin kaynağı (Drive mtime mı,
  saat dilimi mi) doğrulanmadı.
- Seed 1234'ün kayda geçmemiş ikinci (≥72 epoch, kısmen CPU) yörüngesi içe aktarılmadı. İçe aktarılan
  yörünge 61 epoch'luk olan (`finished=True`).
- Eğitim süresi makine ölçümüyle kaydedilmemiş. Bu yüzden `egitim_sure_sn`, `epoch_sure_sn` ve
  `tepe_bellek_mb` metrics.json'da **null**. Ekran görüntülerinden yaklaşık değer T4'te ~99–110 s/epoch.
  2026-10-07 T4 dumanında aynı L=50 ayarı 73.6 s/epoch ölçüldü (`sonuclar/duman-h03-t4.json`).
  H02/H03 bütçe hesapları 105 s/epoch varsayıyor, yani ihtiyatlı tarafta kalıyor.
