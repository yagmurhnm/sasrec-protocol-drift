# Rakip Kurulumu — SASRec (RecBole 1.2.1) · İÇE AKTARIM modu

*2026-10-09 · rakip-kurucu. Yeniden eğitim YOK (kullanıcı kararı 2026-10-07). Kapı: YEŞİL (`sonuclar/replikasyon-kapisi.md`).*

## Rakip ve sürüm
- RecBole **1.2.1** PyPI paketi (`pip install recbole==1.2.1`). Çıpa §6-9'a göre tag v1.2.1 = `9a6f63d`.
  Repo klonlanmadı: kurulu paket kullanılıyor, kodu DEĞİŞTİRİLMEDİ, `YAMALAR.md` yok.
- Eğitim (önceki çalışma): Colab Tesla T4, Python 3.13, torch 2.11.0+cu130, recbole 1.2.1
  (`sonuclar/requirements-colab.lock`). Defter `../../../SASRec_ml1m_colab.ipynb` (sha256 `MUHUR.json`'da).
  Zorunlu uyum yaması defterin içindeydi, rakip kodunda değildi: `torch.load(weights_only=False)` (torch ≥2.6)
  ve numpy 2 takma adları.
- Yeniden değerlendirme (bu workspace): yerel M3 Pro CPU, Python 3.9.6, torch 2.8.0, recbole 1.2.1,
  numpy 1.26.4 (`env/requirements.lock`).

## Config (checkpoint'teki `config_dict`'ten, birebir)
`reproducibility: True`, `load_col: {inter: [user_id, item_id, timestamp]}`, `train_neg_sample_args: None`,
`epochs: 300`, `stopping_step: 10`, `metrics: [Recall, MRR, NDCG, Hit, Precision]`, `topk: [10]`,
`valid_metric: NDCG@10`, `seed ∈ {42, 1234, 2020}`. Geri kalan her şey RecBole 1.2.1 varsayılanı: SASRec
CE, max_len 50, dropout 0.5/0.5, d=64, 2 katman, 2 başlık, bs 2048, lr 0.001, `eval_args` LS valid_and_test /
TO / user / full, filtre yok. Yeniden değerlendirme config'i eğitim config'iyle yol ve cihaz dışında birebir
aynı (`runs/baseline_ithal_s*/ithal_dogrulama.json`).

## Kopyala-çalıştır komutları (workspace kökünden)
```bash
PY=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
# 1) Checkpoint'ler (Drive zip'inden; zaten kopyalı, sha256 MUHUR.json'da)
#    unzip ../../../drive-download-20261006T192724Z-1-001.zip 'seed_*/SASRec-*.pth' -d rakip/checkpoints/
# 2) Kaynak sonuçları mühürle (üzerine yazmaz)
$PY -I scripts/muhurle_kaynak.py --ws . --onceki ../../../
# 3) İçe aktarım run'ları (seed başına ~10 s CPU)
for s in 42 1234 2020; do
  $PY scripts/kosum.py --kok . --run-id baseline_ithal_s$s --varyant baseline --seed $s --kaynak-turu ithal \
     --hipotez K3 --asama 3 --etiket "SASRec RecBole 1.2.1 resmî protokol (P1 LOO full) — Colab T4 checkpoint içe aktarımı, CPU yeniden değerlendirme" \
     -- $PY scripts/ithal_et.py --seed $s --out {RUN_DIR}/metrics.json
done
# 4) Kapı
python ../../.claude/skills/konudan-makale/scripts/replikasyon_kapisi.py --kok . --metrik val_ndcg@10 --yon max \
   --lit 0.0910 --lit-ust 0.1687 --tolerans 0.007 --kaynak "<notlar/literatur-cipa.md §3.1>"
```

## Protokol farkları
Ayrıntı `sonuclar/replikasyon-kapisi.md` §4'te. Özet: filtresiz (5-core değil), CE/len 50/dropout 0.5
(çıpa aralığı bunu kapsıyor), full ranking'de geçmiş maskesi yok (RecBole sıralı model davranışı), kapı
validation ile (literatür test). Epoch kısaltması yok: erken durdurma doğal yolla 53/61/66 epoch'ta bitti.

## Süre
- Eğitim (önceki çalışma, Colab T4): makine ölçümü yok. Ekran görüntülerinden ~99–110 s/epoch,
  53+61+66 = 180 epoch → kabaca ~5–5.5 GPU-saat (tahmin, metrics.json'a yazılmadı).
- İçe aktarım + yeniden değerlendirme (bu workspace): 3 × ~10 s CPU.
