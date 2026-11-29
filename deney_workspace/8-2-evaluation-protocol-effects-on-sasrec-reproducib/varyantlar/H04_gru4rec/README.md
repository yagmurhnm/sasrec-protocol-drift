# H04_gru4rec

**Ebeveynden farkı (tek cümle):** `baseline_L50` ile aynı tarif, yalnız `model: SASRec → GRU4Rec` (RecBole 1.2.1 varsayılanları).

Kart: `hipotezler/H04.md` (BULGU kartı, KULLANICI ONAYI 2026-10-14 B1). Ön-kayıt kopyası `sonuclar/muhurlu/H04_kart_onkayit.md`.
Beklenti: `kuyruk/h04-gru4rec.beklenti.json` (kuyruk adı `h04-gru4rec`).

## Beklenen nihai değerler (kart K2)
- GRU4Rec.yaml'dan: `embedding_size 64`, `hidden_size 128`, `num_layers 1`, `dropout_prob 0.3`, `loss_type CE`.
  Bunlar `config_dict`'e **yazılmaz** (özellikle `hidden_size`: SASRec.yaml'da 64, GRU4Rec.yaml'da 128).
- Ortak tarif `baseline_L50` ile aynı: `load_col inter [user_id, item_id, timestamp]`, `train_neg_sample_args: null`,
  `epochs 300`, `stopping_step 10`, `valid_metric NDCG@10`, `metrics [Recall, MRR, NDCG, Hit, Precision]`, `topk [10]`,
  `MAX_ITEM_LIST_LENGTH 50`, `train_batch_size 2048`, `enable_amp false`, `reproducibility true`. P1 LOO (RecBole varsayılanı).
- `param_sayisi` **319,232** (öğe gömmesi 3,707×64 + biassız GRU 3·(64·128+128·128) + dense 128×64+64).
- TF32 kapalı (matmul + cuDNN), AMP kapalı, deterministik algoritmalar, eğitimde `PYTHONHASHSEED = seed`.

## Nasıl koşulur
Koşucu `scripts/h04_egit.py --model GRU4Rec` (h03_egit.py'nin `--model` alan kopyası, L=50 sabit). Her koşum
`scripts/kosum.py` ile sarmalanır (`.done` yalnız kosum.py yazar), zorunlu anahtarlar
`epoch_sure_sn epoch_egitim_sn egitim_sure_sn tepe_bellek_mb param_sayisi`.

```bash
python scripts/kosum.py --kok . --varyant H04_gru4rec --seed 2020 --hipotez H04 --kuyruk h04-gru4rec --asama 1 \
  --run-id H04_gru4rec_duman_s2020 --zorunlu-anahtar epoch_sure_sn epoch_egitim_sn egitim_sure_sn tepe_bellek_mb param_sayisi \
  --kural '{"nan_kes":true,"min_adim":2,"alt_sinir":{"val_ndcg@10":0.005},"sabit_sn":3600,"ilerleme_zorunlu_sn":3600}' \
  -- python scripts/h04_egit.py --ws . --model GRU4Rec --seed 2020 --epochs 1 --ckpt-dir ckpt/H04_gru4rec_duman_s2020 --out-dir {RUN_DIR}
python varyantlar/H04_gru4rec/k2_config_farki.py --ws . --run runs/H04_gru4rec_duman_s2020   # K2 + param
```
- Aşama 1 (duman): yerel CPU, s2020, 1 epoch (yukarıdaki satır) + `H04ref_SASRec_duman_s2020`.
- Aşama 2 (ön-uçuş) ve 3 (tam): Colab A100, `colab/h04-gru4rec-a100.ipynb` (paket `colab/h04-paket.zip`,
  üretici `scripts/h04_defter_yap.py`, kullanıcı rehberi `colab/h04-README.md`). Sıralı, paralel = 1.
- Run adları aşamayı taşır: `H04_gru4rec_{duman,onucus,tam}_s<seed>`. Varyant adı üç aşamada da `H04_gru4rec`
  (beklenti kuralları bu adla yazıldı). Bu yüzden leaderboard'da **aşama filtresi** (yalnız `asama: 3`) uygulanır;
  replikasyon kapısı yalnız `H04_gru4rec_tam_s*` kopyalarını içeren scratch kökte koşulur (kart §Replikasyon kapısı).
- Ebeveyn olamaz (bulgu kartı); leaderboard'da ayrı model satırı.
