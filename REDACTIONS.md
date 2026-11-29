# Redactions

The MovieLens-1M license does not allow redistribution of the data. Files produced during the experiments that
contained user--item pairs or interaction timestamps were therefore edited before publication: the columns
listed below were removed and all other columns (user ID, rank of the target, NDCG@10/HR@10, history length,
bucket labels, etc.) were kept unchanged. The raw files are not distributed. Because their bytes changed, the
sha256 digests recorded for these files in the seal manifests no longer match (see `tools/verify_seals.py`).

The item IDs and timestamps can be rebuilt locally by preparing the data with
`deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/scripts/veri_hazirla.py` and rerunning the
evaluation scripts on the published checkpoints.

162 files in total.

| File pattern | Files | Removed columns |
|---|---|---|
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/colab/h02-sonuc-v2/runs/<run>/valid_per_sample.csv` | 1 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/colab/h02-sonuc/runs/<run>/valid_per_sample.csv` | 2 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/runs/<run>/preds_test.csv` | 48 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/runs/<run>/preds_valid.csv` | 45 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/runs/<run>/preds_valid.csv` | 23 | hedef_item_id, top10_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/runs/<run>/r9_kullanici.csv` | 3 | hedef |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/runs/<run>/valid_per_sample.csv` | 15 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/G2_nitel_panel.csv` | 1 | item_id, hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/faz15-betik/h03_ikincil/dogrula/H03_len200_tam_s<seed>_full/preds_valid.csv` | 3 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/faz15-betik/h03_ikincil/dogrula/baseline_L50_tam_s<seed>_full/preds_valid.csv` | 3 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/faz15-betik/h03_ikincil/dogrula/ithal_uni100_s<seed>/preds_valid.csv` | 1 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/faz15-betik/sinama_ithal_pop100_s<seed>/preds_valid.csv` | 1 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/hata-analizi-betik/cikti/maskeli_H03_len200_tam_s<seed>.csv` | 3 | hedef_item_id, valid_ts, son_egitim_ts, ilk_egitim_ts |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/hata-analizi-betik/cikti/maskeli_baseline_L50_tam_s<seed>.csv` | 3 | hedef_item_id, valid_ts, son_egitim_ts, ilk_egitim_ts |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s<seed>.csv` | 3 | hedef_item_id, valid_ts, son_egitim_ts, ilk_egitim_ts |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/hata-analizi-kullanici.csv` | 1 | hedef, valid_ts, son_egitim_ts, ilk_egitim_ts |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/varyantlar/H04_teshis/cikti/puan_H04_gru4rec_tam_s<seed>.csv` | 3 | hedef_item_id |
| `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/varyantlar/H04_teshis/cikti/puan_baseline_L50_tam_s<seed>.csv` | 3 | hedef_item_id |
