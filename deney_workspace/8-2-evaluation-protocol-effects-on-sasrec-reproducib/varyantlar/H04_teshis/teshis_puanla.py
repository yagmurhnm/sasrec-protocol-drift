#!/usr/bin/env python3
"""H04 KIRMIZI teşhisi — valid kimliği + girdi yolu/sızıntı + maskeli yeniden puanlama (YALNIZ ÇIKARIM).

Eğitim YOK. Test YOK: data_preparation test yükleyicisini kurar, üzerinde dönülmez, evaluate çağrılmaz.
Kart: hipotezler/H04.md §Replikasyon kapısı (KIRMIZI üst uç → teşhis). Yeni bir eşik ya da karar kuralı tanımlamaz.

Her run (Colab A100'de eğitilmiş `<Model>-best.pth`) için yerel CPU'da:
  1. Valid kimliği: RecBole `Trainer.evaluate(valid_data)` (resmî örnek-ortalaması) ↔ metrics.json val_* (4 ondalık);
     örnek başına sıra ↔ valid_per_sample.csv (H02 emsali: |Δsıra| ≤ 1, top-10 sınırını geçen 0, NDCG fark toplamı 0;
     kullanıcı ortalaması 6 ondalık).
  2. Girdi yolu: hedef öğe modele giren dizide mi (item_seq[:len]); item_seq_len == min(eğitim geçmişi, L);
     item_seq[:len] == eğitim geçmişinin son len öğesi (ham dosya, P1 bağ kuralı); dolgu sağda ve 0 mı.
  3. gather_indexes(len−1): (a) dolgu konumlarına HEDEF öğe yazılınca seq_output değişiyor mu (nedensellik / sızıntı
     yolu sınaması); (b) GRU4Rec için yalnız gerçek öğeler üzerinde (pack_padded_sequence) hesaplanan son durum ile
     forward() çıktısı aynı mı.
  4. Maskeli yeniden puanlama (K3.5 tanımı, sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py ile aynı yol):
     sira_maskeli (eğitim öğeleri aday dışı), gecmis_ustte, gecmis_top10 (h10), hedef_gecmiste.
Çıktı: varyantlar/H04_teshis/cikti/puan_<run>.csv ve ozet_<run>.json

Kullanım: <venv>/bin/python -I varyantlar/H04_teshis/teshis_puanla.py --tmp <scratch> --run H04_gru4rec_tam_s42 ...
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":  # değerlendirmede 0 (kart kuralı)
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import csv
import importlib.util
import json
import math
import pickle
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.use_deterministic_algorithms(True)

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import GRU4Rec, SASRec
from recbole.trainer import Trainer
from recbole.utils import init_seed

WS = Path(__file__).resolve().parents[2]
CIKTI = Path(__file__).resolve().parent / "cikti"
MODELLER = {"GRU4Rec": GRU4Rec, "SASRec": SASRec}

# mevcut K3.5 maskeli yolu: eğitim geçmişi kurucusu ve izin listesi oradan alınır (kopya değil)
_sp = importlib.util.spec_from_file_location("maskeli", WS / "sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py")
_m = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_m)
egitim_gecmisi = _m.egitim_gecmisi
IZINLI = set(_m.IZINLI_SINIF) | {("recbole.model.sequential_recommender.gru4rec", "GRU4Rec")}


class _K(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in IZINLI or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"izin dışı sınıf: {module}.{name}")


kp = types.SimpleNamespace(Unpickler=_K, load=pickle.load, __name__="kisitli_pickle")


def yukle(p):
    return torch.load(p, map_location="cpu", pickle_module=kp, weights_only=False)


def run_bilgi(run):
    if run.startswith("H04_gru4rec"):
        return "GRU4Rec", WS / f"ckpt/{run}/GRU4Rec-best.pth", WS / f"runs/{run}/h04_ayrinti.json"
    if run.startswith("baseline_L50"):
        return "SASRec", WS / f"ckpt/{run}/SASRec-best.pth", WS / f"runs/{run}/h03_ayrinti.json"
    raise SystemExit(f"bilinmeyen run {run}")


def nd(r):
    return np.where(r < 10, 1.0 / np.log2(r + 2), 0.0)


def bir_run(run, tmp, gec):
    model_ad, ck_p, ay_p = run_bilgi(run)
    cb = yukle(ck_p)
    ayr = json.loads(ay_p.read_text(encoding="utf-8"))
    cfg = dict(ayr["config_dict"])
    cfg.update({"data_path": str(WS / "data") + "/", "checkpoint_dir": str(tmp / "_ckpt_bos"), "show_progress": False,
                "device": "cpu", "use_gpu": False})
    os.chdir(tmp)
    config = Config(model=model_ad, dataset="ml-1m", config_dict=cfg)
    assert str(config["device"]) == "cpu"
    # checkpoint içindeki Config ile model anahtarları aynı mı (K2 tekrarı, checkpoint tarafı)
    ck_cfg = cb["config"]
    k2 = {}
    for k in ["MAX_ITEM_LIST_LENGTH", "eval_args", "metrics", "topk", "valid_metric", "train_neg_sample_args",
              "loss_type", "embedding_size", "hidden_size", "num_layers", "dropout_prob", "hidden_dropout_prob",
              "attn_dropout_prob", "n_layers", "n_heads", "inner_size", "train_batch_size", "eval_batch_size",
              "learning_rate", "weight_decay", "epochs", "stopping_step", "eval_step", "load_col", "enable_amp",
              "ITEM_LIST_LENGTH_FIELD", "LIST_SUFFIX", "user_inter_num_interval", "item_inter_num_interval",
              "val_interval", "filter_inter_by_user_or_item", "repeatable", "loss_decimal_place", "metric_decimal_place"]:
        try:
            v_ck = ck_cfg[k]
        except Exception:
            v_ck = "<yok>"
        try:
            v_lo = config[k]
        except Exception:
            v_lo = "<yok>"
        k2[k] = {"ckpt": repr(v_ck), "yerel": repr(v_lo), "ayni": repr(v_ck) == repr(v_lo)}
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, _test_YOK = data_preparation(config, dataset)  # test KULLANILMAZ
    model = MODELLER[model_ad](config, train_data.dataset)
    model.load_state_dict(cb["state_dict"]); model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    trainer = Trainer(config, model)
    resmi = {k: float(v) for k, v in trainer.evaluate(valid_data, load_best_model=False, show_progress=False).items()}
    trainer.tot_item_num = valid_data._dataset.item_num
    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    seq_f, len_f = model.ITEM_SEQ, model.ITEM_SEQ_LEN
    L = int(config["MAX_ITEM_LIST_LENGTH"])
    vps_p = WS / "runs" / run / "valid_per_sample.csv"
    if not vps_p.exists():  # baseline_L50 (h03 biçimi): örnek başına sıra preds_valid.csv'de
        vps_p = WS / "runs" / run / "preds_valid.csv"
    vps = pd.read_csv(vps_p, dtype={"user_id": str, "hedef_item_id": str}).set_index("user_id")
    satir = []
    neden_fark, paket_fark = 0.0, 0.0
    neden_n = 0
    with torch.no_grad():
        for batch in valid_data:
            inter, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
            seq = inter[seq_f]; ln = inter[len_f]
            # (3a) nedensellik: dolgu konumlarına hedef öğe yazılınca çıktı değişmemeli
            seq_out = model.forward(seq, ln)
            seq2 = seq.clone()
            hedef_row = torch.empty(len(seq), dtype=torch.long)
            hedef_row[pos_u] = pos_i
            for r in range(len(seq)):
                if int(ln[r]) < L:
                    seq2[r, int(ln[r]):] = hedef_row[r]; neden_n += 1
            seq_out2 = model.forward(seq2, ln)
            neden_fark = max(neden_fark, float((seq_out - seq_out2).abs().max()))
            # (3b) GRU4Rec: yalnız gerçek öğeler üzerinde paketli GRU → son durum
            if model_ad == "GRU4Rec":
                emb = model.item_embedding(seq)
                pk = torch.nn.utils.rnn.pack_padded_sequence(emb, ln.cpu(), batch_first=True, enforce_sorted=False)
                _, h = model.gru_layers(pk)
                son = model.dense(h[-1])
                paket_fark = max(paket_fark, float((son - seq_out).abs().max()))
            uids = inter[uid_f][pos_u].tolist()
            for j, u in enumerate(uids):
                ut = dataset.id2token(uid_f, u)
                tr, v_it, _, _, _ = gec[ut]
                ht = dataset.id2token(iid_f, int(pos_i[j]))
                row = int(pos_u[j])
                n_in = int(ln[row])
                giris = seq[row, :n_in].tolist()
                dolgu = seq[row, n_in:].tolist()
                beklenen = list(dataset.token2id(iid_f, tr[-L:])) if len(tr) else []
                sc = scores[row]
                hs = sc[pos_i[j]]
                ust = sc > hs
                hid = torch.as_tensor(dataset.token2id(iid_f, tr), dtype=torch.long)
                gmask = torch.zeros_like(ust); gmask[hid] = True
                top10 = torch.topk(sc, 10).indices
                r = int(ust.sum())
                satir.append({
                    "user_id": ut, "hedef_item_id": ht, "hedef_eslesme": int(ht == v_it == vps.at[ut, "hedef_item_id"]),
                    "sira_cpu": r, "sira_colab": int(vps.at[ut, "sira_0"]),
                    "sira_maskeli": int((ust & ~gmask).sum()),
                    "gecmis_ustte": int((ust & gmask).sum()),
                    "gecmis_top10": int(gmask[top10].sum()),
                    "hedef_gecmiste": int(ht in set(tr)),
                    "hedef_girdide": int(int(pos_i[j]) in set(giris)),
                    "girdi_uzunlugu": n_in, "gecmis_uzunlugu": len(tr),
                    "uzunluk_ok": int(n_in == min(len(tr), L)),
                    "girdi_son_L_esit": int(giris == beklenen),
                    "dolgu_sag_sifir": int(all(x == 0 for x in dolgu) and all(x != 0 for x in giris)),
                    "esit_skor": int((sc == hs).sum()) - 1,
                })
    CIKTI.mkdir(parents=True, exist_ok=True)
    with open(CIKTI / f"puan_{run}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satir[0])); w.writeheader(); w.writerows(satir)
    d = pd.DataFrame(satir)
    m = json.loads((WS / "runs" / run / "metrics.json").read_text(encoding="utf-8"))
    dr = d.sira_cpu - d.sira_colab
    top10_gecen = int(((d.sira_cpu < 10) != (d.sira_colab < 10)).sum())
    nd_cpu, nd_col = nd(d.sira_cpu.values), nd(d.sira_colab.values)
    metrik_kars = {k: {"colab": m.get(f"val_{k}"), "cpu": round(v, 6), "ayni_4": round(v, 4) == round(m.get(f"val_{k}"), 4)}
                   for k, v in resmi.items()}
    ozet = {
        "run": run, "model": model_ad, "ckpt": str(ck_p.relative_to(WS)), "n": len(d),
        "k2_ckpt_vs_yerel_config": k2, "k2_hepsi_ayni": all(v["ayni"] for v in k2.values()),
        "kimlik": {
            "resmi_metrik": metrik_kars, "resmi_hepsi_ayni_4": all(v["ayni_4"] for v in metrik_kars.values()),
            "kullanici_ort_cpu": round(float(nd_cpu.mean()), 6), "kullanici_ort_colab": m.get("val_ndcg@10_kullanici_ort"),
            "kullanici_ort_colab_csv": round(float(nd_col.mean()), 6),
            "kullanici_ort_ayni_6": round(float(nd_cpu.mean()), 6) == round(float(m.get("val_ndcg@10_kullanici_ort", nd_col.mean())), 6),
            "sira_farkli_n": int((dr != 0).sum()), "max_abs_dsira": int(dr.abs().max()), "top10_sinir_gecen": top10_gecen,
            "ornek_ndcg_fark_toplami": float((nd_cpu - nd_col).sum()),
            "sapmalar": d.loc[dr != 0, ["user_id", "sira_colab", "sira_cpu"]].values.tolist()[:20],
        },
        "girdi_yolu": {
            "hedef_eslesme_n": int(d.hedef_eslesme.sum()), "hedef_girdide_n": int(d.hedef_girdide.sum()),
            "hedef_gecmiste_n": int(d.hedef_gecmiste.sum()), "uzunluk_ok_n": int(d.uzunluk_ok.sum()),
            "girdi_son_L_esit_n": int(d.girdi_son_L_esit.sum()), "dolgu_sag_sifir_n": int(d.dolgu_sag_sifir.sum()),
            "girdi_uzunlugu_dagilim": {"min": int(d.girdi_uzunlugu.min()), "max": int(d.girdi_uzunlugu.max()),
                                       "L_dolu_n": int((d.girdi_uzunlugu == L).sum())},
            "nedensellik_dolguya_hedef_max_abs_fark": neden_fark, "nedensellik_sinanan_satir": neden_n,
            "paketli_gru_son_durum_max_abs_fark": paket_fark if model_ad == "GRU4Rec" else None,
            "esit_skorlu_kullanici_n": int((d.esit_skor > 0).sum()),
        },
        "maskeli": {
            "ndcg_full": float(nd(d.sira_cpu.values).mean()), "ndcg_maskeli": float(nd(d.sira_maskeli.values).mean()),
            "hit_full": float((d.sira_cpu < 10).mean()), "hit_maskeli": float((d.sira_maskeli < 10).mean()),
            "h10_ort_gecmis_top10": float(d.gecmis_top10.mean()), "gecmis_ustte_ort": float(d.gecmis_ustte.mean()),
            "gecmis_ustte_medyan": float(d.gecmis_ustte.median()),
            "maskeli_gt_full_n": int((d.sira_maskeli > d.sira_cpu).sum()),
        },
    }
    (CIKTI / f"ozet_{run}.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[teshis] {run} kimlik={json.dumps(ozet['kimlik'], ensure_ascii=False)}", flush=True)
    print(f"[teshis] {run} girdi={json.dumps(ozet['girdi_yolu'], ensure_ascii=False)}", flush=True)
    print(f"[teshis] {run} maskeli={json.dumps(ozet['maskeli'], ensure_ascii=False)} k2_ayni={ozet['k2_hepsi_ayni']}", flush=True)
    return ozet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--run", nargs="+", required=True)
    a = ap.parse_args()
    tmp = Path(a.tmp).resolve(); tmp.mkdir(parents=True, exist_ok=True)
    gec = egitim_gecmisi()
    for run in a.run:
        bir_run(run, tmp, gec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
