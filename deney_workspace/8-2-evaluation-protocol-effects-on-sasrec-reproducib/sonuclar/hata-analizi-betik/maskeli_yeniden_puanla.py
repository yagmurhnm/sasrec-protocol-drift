#!/usr/bin/env python3
"""K3.5 hata analizi — geçmiş-maskeli full ranking karşı-olgusu (YALNIZ ÇIKARIM, eğitim YOK, test YOK).

RecBole 1.2.1 sıralı full ranking'de kullanıcının eğitim geçmişi aday kümesinden ÇIKARILMIYOR
(replikasyon-kapisi.md §5). Kang & McAuley resmî kodu ise eğitim öğelerini dışlıyor. Bu betik,
mühürlü checkpoint'lerle valid skorlarını RecBole'un kendi yolundan (Trainer._full_sort_batch_eval)
yeniden hesaplar ve kullanıcı başına:
  sira_maskesiz        = hedeften yüksek skorlu aday sayısı (preds_valid.csv sira_0 ile aynı olmalı)
  sira_maskeli         = aynı sayı, kullanıcının eğitim geçmişindeki öğeler hariç
  gecmis_ustte         = hedeften yüksek skorlu geçmiş öğesi sayısı
  gecmis_top10         = maskesiz top-10'daki geçmiş öğesi sayısı
  hedef_gecmiste       = hedef öğe kullanıcının eğitim geçmişinde mi (tekrar tüketim)
yazar: sonuclar/hata-analizi-betik/cikti/maskeli_<run_id>.csv

Eğitim geçmişi ham dosyadan, P1 bölmesinin bağ kuralıyla (kullanıcı içinde float32 timestamp'e göre
KARARLI sıralama, eşitlikte dosya sırası) kurulur: sıralı listenin son İKİ öğesi (valid + test) atılır,
SON öğenin (test) kimliğine bakılmaz. Doğrulama: sondan ikinci öğe == preds_valid.csv hedefi ve
geçmiş uzunluğu == gecmis_uzunlugu (her kullanıcı); uyuşmazlıkta DUR (rc=7).
test_data nesnesi data_preparation tarafından kurulur ama ÜZERİNDE DÖNÜLMEZ / evaluate ÇAĞRILMAZ.

Kullanım: <venv>/bin/python -I sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py --tmp <scratch>
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import csv
import json
import pickle
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.use_deterministic_algorithms(True)

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_seed

WS = Path(__file__).resolve().parents[2]
CIKTI = Path(__file__).resolve().parent / "cikti"

IZINLI_SINIF = {
    ("collections", "OrderedDict"),
    ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.dtypes", "UInt32DType"), ("numpy.dtypes", "Int64DType"), ("numpy.dtypes", "Float64DType"),
    ("recbole.config.configurator", "Config"),
    ("recbole.utils.enum_type", "ModelType"), ("recbole.utils.enum_type", "InputType"),
    ("recbole.utils.enum_type", "EvaluatorType"),
    ("recbole.model.sequential_recommender.sasrec", "SASRec"),
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"), ("torch", "device"),
    ("yaml.loader", "FullLoader"),
}


class _K(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in IZINLI_SINIF or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"izin dışı sınıf: {module}.{name}")


kp = types.SimpleNamespace(Unpickler=_K, load=pickle.load, __name__="kisitli_pickle")


def yukle(p):
    return torch.load(p, map_location="cpu", pickle_module=kp, weights_only=False)


# run_id -> (best ckpt, config kaynağı)
RUNLAR = {}
for s in (42, 1234, 2020):
    RUNLAR[f"baseline_ithal_s{s}"] = (f"rakip/checkpoints/seed_{s}/SASRec-best.pth", f"rakip/checkpoints/seed_{s}/SASRec-last.pth")
    RUNLAR[f"baseline_L50_tam_s{s}"] = (f"ckpt/baseline_L50_tam_s{s}/SASRec-best.pth", f"runs/baseline_L50_tam_s{s}/h03_ayrinti.json")
    RUNLAR[f"H03_len200_tam_s{s}"] = (f"ckpt/H03_len200_tam_s{s}/SASRec-best.pth", f"runs/H03_len200_tam_s{s}/h03_ayrinti.json")


def egitim_gecmisi():
    """user_token -> (eğitim öğe token listesi, valid öğe token, valid ts, son eğitim ts, ilk eğitim ts). Test öğesine bakılmaz."""
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", dtype={0: str, 1: str})
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    out = {}
    for u, g in df.groupby("user_id", sort=False):
        it = g["item_id"].tolist(); ts = g["timestamp"].tolist()
        n = len(it)
        out[u] = (it[: n - 2], it[n - 2], ts[n - 2], ts[n - 3], ts[0])  # it[n-1] (test) KULLANILMAZ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True, help="RecBole log/ckpt dizinleri için geçici klasör (scratch)")
    ap.add_argument("--run", nargs="*", default=list(RUNLAR))
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.tmp).resolve(); tmp.mkdir(parents=True, exist_ok=True)
    gec = egitim_gecmisi()
    ozet = {}
    for run in a.run:
        ck_p, cfg_p = RUNLAR[run]
        cb = yukle(WS / ck_p)
        cfg_dict = dict(yukle(WS / cfg_p)["config_dict"]) if cfg_p.endswith(".pth") else \
            dict(json.loads((WS / cfg_p).read_text(encoding="utf-8"))["config_dict"])
        cfg_dict["data_path"] = str(WS / "data")
        cfg_dict["checkpoint_dir"] = str(tmp / "_ckpt_bos")
        cfg_dict["show_progress"] = False
        cfg_dict["device"] = "cpu"
        cfg_dict["use_gpu"] = False
        os.chdir(tmp)
        config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
        assert str(config["device"]) == "cpu"
        init_seed(config["seed"], config["reproducibility"])
        dataset = create_dataset(config)
        train_data, valid_data, _test_YOK = data_preparation(config, dataset)  # test KULLANILMAZ
        model = SASRec(config, train_data.dataset)
        model.load_state_dict(cb["state_dict"]); model.load_other_parameter(cb.get("other_parameter"))
        model.eval()
        trainer = Trainer(config, model)
        trainer.tot_item_num = valid_data._dataset.item_num  # Trainer.evaluate ile aynı atama
        uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
        preds = pd.read_csv(WS / "runs" / run / "preds_valid.csv", dtype={"user_id": str, "hedef_item_id": str})
        preds = preds.set_index("user_id")
        satir = []
        sapma = []
        with torch.no_grad():
            for batch in valid_data:
                inter, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
                uids = inter[uid_f][pos_u].tolist()
                for j, u in enumerate(uids):
                    ut = dataset.id2token(uid_f, u)
                    tr, v_it, v_ts, son_ts, ilk_ts = gec[ut]
                    ht = dataset.id2token(iid_f, int(pos_i[j]))
                    if ht != v_it or ht != preds.at[ut, "hedef_item_id"] or len(tr) != int(preds.at[ut, "gecmis_uzunlugu"]):
                        print(f"[maske] DUR {run} kullanıcı {ut}: hedef/geçmiş uyuşmazlığı", flush=True)
                        return 7
                    sc = scores[pos_u[j]]
                    hs = sc[pos_i[j]]
                    ust = sc > hs
                    hid = torch.as_tensor(dataset.token2id(iid_f, tr), dtype=torch.long)
                    gmask = torch.zeros_like(ust); gmask[hid] = True
                    top10 = torch.topk(sc, 10).indices
                    r = int(ust.sum())
                    rp = int(preds.at[ut, "sira_0"])
                    if r != rp:  # GPU-eğitimli ağırlıkların CPU skoru: top-10 dışında ±1 kayan nokta eşitliği kabul (H03 kartı: 2/6040)
                        sapma.append((ut, rp, r))
                    if abs(r - rp) > 1 or (r != rp and min(r, rp) < 10):
                        print(f"[maske] DUR {run} kullanıcı {ut}: sıra {r} ≠ preds {preds.at[ut, 'sira_0']}", flush=True)
                        return 8
                    satir.append({
                        "user_id": ut, "hedef_item_id": ht,
                        "sira_maskesiz": r, "sira_preds": rp,
                        "sira_maskeli": int((ust & ~gmask).sum()),
                        "gecmis_ustte": int((ust & gmask).sum()),
                        "gecmis_top10": int(gmask[top10].sum()),
                        "hedef_gecmiste": int(ht in set(tr)),
                        "valid_ts": int(v_ts), "son_egitim_ts": int(son_ts), "ilk_egitim_ts": int(ilk_ts),
                    })
        with open(CIKTI / f"maskeli_{run}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(satir[0])); w.writeheader(); w.writerows(satir)
        d = pd.DataFrame(satir)
        nd = lambda r: np.where(r < 10, 1.0 / np.log2(r + 2), 0.0)
        ozet[run] = {"n": len(d), "ndcg_maskesiz": float(nd(d.sira_maskesiz).mean()),
                     "ndcg_maskeli": float(nd(d.sira_maskeli).mean()),
                     "hit_maskesiz": float((d.sira_maskesiz < 10).mean()), "hit_maskeli": float((d.sira_maskeli < 10).mean()),
                     "ort_gecmis_top10": float(d.gecmis_top10.mean()), "hedef_gecmiste_n": int(d.hedef_gecmiste.sum()),
                     "preds_sira_sapmasi_(kullanici,preds,cpu)": sapma}
        print(f"[maske] {run} {json.dumps(ozet[run])}", flush=True)
    (CIKTI / "maskeli_ozet.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
