#!/usr/bin/env python3
"""Kimlik kapısı teşhisi (YALNIZ VALID; test_data değerlendirilmez/iterasyon yok).

Kapı, mühürlü SASRec-best.pth ile yerel CPU'da yeniden üretilen P2 full valid sıralarını Colab GPU'da yazılmış
`runs/H02_P2_tam_s<seed>/valid_per_sample.csv` ile örnek düzeyinde karşılaştırır. Bu betik uyuşmayan örneklerin
nedenini ölçer:
  (1) best.pth: uyuşmayan örneklerde hedef skoru ile sırası değişen rakip öğe skoru arasındaki fark (float32 ulp ölçeği mi?),
      |Δsıra|, top-10 sınırını geçen var mı, örnek başına NDCG farkı;
  (2) karşıt örnek: aynı seed'in SASRec-last.pth ağırlıkları (farklı epoch) ile aynı karşılaştırma — "yanlış checkpoint"
      olsaydı uyuşmazlığın ölçeği.
  (3) tüm valid örneklerinde hedefe en yakın rakip skor farkının dağılımı (sayısal eşitlik yakınlığı ne kadar yaygın).

  python varyantlar/K5_test_H02/kapi_tani.py --seed 42 --out <json>
"""
import os
import sys

_seed = sys.argv[sys.argv.index("--seed") + 1]
if os.environ.get("PYTHONHASHSEED") != _seed:
    os.environ["PYTHONHASHSEED"] = _seed
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.use_deterministic_algorithms(True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_degerlendir_p2 as K  # noqa: E402  (izin listeli unpickler, sha256, P2_EVAL)

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import SASRec
from recbole.utils import init_seed

WS = K.WS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = a.seed
    run_ref = f"H02_P2_tam_s{s}"
    muhur = json.loads((WS / K.MUHUR).read_text(encoding="utf-8"))["ckpt"]["checkpointler"]
    yollar = {"best": f"ckpt/{run_ref}/SASRec-best.pth", "last": f"ckpt/{run_ref}/SASRec-last.pth"}
    for k, p in yollar.items():
        assert K.sha256(WS / p) == muhur[p]["sha256"], f"mühür {p}"
    best, last = K.guvenli_yukle(WS / yollar["best"]), K.guvenli_yukle(WS / yollar["last"])
    cfg = dict(last["config_dict"])
    tmp = Path(tempfile.mkdtemp(prefix="kapi_tani_"))
    cfg.update({"data_path": str(WS / "data"), "checkpoint_dir": str(tmp / "c"), "show_progress": False,
                "eval_args": dict(K.P2_EVAL, mode={"valid": "full", "test": "full"})})
    os.chdir(tmp)
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg)
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, _ = data_preparation(config, dataset)
    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]

    ref = pd.read_csv(WS / "runs" / run_ref / "valid_per_sample.csv", dtype={"user_id": str, "hedef_item_id": str})
    refd = {(u, i): (int(r), int(e)) for u, i, r, e in zip(ref["user_id"], ref["hedef_item_id"], ref["sira_0"], ref["esit_skor_sayisi"])}

    def kos(state):
        model = SASRec(config, train_data.dataset)
        model.load_state_dict(state)
        model.eval()
        kay = {}
        gaps = []
        with torch.no_grad():
            for batch in valid_data:
                inter, hist, pos_u, pos_i = batch
                sc = model.full_sort_predict(inter).view(-1, int(dataset.item_num))
                sc[:, 0] = -np.inf
                hedef = sc[pos_u, pos_i]
                satir = sc[pos_u]
                r = (satir > hedef.unsqueeze(1)).sum(1)
                e = (satir == hedef.unsqueeze(1)).sum(1) - 1
                d = (satir - hedef.unsqueeze(1)).abs()
                d[torch.arange(len(pos_u)), pos_i] = np.inf
                g = d.min(1).values / hedef.abs().clamp_min(1e-12)
                for j in range(len(pos_u)):
                    key = (dataset.id2token(uid_f, int(inter[uid_f][pos_u[j]])), dataset.id2token(iid_f, int(pos_i[j])))
                    kay[key] = (int(r[j]), int(e[j]), float(hedef[j]), float(g[j]))
                gaps.append(g.numpy())
        return kay, np.concatenate(gaps)

    def nd(x):
        return (1.0 / math.log2(x + 2)) if x < 10 else 0.0

    out = {"seed": s, "test_degerlendirildi": False}
    for ad, state in (("best", best["state_dict"]), ("last", last["state_dict"])):
        kay, gaps = kos(state)
        uy = [k for k in kay if kay[k][0] != refd[k][0] or kay[k][1] != refd[k][1]]
        dr = [kay[k][0] - refd[k][0] for k in uy]
        top10 = [k for k in uy if (kay[k][0] < 10) != (refd[k][0] < 10)]
        ndf = [nd(kay[k][0]) - nd(refd[k][0]) for k in uy]
        out[ad] = {
            "epoch": int(best["epoch"]) if ad == "best" else int(last["epoch"]),
            "uyusmayan_ornek": len(uy), "oran": len(uy) / len(kay),
            "max_abs_delta_sira": int(max(map(abs, dr))) if dr else 0,
            "top10_siniri_gecen": len(top10),
            "ornek_ndcg_farki_toplam": float(sum(ndf)),
            "ndcg@10_ornek_ort": float(np.mean([nd(v[0]) for v in kay.values()])),
            "ilk": [{"u": k[0], "i": k[1], "csv": list(refd[k]), "cpu": list(kay[k][:2]), "hedef_skor": kay[k][2],
                     "en_yakin_rakip_goreli_fark": kay[k][3]} for k in uy[:20]],
            "en_yakin_rakip_goreli_fark_dagilimi": {
                "lt_1e-7": int((gaps < 1e-7).sum()), "lt_1e-6": int((gaps < 1e-6).sum()), "lt_1e-5": int((gaps < 1e-5).sum()),
                "medyan": float(np.median(gaps))},
        }
        print(f"[kapi_tani] s{s} {ad}: uyuşmayan {len(uy)} / {len(kay)}, max|Δsıra| {out[ad]['max_abs_delta_sira']}, "
              f"top10 sınırı {len(top10)}", flush=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
