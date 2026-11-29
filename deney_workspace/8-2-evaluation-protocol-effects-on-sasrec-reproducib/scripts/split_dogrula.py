#!/usr/bin/env python3
"""Kosum oncesi split dogrulamasi (V3): RecBole'un o an urettigi bolme, data/splits/*.json'daki
parmak iziyle birebir ayni mi? Farkliysa sifir-olmayan kodla cikar (kosum baslatilmaz).

    python -I scripts/split_dogrula.py --ws <WS> --protokol P1_LOO
    python -I scripts/split_dogrula.py --ws <WS> --protokol P2_TO_RS811

Parmak izi = sha256( int64 dizisi [user_token, item_token, gercek_unix_saniye] ), RecBole'un
build() ciktisindaki satir sirasiyla (train / valid / test ayri ayri).
"""
import argparse
import importlib.util
import json
import os
import sys

import pandas as pd
import numpy as np

# NumPy 2 uyumluluğu (Colab): RecBole 1.2.1 Config np.float_ vb. kullanır; veri_hazirla.py RecBole'u
# yamasız içe aktardığı için ilk eğitim defterindeki yama burada, RecBole'dan ÖNCE uygulanır.
for _ad, _es in [('float_', np.float64), ('complex_', np.complex128),
                 ('unicode_', np.str_), ('bool8', np.bool_)]:
    if not hasattr(np, _ad):
        setattr(np, _ad, _es)

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("veri_hazirla", os.path.join(HERE, "veri_hazirla.py"))
vh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vh)

PROTOKOLLER = {
    "P1_LOO": ("ml-1m_P1_LOO.json", None),
    "P2_TO_RS811": ("ml-1m_P2_TO_RS811.json",
                    {"eval_args": {"split": {"RS": [0.8, 0.1, 0.1]}, "order": "TO", "group_by": None, "mode": "full"}}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    ap.add_argument("--protokol", required=True, choices=sorted(PROTOKOLLER))
    ap.add_argument("--seed", type=int, default=2020)
    a = ap.parse_args()
    ws = os.path.abspath(a.ws)
    data_dir = os.path.join(ws, "data")
    fn, extra = PROTOKOLLER[a.protokol]
    ref = json.load(open(os.path.join(data_dir, "splits", fn)))["parmak_izi_sha256"]
    inter = pd.read_csv(os.path.join(data_dir, "ml-1m", "ml-1m.inter"), sep="\t", header=0)
    inter.columns = ["user_id", "item_id", "rating", "timestamp"]
    inter = inter.astype(np.int64)
    tmp = os.path.join(data_dir, "_recbole_tmp"); os.makedirs(tmp, exist_ok=True); os.chdir(tmp)
    sys.argv = sys.argv[:1]  # RecBole Config komut satirini okumasin
    _, _, _, parts, _ = vh.build_protocol(data_dir, extra=extra, seed=a.seed)
    parts = vh.attach_true_ts(parts, inter)
    os.chdir(ws)
    try:
        os.rmdir(tmp)
    except OSError:
        pass
    now = {n: vh.fingerprint(p) for n, p in zip(("train", "valid", "test"), parts)}
    ok = all(now[k] == ref[k] for k in ref)
    print(json.dumps({"protokol": a.protokol, "seed": a.seed, "ayni": ok, "simdi": now, "kayitli": ref}, indent=1))
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
