#!/usr/bin/env python3
"""H04 kapı K2 (tek değişken) + param denetimi. YALNIZ okuma: eğitim yok, test yok, model kurulmaz.

Bir H04 koşumunun (scripts/h04_egit.py) h04_ayrinti.json'undaki config_dict ve final_config_dict'i,
`baseline_L50_tam_s42` ile karşılaştırır:
  - config_dict: runs/baseline_L50_tam_s42/h03_ayrinti.json → config_dict (Colab A100 eğitim girdisi).
  - final_config_dict: ckpt/baseline_L50_tam_s42/SASRec-best.pth içindeki RecBole Config (izin listeli unpickler).
Hariç tutulan: yol ve cihaz anahtarları, seed; duman/ön-uçuşta aşamaya bağlı `epochs` (ayrıca raporlanır).

Kural (kart K2): fark yalnız `model` ve model yaml anahtarlarından oluşabilir. Model yaml anahtarları kurulu RecBole'un
properties/model/{GRU4Rec,SASRec}.yaml dosyalarından okunur: GRU4Rec'te 5 anahtar (embedding_size, hidden_size,
num_layers, dropout_prob, loss_type) eklenir/değişir; SASRec.yaml'a ait anahtarlar GRU4Rec config'inde bulunmaz
(model değişiminin kendisi). Bunun dışında bir fark → rc 6 (DUR). config_dict farkı (epochs hariç) → rc 6.
GRU4Rec anahtarları 64/128/1/0.3/CE değilse → rc 6. param_sayisi ≠ beklenen → rc 3 (İNCELE).

    python varyantlar/H04_gru4rec/k2_config_farki.py --ws . --run runs/H04_gru4rec_duman_s2020 [--json-out ...]
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np

for _ad, _es in [("float_", np.float64), ("complex_", np.complex128), ("unicode_", np.str_), ("bool8", np.bool_)]:
    if not hasattr(np, _ad):
        setattr(np, _ad, _es)
import torch  # noqa: E402
import yaml  # noqa: E402

YOL_CIHAZ = {"data_path", "checkpoint_dir", "device", "gpu_id", "local_rank", "single_spec", "show_progress"}
HARIC = YOL_CIHAZ | {"seed"}
GRU4REC_BEKLENEN = {"embedding_size": 64, "hidden_size": 128, "num_layers": 1, "dropout_prob": 0.3, "loss_type": "CE"}
PARAM_BEKLENEN = {"GRU4Rec": 319232, "SASRec": 340544}
IZINLI_SINIF = {  # varyantlar/HAKEM_ortak/ortak.py ile aynı liste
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


class _KisitliUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in IZINLI_SINIF or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"izin dışı sınıf: {module}.{name}")


kisitli_pickle = types.SimpleNamespace(Unpickler=_KisitliUnpickler, load=pickle.load, __name__="kisitli_pickle")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def model_yaml_anahtar(model):
    import recbole
    p = Path(recbole.__file__).parent / "properties" / "model" / f"{model}.yaml"
    return set((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).keys())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    ap.add_argument("--run", required=True, help="H04 run klasörü (h04_ayrinti.json, metrics.json, config.json)")
    ap.add_argument("--ref-run", default="runs/baseline_L50_tam_s42")
    ap.add_argument("--ref-ckpt", default="ckpt/baseline_L50_tam_s42/SASRec-best.pth")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    run = (ws / a.run).resolve() if not os.path.isabs(a.run) else Path(a.run)
    ay = json.loads((run / "h04_ayrinti.json").read_text(encoding="utf-8"))
    met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    asama = int(cfg.get("asama", 3))
    model = ay["model"]
    haric = HARIC | ({"epochs"} if asama < 3 else set())

    ref_ay = json.loads((ws / a.ref_run / "h03_ayrinti.json").read_text(encoding="utf-8"))
    ref_ckpt = ws / a.ref_ckpt
    cb = torch.load(ref_ckpt, map_location="cpu", pickle_module=kisitli_pickle, weights_only=False)
    ref_final = jsonable(dict(cb["config"].final_config_dict))
    run_final = ay["final_config_dict"]

    # 1) config_dict (eğitim girdisi)
    cd_ref, cd_run = ref_ay["config_dict"], ay["config_dict"]
    cd_fark = {k: {"baseline_L50": cd_ref.get(k), "H04": cd_run.get(k)} for k in sorted(set(cd_ref) | set(cd_run))
               if k not in haric and jsonable(cd_ref.get(k)) != jsonable(cd_run.get(k))}
    cd_asama = {k: {"baseline_L50": cd_ref.get(k), "H04": cd_run.get(k)} for k in sorted(haric - HARIC)
                if cd_ref.get(k) != cd_run.get(k)}

    # 2) final_config_dict
    fark = {k: {"baseline_L50": ref_final.get(k, "<yok>"), "H04": run_final.get(k, "<yok>")}
            for k in sorted(set(ref_final) | set(run_final))
            if k not in haric and ref_final.get(k, "<yok>") != run_final.get(k, "<yok>")}
    if model == "GRU4Rec":
        izinli = {"model"} | model_yaml_anahtar("GRU4Rec") | model_yaml_anahtar("SASRec")
    else:
        izinli = set()
    izin_disi = sorted(set(fark) - izinli)
    hiper = {k: run_final.get(k) for k in GRU4REC_BEKLENEN} if model == "GRU4Rec" else None
    hiper_ok = (hiper == GRU4REC_BEKLENEN) if model == "GRU4Rec" else True
    param = met.get("param_sayisi")
    param_ok = param == PARAM_BEKLENEN[model]

    sonuc = {
        "run": run.name, "model": model, "asama": asama,
        "referans": {"run": a.ref_run, "ckpt": a.ref_ckpt, "ckpt_sha256": sha256(ref_ckpt)},
        "haric_anahtarlar": sorted(haric),
        "config_dict_farki": cd_fark, "config_dict_asama_farki": cd_asama,
        "final_config_farki": fark,
        "final_fark_yalniz_GRU4Rec_yaml": sorted(k for k in fark if k in model_yaml_anahtar("GRU4Rec")) if model == "GRU4Rec" else [],
        "final_fark_yalniz_SASRec_yaml": sorted(k for k in fark if k in model_yaml_anahtar("SASRec")
                                                 and k not in model_yaml_anahtar("GRU4Rec")) if model == "GRU4Rec" else [],
        "izin_disi_fark": izin_disi,
        "gru4rec_anahtarlari": hiper, "gru4rec_anahtarlari_ok": hiper_ok,
        "param_sayisi": param, "param_beklenen": PARAM_BEKLENEN[model], "param_ok": param_ok,
    }
    if izin_disi or cd_fark or not hiper_ok:
        sonuc["karar"], rc = "DUR (K2: model dışı fark)", 6
    elif not param_ok:
        sonuc["karar"], rc = "İNCELE (param_sayisi ≠ beklenen; tam aşama başlamaz)", 3
    else:
        sonuc["karar"], rc = "GEÇTİ", 0
    metin = json.dumps(sonuc, indent=1, ensure_ascii=False)
    print(metin)
    if a.json_out:
        Path(a.json_out).write_text(metin + "\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
