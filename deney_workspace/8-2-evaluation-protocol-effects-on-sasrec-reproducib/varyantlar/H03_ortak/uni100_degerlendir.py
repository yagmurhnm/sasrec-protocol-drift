#!/usr/bin/env python3
"""H03 ikincil metrik köprüsü: YALNIZ DEĞERLENDİRME (yeniden eğitim yok). H03 tam aşamasının
SASRec-best.pth checkpoint'ini (Colab A100) yükler, eğitim config_dict'ine yalnız `--override` YAML'ındaki
`eval_args`'ı uygular ve RecBole 1.2.1 `Trainer.evaluate(valid_data, load_best_model=False)` ile
VALIDATION metriklerini hesaplar. TEST DEĞERLENDİRMESİ ÇAĞRILMAZ (M4).

H01 köprüsünden (`varyantlar/H01_ortak/degerlendir.py`) uyarlandı; değerlendirme sırası birebir aynı:
PYTHONHASHSEED=0 → Config → init_seed → create_dataset → data_preparation → model → Trainer → valid evaluate.
Bu sıra korunduğu için aynı seed'de uni100 negatifleri H01'dekiyle aynı RNG akışından gelir. Farklar:
  * checkpoint ve config kaynağı parametre (H03: ckpt/<run>/SASRec-best.pth + runs/<run>/h03_ayrinti.json;
    SASRec-last.pth zip'te yok). Doğrulama için K3 checkpoint'i + SASRec-last.pth de verilebilir.
  * mühür: sonuclar/muhurlu/H03_MUHUR.json (veya MUHUR.json) ile sha256 eşleşmesi.
  * checkpoint güvenilmeyen kaynaktan (Colab zip) geldiği için pickle, izin listesi dışındaki her sınıfı
    reddeden kısıtlı bir unpickler ile açılır.
  * negatif tanısı yerine negatiflerin sha256 özeti yazılır (L50/L200 aynı seed'de aynı negatifleri görmeli).

    python scripts/kosum.py --kok . --run-id H03_len200_uni100_s42 --varyant H03_len200_uni100 --seed 42 \
       --kaynak-turu yeniden_degerlendirme --hipotez H03 --ebeveyn H03_len200_tam_s42 --kuyruk h03-uni100 --asama 3 \
       -- <venv>/bin/python varyantlar/H03_ortak/uni100_degerlendir.py --ckpt ckpt/H03_len200_tam_s42/SASRec-best.pth \
          --cfg runs/H03_len200_tam_s42/h03_ayrinti.json --override varyantlar/H01_uni100/override.yaml \
          --muhur sonuclar/muhurlu/H03_MUHUR.json --seed 42 --out {RUN_DIR}/metrics.json

Çıkış: 0 tamam · 3 mühür uyuşmazlığı · 4 izin dışı pickle sınıfı · 5 cihaz · 6 config farkı eval_args dışında
· 7 kullanıcı-bazlı yeniden hesap RecBole ile uyuşmuyor.
"""
import os
import sys

HASH_SEED = "0"  # H01 köprüsüyle aynı
if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
    os.environ["PYTHONHASHSEED"] = HASH_SEED
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import math
import pickle
import platform
import shutil
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

torch.use_deterministic_algorithms(True)

import recbole
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataloader import FullSortEvalDataLoader
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_seed

WS = Path(__file__).resolve().parents[2]
YOL_CIHAZ = {"data_path", "checkpoint_dir", "device", "gpu_id", "local_rank", "single_spec", "show_progress"}
IZINLI_FARK = {"eval_args", "valid_neg_sample_args", "test_neg_sample_args"}

# --- Kısıtlı unpickler: yalnız bu (modül, ad) çiftleri çözülebilir ---------------------------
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
REDDEDILEN = []


class _KisitliUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in IZINLI_SINIF or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        REDDEDILEN.append(f"{module}.{name}")
        raise pickle.UnpicklingError(f"izin dışı sınıf: {module}.{name}")


kisitli_pickle = types.SimpleNamespace(Unpickler=_KisitliUnpickler, load=pickle.load, __name__="kisitli_pickle")


def guvenli_yukle(p: Path):
    return torch.load(p, map_location="cpu", pickle_module=kisitli_pickle, weights_only=False)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="WS'ye göreli SASRec-best.pth")
    ap.add_argument("--cfg", required=True, help="h03_ayrinti.json (config_dict) veya SASRec-last.pth (config_dict)")
    ap.add_argument("--override", required=True, help="varyantlar/<ad>/override.yaml (yalnız eval_args)")
    ap.add_argument("--muhur", required=True, help="sonuclar/muhurlu/H03_MUHUR.json veya MUHUR.json")
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cihaz", default="cpu")
    a = ap.parse_args()
    rd = Path(a.out).resolve().parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()

    ov_path = WS / a.override
    override = yaml.safe_load(ov_path.read_text(encoding="utf-8"))
    assert set(override) == {"eval_args"}, f"override yalnız eval_args içermeli: {list(override)}"
    mod = override["eval_args"]["mode"]["valid"]
    assert override["eval_args"]["mode"]["test"] == mod

    # --- 1) Mühür ---------------------------------------------------------------------------
    ck = WS / a.ckpt
    muhur = json.loads((WS / a.muhur).read_text(encoding="utf-8"))["checkpointler"]
    anahtar = a.ckpt if a.ckpt in muhur else str(Path(a.ckpt).relative_to("rakip/checkpoints")) if a.ckpt.startswith("rakip/checkpoints/") else a.ckpt
    sha = sha256(ck)
    bek = (muhur.get(anahtar) or {}).get("sha256")
    print(f"[h03u] mod={mod} seed={a.seed} ckpt={a.ckpt} sha256 eşleşme: {sha == bek}", flush=True)
    if sha != bek:
        print("[h03u] DUR: sha256 mühürle uyuşmuyor", flush=True)
        return 3

    # --- 2) Güvenli yükleme + config ----------------------------------------------------------
    try:
        cb = guvenli_yukle(ck)
        if str(a.cfg).endswith(".pth"):
            cfg_dict = dict(guvenli_yukle(WS / a.cfg)["config_dict"])
        else:
            cfg_dict = dict(json.loads((WS / a.cfg).read_text(encoding="utf-8"))["config_dict"])
    except pickle.UnpicklingError as e:
        print(f"[h03u] DUR: {e}; reddedilen {REDDEDILEN}", flush=True)
        return 4
    assert int(cfg_dict["seed"]) == a.seed, (cfg_dict["seed"], a.seed)
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    cfg_dict["eval_args"] = override["eval_args"]

    os.chdir(rd)
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    if str(config["device"]) != a.cihaz:
        print(f"[h03u] DUR: RecBole cihazı {config['device']} ≠ {a.cihaz}", flush=True)
        return 5
    egitim_cfg, simdi_cfg = cb["config"].final_config_dict, config.final_config_dict
    cfg_fark = {k: {"egitim": jsonable(egitim_cfg.get(k)), "simdi": jsonable(simdi_cfg.get(k))}
                for k in sorted(set(egitim_cfg) | set(simdi_cfg))
                if k not in YOL_CIHAZ and jsonable(egitim_cfg.get(k)) != jsonable(simdi_cfg.get(k))}
    print(f"[h03u] config farkı (yol/cihaz hariç): {list(cfg_fark)}", flush=True)
    if set(cfg_fark) - IZINLI_FARK:
        print(f"[h03u] DUR: eval_args dışında config farkı: {sorted(set(cfg_fark) - IZINLI_FARK)}", flush=True)
        return 6
    assert config["enable_amp"] is False

    init_seed(config["seed"], config["reproducibility"])
    t_veri = time.time()
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)  # test_data KULLANILMAZ
    veri_sn = time.time() - t_veri
    model = SASRec(config, train_data.dataset).to(config["device"])
    model.load_state_dict(cb["state_dict"])
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    param = sum(p.numel() for p in model.parameters())
    trainer = Trainer(config, model)
    full = isinstance(valid_data, FullSortEvalDataLoader)
    assert full == (mod == "full"), (type(valid_data).__name__, mod)

    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    item_num = int(dataset.item_num)
    tri = train_data.dataset.inter_feat
    tu = tri[uid_f].numpy().astype(np.int64)
    anahtar_arr = np.unique(np.concatenate([tu * item_num + tri[iid_f].numpy(),
                                            tu * item_num + tri[iid_f + config["LIST_SUFFIX"]][:, 0].numpy()]))
    gecmis_len = np.bincount(anahtar_arr // item_num, minlength=int(dataset.user_num))

    # --- 3) Resmî değerlendirme; batch fonksiyonu sarılarak kullanıcı başına sıra kaydı -------
    kayit = []
    neg_h = hashlib.sha256()
    ad = "_full_sort_batch_eval" if full else "_neg_sample_batch_eval"
    asil = getattr(trainer, ad)

    def sarmal(batched_data):
        out = asil(batched_data)
        inter, scores, pos_u, pos_i = out
        with torch.no_grad():
            hedef = scores[pos_u, pos_i]
            satir = scores[pos_u]
            ust = (satir > hedef.unsqueeze(1)).sum(1)
            esit = (satir == hedef.unsqueeze(1)).sum(1) - 1
            aday = torch.isfinite(satir).sum(1)
            if full:
                uids = inter[uid_f][pos_u]
                ilen = inter[config["ITEM_LIST_LENGTH_FIELD"]][pos_u]
            else:
                row_idx = batched_data[1]
                items = inter[iid_f]
                uids = torch.stack([inter[uid_f][row_idx == j][0] for j in range(len(pos_u))])
                ilen = torch.stack([inter[config["ITEM_LIST_LENGTH_FIELD"]][row_idx == j][0] for j in range(len(pos_u))])
                for j in range(len(pos_u)):
                    blok = items[row_idx == j]
                    assert int(blok[0]) == int(pos_i[j]), "pozitif blok başında değil"
                    neg_h.update(np.asarray(blok.numpy(), dtype=np.int64).tobytes())
            for j in range(len(pos_u)):
                kayit.append((int(uids[j]), int(pos_i[j]), int(ust[j]), int(esit[j]), int(aday[j]), int(ilen[j])))
        return out

    setattr(trainer, ad, sarmal)
    t_ev = time.time()
    val = {k: float(v) for k, v in trainer.evaluate(valid_data, load_best_model=False, show_progress=False).items()}
    val_sn = time.time() - t_ev
    print(f"[h03u] valid({mod}) {val}  ({val_sn:.1f}s)", flush=True)

    satirlar = []
    for (u, hi, r, e, ad_n, il) in kayit:
        satirlar.append({"user_id": dataset.id2token(uid_f, u), "hedef_item_id": dataset.id2token(iid_f, hi),
                         "sira_0": r, "esit_skor_sayisi": e, "aday_sayisi": ad_n,
                         "ndcg@10": (1.0 / math.log2(r + 2)) if r < 10 else 0.0, "hit@10": int(r < 10),
                         "rr@10": (1.0 / (r + 1)) if r < 10 else 0.0,
                         "girdi_uzunlugu": il, "gecmis_uzunlugu": int(gecmis_len[u])})
    ndcg_kb = float(np.mean([s["ndcg@10"] for s in satirlar]))
    hit_kb = float(np.mean([s["hit@10"] for s in satirlar]))
    mrr_kb = float(np.mean([s["rr@10"] for s in satirlar]))
    fark = max(abs(ndcg_kb - val["ndcg@10"]), abs(hit_kb - val["hit@10"]), abs(mrr_kb - val["mrr@10"]))
    with open(rd / "preds_valid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader(); w.writerows(satirlar)

    def kova(n):
        return "gecmis_le50" if n <= 50 else ("gecmis_51_200" if n <= 200 else "gecmis_gt200")
    alt = {}
    for s in satirlar:
        alt.setdefault(kova(s["gecmis_uzunlugu"]), []).append(s["ndcg@10"])
    alt_grup = {f"val_ndcg@10_{k}": round(float(np.mean(v)), 6) for k, v in sorted(alt.items())}
    alt_grup.update({f"n_{k}": len(v) for k, v in sorted(alt.items())})

    L = int(config["MAX_ITEM_LIST_LENGTH"])
    metrics = {
        "val_ndcg@10": val["ndcg@10"], "val_hit@10": val["hit@10"], "val_recall@10": val["recall@10"],
        "val_mrr@10": val["mrr@10"], "val_precision@10": val["precision@10"],
        "egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
        "cihaz": f"cpu ({platform.machine()}) — yalnız değerlendirme; eğitim Colab A100 (H03 tam aşama)",
        "param_sayisi": param, "degerlendirme_mod": mod, "MAX_ITEM_LIST_LENGTH": L,
        "degerlendirme_sure_sn": round(val_sn, 2), "en_iyi_epoch": int(cb["epoch"]),
        "val_ndcg@10_kullanici_bazli": round(ndcg_kb, 6),
        "ort_aday_sayisi": round(float(np.mean([s["aday_sayisi"] for s in satirlar])), 3),
        "uzunluk_tutarsiz": sum(1 for s in satirlar if s["girdi_uzunlugu"] != min(s["gecmis_uzunlugu"], L)),
        "alt_grup": alt_grup,
    }
    if not full:
        metrics["negatif_sha256"] = neg_h.hexdigest()
    Path(a.out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    tani = {
        "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": a.seed, "mod": mod,
        "override": {"dosya": a.override, "sha256": sha256(ov_path), "icerik": override},
        "checkpoint": {"yol": a.ckpt, "sha256": sha, "en_iyi_epoch": int(cb["epoch"]),
                       "best_valid_score_ckpt": float(cb["best_valid_score"])},
        "config_kaynagi": a.cfg, "config_farki_yol_cihaz_haric": cfg_fark,
        "test_degerlendirmesi": "ÇAĞRILMADI (M4)",
        "kullanici_bazli_kontrol": {"ndcg@10": ndcg_kb, "hit@10": hit_kb, "mrr@10": mrr_kb, "max_abs_fark_recbole": fark},
        "veri": {"user_num": int(dataset.user_num), "item_num": item_num, "n_valid": len(satirlar),
                 "veri_hazirlama_sn": round(veri_sn, 1)},
        "ortam": {"python": sys.version.split()[0], "torch": torch.__version__, "recbole": recbole.__version__,
                  "numpy": np.__version__, "platform": platform.platform(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                  "deterministic": torch.are_deterministic_algorithms_enabled()},
        "sure": {"toplam_sn": round(time.time() - t_bas, 1), "valid_eval_sn": round(val_sn, 2)},
    }
    (rd / "h03u_tani.json").write_text(json.dumps(tani, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    print(f"[h03u] seed {a.seed} {mod} L={L}: NDCG@10 {val['ndcg@10']:.4f} HR@10 {val['hit@10']:.4f} "
          f"MRR@10 {val['mrr@10']:.4f} (kullanıcı-bazlı {ndcg_kb:.6f}, |fark|max {fark:.2e})", flush=True)
    if fark > 1e-4:
        print("[h03u] DUR: kullanıcı-bazlı yeniden hesap RecBole metriğiyle uyuşmuyor", flush=True)
        return 7
    return 0


if __name__ == "__main__":
    sys.exit(main())
