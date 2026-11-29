"""HAKEM_* kontrolleri için ortak yardımcılar (hakem tur 1, KK-5). YALNIZ ÇIKARIM: eğitim yok, test yok.

- Mühür: checkpoint sha256'sı mühür dosyasıyla eşlenir (MUHUR.json / H03_MUHUR.json).
- İzin listeli unpickler: K5_test/test_degerlendir.py ve D2_teshis/teshis.py ile aynı liste.
- Config: eğitim config_dict'i (+ yalnız eval_args override). Yol/cihaz dışı fark varsa DUR.
- Veri: init_seed → create_dataset → data_preparation; test_data OLUŞTURULDUĞU ANDA SİLİNİR, üzerinde dönülmez.
- NumPy 2 ve torch ≥ 2.6 uyumu (Colab): NumPy takma adları geri eklenir; torch.load açıkça weights_only=False +
  kısıtlı pickle modülüyle çağrılır.
- CUDA: TF32 kapalı, AMP kapalı (config enable_amp False denetlenir), deterministik algoritmalar açık.

Referans dosyaları (önceki valid koşumları) REF kökünden okunur: REVIZYON_REF ortam değişkeni; yoksa WS/referans
(Colab paketi) varsa o; yoksa WS'nin kendisi (yerel deney workspace'i).
"""
import hashlib
import json
import math
import os
import pickle
import time
import types
from pathlib import Path

import numpy as np

for _ad, _es in [("float_", np.float64), ("complex_", np.complex128), ("unicode_", np.str_), ("bool8", np.bool_)]:
    if not hasattr(np, _ad):
        setattr(np, _ad, _es)

import pandas as pd
import torch

torch.use_deterministic_algorithms(True)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

WS = Path(__file__).resolve().parents[2]
REF = Path(os.environ.get("REVIZYON_REF") or (WS / "referans" if (WS / "referans").is_dir() else WS)).resolve()
SEEDLER = (42, 1234, 2020)
YOL_CIHAZ = {"data_path", "checkpoint_dir", "device", "gpu_id", "local_rank", "single_spec", "show_progress"}
IZINLI_FARK = {"eval_args", "valid_neg_sample_args", "test_neg_sample_args"}
OVERRIDE = {"full": "varyantlar/baseline_full_reeval/override.yaml",
            "pop100": "varyantlar/H01_pop100/override.yaml",
            "uni100": "varyantlar/H01_uni100/override.yaml"}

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


class Dur(Exception):
    def __init__(self, rc, mesaj):
        super().__init__(mesaj)
        self.rc = rc


class _KisitliUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in IZINLI_SINIF or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        REDDEDILEN.append(f"{module}.{name}")
        raise pickle.UnpicklingError(f"izin dışı sınıf: {module}.{name}")


kisitli_pickle = types.SimpleNamespace(Unpickler=_KisitliUnpickler, load=pickle.load, __name__="kisitli_pickle")


def guvenli_yukle(p):
    try:
        return torch.load(p, map_location="cpu", pickle_module=kisitli_pickle, weights_only=False)
    except pickle.UnpicklingError as e:
        raise Dur(4, f"{e}; reddedilen {REDDEDILEN}")


def sha256(p) -> str:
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
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def nd(r):
    return (1.0 / math.log2(r + 2)) if r < 10 else 0.0


G10 = np.array([1.0 / math.log2(k + 2) for k in range(10)])  # NDCG kazancı, sıra 0..9


def ndcg_v(r):
    r = np.asarray(r)
    return np.where(r < 10, 1.0 / np.log2(np.minimum(r, 10) + 2.0), 0.0)


# --------------------------------------------------------------------------------------------- checkpoint kolları
KOL = {
    # ad: (ckpt yolu, mühür dosyası, mühür anahtarı, config kaynağı)
    "ebeveyn": (lambda s: f"rakip/checkpoints/seed_{s}/SASRec-best.pth", "sonuclar/muhurlu/MUHUR.json",
                lambda s: f"seed_{s}/SASRec-best.pth", lambda s: ("pth", f"rakip/checkpoints/seed_{s}/SASRec-last.pth",
                                                                   f"seed_{s}/SASRec-last.pth")),
    "L200": (lambda s: f"ckpt/H03_len200_tam_s{s}/SASRec-best.pth", "sonuclar/muhurlu/H03_MUHUR.json",
             lambda s: f"ckpt/H03_len200_tam_s{s}/SASRec-best.pth",
             lambda s: ("json", f"runs/H03_len200_tam_s{s}/h03_ayrinti.json", None)),
}


def muhur_kontrol(kol, seed):
    ck, muhur_rel, anahtar, cfgk = KOL[kol]
    m = json.loads((WS / muhur_rel).read_text(encoding="utf-8"))["checkpointler"]
    sonuc = {}
    gercek = sha256(WS / ck(seed))
    bek = (m.get(anahtar(seed)) or {}).get("sha256")
    sonuc[ck(seed)] = {"sha256": gercek, "muhur": bek, "esit": gercek == bek}
    tur, rel, anah = cfgk(seed)
    if tur == "pth":
        g2 = sha256(WS / rel)
        b2 = (m.get(anah) or {}).get("sha256")
        sonuc[rel] = {"sha256": g2, "muhur": b2, "esit": g2 == b2}
    if not all(v["esit"] for v in sonuc.values()):
        raise Dur(3, f"sha256 mühürle uyuşmuyor: {sonuc}")
    return sonuc


def kur(kol, seed, mod, rd, cihaz_bek):
    """Mühür → güvenli yükleme → config (eğitim config_dict + eval_args) → veri (test silinir) → model → trainer."""
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.model.sequential_recommender import SASRec
    from recbole.trainer import Trainer
    from recbole.utils import init_seed
    import yaml

    muhur = muhur_kontrol(kol, seed)
    ck, _, _, cfgk = KOL[kol]
    cb = guvenli_yukle(WS / ck(seed))
    tur, rel, _ = cfgk(seed)
    if tur == "pth":
        cfg_dict = dict(guvenli_yukle(WS / rel)["config_dict"])
    else:
        cfg_dict = dict(json.loads((REF / rel).read_text(encoding="utf-8"))["config_dict"])
    if int(cfg_dict["seed"]) != int(seed):
        raise Dur(6, f"config seed {cfg_dict['seed']} ≠ {seed}")
    override = yaml.safe_load((WS / OVERRIDE[mod]).read_text(encoding="utf-8"))
    assert set(override) == {"eval_args"}
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    cfg_dict["eval_args"] = override["eval_args"]
    eski = os.getcwd()
    os.chdir(rd)
    try:
        config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    finally:
        os.chdir(eski)
    if not str(config["device"]).startswith(cihaz_bek):
        raise Dur(5, f"RecBole cihazı {config['device']} ≠ {cihaz_bek}")
    eg, si = cb["config"].final_config_dict, config.final_config_dict
    fark = sorted(k for k in set(eg) | set(si) if k not in YOL_CIHAZ and jsonable(eg.get(k)) != jsonable(si.get(k)))
    if set(fark) - IZINLI_FARK:
        raise Dur(6, f"eval_args dışında config farkı: {sorted(set(fark) - IZINLI_FARK)}")
    if config["enable_amp"] is not False:
        raise Dur(6, "enable_amp False değil")
    init_seed(config["seed"], config["reproducibility"])
    t0 = time.time()
    os.chdir(rd)
    try:
        dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)
    finally:
        os.chdir(eski)
    del test_data  # TEST KİLİTLİ: test yükleyicisi üzerinde hiç dönülmez
    veri_sn = time.time() - t0
    model = SASRec(config, train_data.dataset).to(config["device"])
    del train_data
    model.load_state_dict(cb["state_dict"])
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    trainer = Trainer(config, model)
    trainer.tot_item_num = int(dataset.item_num)  # Trainer.evaluate bunu kendisi kurar; batch fonksiyonunu doğrudan çağırıyoruz
    return types.SimpleNamespace(config=config, dataset=dataset, valid_data=valid_data, model=model, trainer=trainer,
                                 cb=cb, muhur=muhur, config_farki=fark, veri_sn=round(veri_sn, 1),
                                 uid_f=config["USER_ID_FIELD"], iid_f=config["ITEM_ID_FIELD"],
                                 L=int(config["MAX_ITEM_LIST_LENGTH"]), item_num=int(dataset.item_num),
                                 SEQ=model.ITEM_SEQ, SEQL=model.ITEM_SEQ_LEN, epoch=int(cb["epoch"]))


def ham_gecmis_df():
    """P1 bağ kuralı (kullanıcı içinde float32 ts, kararlı, eşitlikte dosya sırası). Ham saniye int64 korunur."""
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", dtype={0: str, 1: str, 3: np.int64})
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    return df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")


def gecmis_id(ctx):
    """user_id (iç) -> geçmişin tamamı (iç öğe kimlikleri, P1 sırası; son 2 = valid, test hedefleri)."""
    df = ham_gecmis_df()
    out = {}
    for u, g in df.groupby("user_id", sort=False):
        out[int(ctx.dataset.token2id(ctx.uid_f, u))] = np.asarray(ctx.dataset.token2id(ctx.iid_f, g["item_id"].tolist()),
                                                                  dtype=np.int64)
    return out


def ref_preds(run, sutunlar=None):
    p = REF / "runs" / run / "preds_valid.csv"
    d = pd.read_csv(p, dtype={"user_id": str})
    return d.set_index("user_id")


def ref_metrics(run):
    return json.loads((REF / "runs" / run / "metrics.json").read_text(encoding="utf-8"))


def sira_kimlik(olculen: dict, ref: dict, tolerans_n=10):
    """olculen/ref: user_token -> sıra. Kural (D2 a1 / H02 kimlik kapısı): NDCG değişen 0, |Δ|≤1, en çok tolerans_n."""
    fark = [(u, int(ref[u]), int(s)) for u, s in olculen.items() if int(ref[u]) != int(s)]
    nd_degisen = sum(1 for _, a, b in fark if nd(a) != nd(b))
    mx = max([abs(a - b) for _, a, b in fark], default=0)
    return {"n_karsilastirilan": len(olculen), "sira_farkli": len(fark), "max_abs": mx, "ndcg_degisen": nd_degisen,
            "ornek": fark[:10], "gecti": nd_degisen == 0 and mx <= 1 and len(fark) <= tolerans_n}


def boot_ga(d, B=10000, rng_seed=20261014, parca=500):
    d = np.asarray(d, float)
    rng = np.random.default_rng(rng_seed)
    n = len(d)
    ort = []
    for i in range(0, B, parca):
        idx = rng.integers(0, n, size=(min(parca, B - i), n))
        ort.append(d[idx].mean(1))
    ort = np.concatenate(ort)
    return [float(np.percentile(ort, 2.5)), float(np.percentile(ort, 97.5))]


def ortam():
    import platform
    import sys
    import recbole
    o = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
         "recbole": recbole.__version__, "platform": platform.platform(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
         "deterministic": torch.are_deterministic_algorithms_enabled(), "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        o.update({"gpu": torch.cuda.get_device_name(0), "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                  "tf32_cudnn": torch.backends.cudnn.allow_tf32})
    return o


def cihaz_adi():
    import platform
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"cpu ({platform.machine()})"
