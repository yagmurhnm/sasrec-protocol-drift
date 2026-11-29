#!/usr/bin/env python3
"""K5 TEST KİLİDİ (TEK SEFER) köprüsü: YALNIZ ÇIKARIM, yeniden eğitim yok.

Mühürlü bir SASRec-best.pth checkpoint'ini (sha256 mühürle karşılaştırılır, kısıtlı unpickler ile açılır)
yükler; eğitim config_dict'ine yalnız `--override` YAML'ındaki `eval_args`'ı uygular ve RecBole 1.2.1 ile
ÖNCE valid'i (kontrol: önceki valid koşumunu yeniden üretmeli), SONRA test'i değerlendirir. Bu sıra önceki
çalışmanın `onceki_sampled100_degerlendirme.py`'siyle ve H01/H03 köprüleriyle aynıdır
(PYTHONHASHSEED=0 → Config → init_seed → create_dataset → data_preparation → model → Trainer →
evaluate(valid) → evaluate(test)); örneklenmiş protokollerde test negatifleri böylece seed başına sabittir ve
kollar arasında aynıdır (negatif_sha256 ile doğrulanır).

Protokoller (--protokol):
  full    : RecBole 1.2.1 sıralı full ranking, maskesiz (history_index=None) — valid'deki full ile aynı yol.
  maskeli : full ile AYNI skorlar; sıra, kullanıcının hedeften ÖNCEKİ tüm etkileşimlerinin öğeleri aday
            kümesinden çıkarılarak yeniden sayılır. Test için maske = train + valid öğeleri (test hedefi öncesi
            tüm geçmiş, girdi penceresine (L) kırpılmadan). Hedef öğenin kendisi maskelenmez (geçmişte olsa bile;
            sayısı `hedef_gecmiste_n` olarak yazılır). Padding (0) RecBole'da zaten -inf.
            Valid kontrolü için maske = train öğeleri (K3.5 `maskeli_yeniden_puanla.py` tanımı).
  pop100  : RecBole `pop100` (H01_pop100 override). 100 popülerlik-orantılı negatif, yalnız hedef dışlanır.
  uni100  : RecBole `uni100` (H01_uni100 override). 100 düzgün negatif, yalnız hedef dışlanır.

Geçmiş, ham ml-1m.inter'den P1 bağ kuralıyla kurulur (kullanıcı içinde float32 timestamp'e göre kararlı
sıralama, eşitlikte dosya sırası). Doğrulama (her kullanıcı): son öğe == RecBole test hedefi, sondan ikinci ==
valid hedefi, RecBole girdi dizisi == geçmişin son min(n, L) öğesi; uyuşmazlıkta DUR (rc=8).

metrics.json: test_* anahtarları (varyant adı "-test" ile biter; kosum.py M4 koruması), kontrol_valid_*
anahtarları (val_ önekli DEĞİL: leaderboard.md'ye karışmaz), standart anahtarlar, alt_grup.
Yan ürünler: preds_test.csv (kullanıcı başına test sırası), test_tani.json.

Çıkış: 0 tamam · 3 mühür · 4 izin dışı pickle · 5 cihaz · 6 eval_args dışı config farkı
· 7 kullanıcı-bazlı yeniden hesap RecBole ile uyuşmuyor · 8 geçmiş/hedef uyuşmazlığı · 9 valid kontrolü tutmadı.
"""
import os
import sys

HASH_SEED = "0"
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
import pandas as pd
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
OVERRIDE = {"full": "varyantlar/baseline_full_reeval/override.yaml",
            "maskeli": "varyantlar/baseline_full_reeval/override.yaml",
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


def ham_gecmis():
    """user_token -> sıralı öğe token listesi (P1 bağ kuralı: float32 ts, kararlı, eşitlikte dosya sırası)."""
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", dtype={0: str, 1: str})
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    return {u: g["item_id"].tolist() for u, g in df.groupby("user_id", sort=False)}


def nd(r):
    return (1.0 / math.log2(r + 2)) if r < 10 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="WS'ye göreli SASRec-best.pth")
    ap.add_argument("--cfg", required=True, help="h03_ayrinti.json veya SASRec-last.pth (config_dict)")
    ap.add_argument("--muhur", required=True, help="sonuclar/muhurlu/H03_MUHUR.json veya MUHUR.json")
    ap.add_argument("--protokol", required=True, choices=list(OVERRIDE))
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--kontrol-valid", type=float, default=None,
                    help="önceki valid koşumunun NDCG@10'u (4 ondalık); yoksa (pop100 L50/L200) yalnız ölçülür")
    ap.add_argument("--kontrol-kaynak", required=True, help="kontrol değerinin kaynağı (yazılır)")
    ap.add_argument("--duman-yalniz-valid", action="store_true",
                    help="duman: yalnız valid değerlendirilir + kontroller; TEST ÇAĞRILMAZ, metrics.json yazılmaz")
    ap.add_argument("--kontrol-valid-neg-sha", default=None, help="önceki valid koşumunun negatif_sha256'ı (varsa)")
    ap.add_argument("--kontrol-maskeli-csv", default=None, help="K3.5 maskeli_<run>.csv (maskeli valid kontrolü)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cihaz", default="cpu")
    a = ap.parse_args()
    rd = Path(a.out).resolve().parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()

    ov_rel = OVERRIDE[a.protokol]
    ov_path = WS / ov_rel
    override = yaml.safe_load(ov_path.read_text(encoding="utf-8"))
    assert set(override) == {"eval_args"}
    mod = override["eval_args"]["mode"]["test"]
    assert override["eval_args"]["mode"]["valid"] == mod

    # --- 1) Mühür (best + varsa config kaynağı .pth) -----------------------------------------
    muhur = json.loads((WS / a.muhur).read_text(encoding="utf-8"))["checkpointler"]

    def muhur_anahtar(rel):
        return rel if rel in muhur else (str(Path(rel).relative_to("rakip/checkpoints"))
                                          if rel.startswith("rakip/checkpoints/") else rel)
    sha = {"best": sha256(WS / a.ckpt)}
    bek = {"best": (muhur.get(muhur_anahtar(a.ckpt)) or {}).get("sha256")}
    if a.cfg.endswith(".pth"):
        sha["cfg"] = sha256(WS / a.cfg)
        bek["cfg"] = (muhur.get(muhur_anahtar(a.cfg)) or {}).get("sha256")
    print(f"[k5] protokol={a.protokol} seed={a.seed} ckpt={a.ckpt} sha256 eşleşme: "
          f"{ {k: sha[k] == bek[k] for k in sha} }", flush=True)
    if sha != bek:
        print("[k5] DUR: sha256 mühürle uyuşmuyor", flush=True)
        return 3

    # --- 2) Güvenli yükleme + config ----------------------------------------------------------
    try:
        cb = guvenli_yukle(WS / a.ckpt)
        if a.cfg.endswith(".pth"):
            cfg_dict = dict(guvenli_yukle(WS / a.cfg)["config_dict"])
        else:
            cfg_dict = dict(json.loads((WS / a.cfg).read_text(encoding="utf-8"))["config_dict"])
    except pickle.UnpicklingError as e:
        print(f"[k5] DUR: {e}; reddedilen {REDDEDILEN}", flush=True)
        return 4
    assert int(cfg_dict["seed"]) == a.seed, (cfg_dict["seed"], a.seed)
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    cfg_dict["eval_args"] = override["eval_args"]

    os.chdir(rd)
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    if str(config["device"]) != a.cihaz:
        print(f"[k5] DUR: RecBole cihazı {config['device']} ≠ {a.cihaz}", flush=True)
        return 5
    egitim_cfg, simdi_cfg = cb["config"].final_config_dict, config.final_config_dict
    cfg_fark = {k: {"egitim": jsonable(egitim_cfg.get(k)), "simdi": jsonable(simdi_cfg.get(k))}
                for k in sorted(set(egitim_cfg) | set(simdi_cfg))
                if k not in YOL_CIHAZ and jsonable(egitim_cfg.get(k)) != jsonable(simdi_cfg.get(k))}
    print(f"[k5] config farkı (yol/cihaz hariç): {list(cfg_fark)}", flush=True)
    if set(cfg_fark) - IZINLI_FARK:
        print(f"[k5] DUR: eval_args dışında config farkı: {sorted(set(cfg_fark) - IZINLI_FARK)}", flush=True)
        return 6
    assert config["enable_amp"] is False

    init_seed(config["seed"], config["reproducibility"])
    t_veri = time.time()
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    veri_sn = time.time() - t_veri
    model = SASRec(config, train_data.dataset).to(config["device"])
    model.load_state_dict(cb["state_dict"])
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    param = sum(p.numel() for p in model.parameters())
    trainer = Trainer(config, model)
    full = isinstance(test_data, FullSortEvalDataLoader)
    assert full == (mod == "full") and isinstance(valid_data, FullSortEvalDataLoader) == full

    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    list_f, len_f = iid_f + config["LIST_SUFFIX"], config["ITEM_LIST_LENGTH_FIELD"]
    L = int(config["MAX_ITEM_LIST_LENGTH"])
    item_num = int(dataset.item_num)

    # --- 3) Ham geçmiş (id uzayında) ---------------------------------------------------------
    gec_tok = ham_gecmis()
    gec_id = {}
    for u_tok, its in gec_tok.items():
        gec_id[int(dataset.token2id(uid_f, u_tok))] = np.asarray(dataset.token2id(iid_f, its), dtype=np.int64)

    # --- 4) Değerlendirme: batch fonksiyonu sarılarak kullanıcı başına sıra kaydı -----------
    durum = {"faz": None}
    kayit = {"valid": [], "test": []}
    neg_h = {"valid": hashlib.sha256(), "test": hashlib.sha256()}
    uyumsuz = []
    ad = "_full_sort_batch_eval" if full else "_neg_sample_batch_eval"
    asil = getattr(trainer, ad)

    def sarmal(batched_data):
        out = asil(batched_data)
        inter, scores, pos_u, pos_i = out
        faz = durum["faz"]
        with torch.no_grad():
            hedef = scores[pos_u, pos_i]
            satir = scores[pos_u]
            ust = satir > hedef.unsqueeze(1)
            r_all = ust.sum(1)
            esit = (satir == hedef.unsqueeze(1)).sum(1) - 1
            aday = torch.isfinite(satir).sum(1)
            if full:
                uids = inter[uid_f][pos_u]
                seqs = inter[list_f][pos_u]
                ilen = inter[len_f][pos_u]
            else:
                row_idx = batched_data[1]
                vals, cnts = torch.unique_consecutive(row_idx, return_counts=True)
                assert torch.equal(vals, torch.arange(len(pos_u))), "row_idx bitişik bloklar değil"
                bas = torch.cumsum(cnts, 0) - cnts
                uids = inter[uid_f][bas]
                seqs = inter[list_f][bas]
                ilen = inter[len_f][bas]
                items = inter[iid_f]
                for j in range(len(pos_u)):
                    blok = items[int(bas[j]):int(bas[j]) + int(cnts[j])]
                    assert int(blok[0]) == int(pos_i[j]), "pozitif blok başında değil"
                    neg_h[faz].update(np.asarray(blok.numpy(), dtype=np.int64).tobytes())
            for j in range(len(pos_u)):
                u = int(uids[j]); hi = int(pos_i[j])
                g = gec_id[u]
                n = len(g)
                k = n - 1 if faz == "test" else n - 2          # hedefin konumu
                tarih = g[:k]                                   # hedeften önceki tüm etkileşimler
                il = int(ilen[j])
                pencere = tarih[-L:]
                if g[k] != hi or il != min(k, L) or not np.array_equal(seqs[j][:il].numpy(), pencere):
                    uyumsuz.append((faz, u))
                    continue
                rec = {"u": u, "hi": hi, "r": int(r_all[j]), "e": int(esit[j]), "aday": int(aday[j]),
                       "il": il, "k": k}
                if full:
                    gm = torch.zeros(satir.shape[1], dtype=torch.bool)
                    gm[torch.as_tensor(tarih)] = True
                    gm[hi] = False                              # hedef maskelenmez
                    uj = ust[j]
                    rec["rm"] = int((uj & ~gm).sum())
                    rec["gust"] = int((uj & gm).sum())
                    top10 = torch.topk(satir[j], 10).indices
                    rec["gtop10"] = int(gm[top10].sum())
                    rec["hg"] = int(hi in set(tarih.tolist()))
                kayit[faz].append(rec)
        return out

    setattr(trainer, ad, sarmal)
    sonuc, sure = {}, {}
    fazlar = (("valid", valid_data),) if a.duman_yalniz_valid else (("valid", valid_data), ("test", test_data))
    for faz, dl in fazlar:
        durum["faz"] = faz
        t0 = time.time()
        sonuc[faz] = {k: float(v) for k, v in trainer.evaluate(dl, load_best_model=False, show_progress=False).items()}
        sure[faz] = time.time() - t0
        print(f"[k5] {faz}({mod}) {sonuc[faz]}  ({sure[faz]:.1f}s)", flush=True)
    if uyumsuz:
        print(f"[k5] DUR: {len(uyumsuz)} kullanıcıda geçmiş/hedef/girdi uyuşmazlığı, ilk: {uyumsuz[:5]}", flush=True)
        return 8

    # --- 5) Kullanıcı-bazlı yeniden hesap ve kontroller ----------------------------------------
    kb = {}
    for faz, _ in fazlar:
        ks = kayit[faz]
        kb[faz] = {"n": len(ks),
                   "ndcg@10": float(np.mean([nd(x["r"]) for x in ks])),
                   "hit@10": float(np.mean([x["r"] < 10 for x in ks])),
                   "mrr@10": float(np.mean([(1.0 / (x["r"] + 1)) if x["r"] < 10 else 0.0 for x in ks]))}
        if full:
            kb[faz].update({"ndcg@10_maskeli": float(np.mean([nd(x["rm"]) for x in ks])),
                            "hit@10_maskeli": float(np.mean([x["rm"] < 10 for x in ks])),
                            "mrr@10_maskeli": float(np.mean([(1.0 / (x["rm"] + 1)) if x["rm"] < 10 else 0.0 for x in ks]))})
    fark = max(abs(kb[f][m] - sonuc[f][m]) for f, _ in fazlar for m in ("ndcg@10", "hit@10", "mrr@10"))
    if fark > 1e-4 or any(kb[f]["n"] != int(dataset.user_num) - 1 for f, _ in fazlar):
        print(f"[k5] DUR: kullanıcı-bazlı yeniden hesap RecBole ile uyuşmuyor (|fark|max {fark:.2e}, "
              f"n { {f: kb[f]['n'] for f, _ in fazlar} })", flush=True)
        return 7

    kontrol = {"kaynak": a.kontrol_kaynak, "beklenen_valid_ndcg@10": a.kontrol_valid}
    if a.protokol == "maskeli":
        kontrol["olculen_valid_ndcg@10"] = round(kb["valid"]["ndcg@10_maskeli"], 4)
        if a.kontrol_maskeli_csv:
            ref = pd.read_csv(WS / a.kontrol_maskeli_csv, dtype={"user_id": str})
            ref = dict(zip(ref["user_id"], ref["sira_maskeli"]))
            kendi = {dataset.id2token(uid_f, x["u"]): x["rm"] for x in kayit["valid"]}
            kontrol["maskeli_csv_kullanici_sira_farki"] = sum(1 for u, r in kendi.items() if ref.get(u) != r)
    else:
        kontrol["olculen_valid_ndcg@10"] = round(sonuc["valid"]["ndcg@10"], 4)
    kontrol["valid_esit"] = None if a.kontrol_valid is None else abs(kontrol["olculen_valid_ndcg@10"] - a.kontrol_valid) < 5e-5
    if not full:
        kontrol["valid_negatif_sha256"] = neg_h["valid"].hexdigest()
        if a.kontrol_valid_neg_sha:
            kontrol["valid_negatif_sha256_esit"] = kontrol["valid_negatif_sha256"] == a.kontrol_valid_neg_sha
    print(f"[k5] valid kontrolü: {kontrol}", flush=True)
    kontrol_ok = kontrol["valid_esit"] is not False and kontrol.get("valid_negatif_sha256_esit", True) \
        and kontrol.get("maskeli_csv_kullanici_sira_farki", 0) == 0
    if a.duman_yalniz_valid:
        print(f"[k5] DUMAN (test çağrılmadı): kb={kb['valid']} |fark|max={fark:.2e} kontrol_ok={kontrol_ok}", flush=True)
        shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
        return 0 if kontrol_ok else 9

    # --- 6) Çıktılar ---------------------------------------------------------------------------
    ks = kayit["test"]
    sira_anahtar = "rm" if a.protokol == "maskeli" else "r"
    satirlar = []
    for x in ks:
        r = x[sira_anahtar]
        s = {"user_id": dataset.id2token(uid_f, x["u"]), "hedef_item_id": dataset.id2token(iid_f, x["hi"]),
             "sira_0": r, "esit_skor_sayisi": x["e"], "aday_sayisi": x["aday"],
             "ndcg@10": nd(r), "hit@10": int(r < 10), "rr@10": (1.0 / (r + 1)) if r < 10 else 0.0,
             "girdi_uzunlugu": x["il"], "train_gecmis_uzunlugu": x["k"] - 1, "test_oncesi_gecmis_uzunlugu": x["k"]}
        if full:
            s.update({"sira_maskesiz": x["r"], "sira_maskeli": x["rm"], "gecmis_ustte": x["gust"],
                      "gecmis_top10_maskesiz": x["gtop10"], "hedef_gecmiste": x["hg"]})
        satirlar.append(s)
    with open(rd / "preds_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader(); w.writerows(satirlar)

    def kova(n):  # valid analizleriyle aynı kullanıcı grupları: TRAIN geçmiş uzunluğu
        return "gecmis_le50" if n <= 50 else ("gecmis_51_200" if n <= 200 else "gecmis_gt200")
    alt = {}
    for s in satirlar:
        alt.setdefault(kova(s["train_gecmis_uzunlugu"]), []).append(s["ndcg@10"])
    alt_grup = {f"test_ndcg@10_{k}": round(float(np.mean(v)), 6) for k, v in sorted(alt.items())}
    alt_grup.update({f"n_{k}": len(v) for k, v in sorted(alt.items())})

    if a.protokol == "maskeli":
        tm = {"test_ndcg@10": kb["test"]["ndcg@10_maskeli"], "test_hit@10": kb["test"]["hit@10_maskeli"],
              "test_mrr@10": kb["test"]["mrr@10_maskeli"], "test_recall@10": kb["test"]["hit@10_maskeli"],
              "kontrol_test_ndcg@10_maskesiz": sonuc["test"]["ndcg@10"]}
    else:
        tm = {"test_ndcg@10": sonuc["test"]["ndcg@10"], "test_hit@10": sonuc["test"]["hit@10"],
              "test_mrr@10": sonuc["test"]["mrr@10"], "test_recall@10": sonuc["test"]["recall@10"],
              "test_precision@10": sonuc["test"]["precision@10"]}
    metrics = dict(tm)
    metrics.update({
        "test_ndcg@10_kullanici_bazli": round(float(np.mean([s["ndcg@10"] for s in satirlar])), 6),
        "test_n_kullanici": len(satirlar),
        "kontrol_valid_ndcg@10": kontrol["olculen_valid_ndcg@10"],
        "kontrol_valid_esit": int(kontrol_ok),
        "egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
        "cihaz": f"cpu ({platform.machine()}) — yalnız çıkarım (K5 test); eğitim: "
                 + ("Colab T4 (K3 içe aktarım)" if "rakip/checkpoints" in a.ckpt else "Colab A100 (H03 tam aşama)"),
        "param_sayisi": param, "protokol": a.protokol, "degerlendirme_mod": mod, "MAX_ITEM_LIST_LENGTH": L,
        "degerlendirme_sure_sn": round(sure["valid"] + sure["test"], 2), "en_iyi_epoch": int(cb["epoch"]),
        "ort_aday_sayisi": round(float(np.mean([s["aday_sayisi"] for s in satirlar])), 3),
        "alt_grup": alt_grup,
    })
    if full:
        metrics["hedef_gecmiste_n"] = int(sum(s["hedef_gecmiste"] for s in satirlar))
        metrics["ort_gecmis_top10_maskesiz"] = round(float(np.mean([s["gecmis_top10_maskesiz"] for s in satirlar])), 4)
    else:
        metrics["negatif_sha256"] = neg_h["test"].hexdigest()
    Path(a.out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    tani = {
        "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": a.seed,
        "protokol": a.protokol, "mod": mod,
        "maske_tanimi": ("test: kullanıcının test hedefinden önceki TÜM etkileşimleri (train + valid öğesi), L'ye "
                         "kırpılmadan; hedef maskelenmez; valid kontrolü: train öğeleri") if a.protokol == "maskeli" else None,
        "override": {"dosya": ov_rel, "sha256": sha256(ov_path), "icerik": override},
        "checkpoint": {"yol": a.ckpt, "sha256": sha["best"], "cfg_kaynagi": a.cfg, "cfg_sha256": sha.get("cfg"),
                       "muhur": a.muhur, "en_iyi_epoch": int(cb["epoch"]),
                       "best_valid_score_ckpt": float(cb["best_valid_score"])},
        "config_farki_yol_cihaz_haric": cfg_fark,
        "recbole_valid": sonuc["valid"], "recbole_test": sonuc["test"],
        "kullanici_bazli": kb, "max_abs_fark_recbole": fark,
        "valid_kontrolu": kontrol,
        "negatif_sha256": None if full else {"valid": neg_h["valid"].hexdigest(), "test": neg_h["test"].hexdigest()},
        "veri": {"user_num": int(dataset.user_num), "item_num": item_num, "veri_hazirlama_sn": round(veri_sn, 1)},
        "ortam": {"python": sys.version.split()[0], "torch": torch.__version__, "recbole": recbole.__version__,
                  "numpy": np.__version__, "platform": platform.platform(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                  "deterministic": torch.are_deterministic_algorithms_enabled(), "torch_threads": torch.get_num_threads()},
        "sure": {"toplam_sn": round(time.time() - t_bas, 1), "valid_sn": round(sure["valid"], 2), "test_sn": round(sure["test"], 2)},
    }
    (rd / "test_tani.json").write_text(json.dumps(tani, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    print(f"[k5] seed {a.seed} {a.protokol} L={L}: TEST NDCG@10 {tm['test_ndcg@10']:.4f} HR@10 {tm['test_hit@10']:.4f} "
          f"MRR@10 {tm['test_mrr@10']:.4f} | valid kontrol {kontrol['olculen_valid_ndcg@10']} vs {a.kontrol_valid}", flush=True)
    if not kontrol_ok:
        print("[k5] DUR: valid kontrolü tutmadı (yol/RNG/checkpoint sapması)", flush=True)
        return 9
    return 0


if __name__ == "__main__":
    sys.exit(main())
