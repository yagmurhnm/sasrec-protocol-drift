#!/usr/bin/env python3
"""K5 İKİNCİ TEST AÇILIŞI (H02_P2) köprüsü: YALNIZ ÇIKARIM, yeniden eğitim yok.

İlk açılışın köprüsünün (`varyantlar/K5_test/test_degerlendir.py`) P2 (global zamansal RS 8:1:1) uyarlaması. Farklar
yalnız P2'nin yapısından gelir; protokol tanımları aynıdır:
  * P2'de bir kullanıcının birden çok valid/test örneği var. Hedefin kullanıcı geçmişindeki konumu (k) "son öğe /
    sondan ikinci öğe" değil, hedef öğenin kullanıcının RecBole sırasındaki (float32 ts, kararlı, eşitlikte dosya sırası)
    konumudur. ML-1M'de (kullanıcı, öğe) çifti tekildir (denetlenir).
  * Config, mühürlü SASRec-last.pth içindeki `config_dict`'ten (h02_egit.py'nin BASE_CONFIG + P2 eval_args) alınır;
    PYTHONHASHSEED eğitimdeki gibi seed'e eşitlenir (h02_egit.py).
  * KİMLİK KAPISI TEST'TEN ÖNCE: full ve maskeli koşumlarında (ve --kimlik-kapisi modunda) maskesiz full valid,
    `runs/H02_P2_tam_s<seed>/metrics.json` ile 4 ondalıkta ve `valid_per_sample.csv` ile örnek düzeyinde (kesin sıra +
    eşit skor sayısı) karşılaştırılır. Tutmazsa test_data HİÇ değerlendirilmez (rc=9).
  * Örneklenmiş protokoller (pop100/uni100): RecBole 1.2.1 NegSampleEvalDataLoader örnekleri KULLANICIYA göre gruplar ve
    `_neg_sample_batch_eval` bir kullanıcının bütün örneklerinin (farklı girdi dizileriyle hesaplanmış) skorlarını tek
    satıra yazar; metrik kullanıcı başına çok pozitifli sıralamadan hesaplanır. P1'de kullanıcı başına tek örnek olduğu
    için bu fark görünmez. Bu köprü RecBole'un kendi negatiflerini ve kendi `model.predict` skorlarını kullanarak
    ÖRNEK BAŞINA sırayı da hesaplar (hedef, kendi girdi dizisiyle, kendi 100 negatifine karşı; ilk açılıştaki
    protokol tanımı). Ana değer (`test_ndcg@10`) örnek başınadır; RecBole'un birleşik-satır çıktısı
    `test_*_recbole_birlesik` olarak ayrıca yazılır.

Protokoller (--protokol):
  full    : RecBole 1.2.1 sıralı full ranking, maskesiz (history_index=None).
  maskeli : full ile AYNI skorlar; her örnek için kullanıcının o örnekten ÖNCEKİ tüm etkileşimlerinin öğeleri (RecBole
            sırasında k'dan önceki g[:k]: train + valid + aynı kullanıcının daha önceki test örnekleri; L'ye kırpılmadan)
            aday kümesinden çıkarılır. Hedef maskelenmez (sayısı `hedef_gecmiste_n`). Valid'de de aynı tanım (g[:k]).
  pop100  : RecBole `pop100` (P2 eval_args + mode pop100). Yalnız hedef dışlanır (RepeatableSampler).
  uni100  : RecBole `uni100` (P2 eval_args + mode uni100).

Çıkış: 0 tamam · 3 mühür · 4 izin dışı pickle · 5 cihaz · 6 eval_args dışı config farkı · 7 yeniden hesap RecBole ile
uyuşmuyor · 8 geçmiş/hedef/girdi uyuşmazlığı · 9 kimlik kapısı tutmadı (TEST ÇAĞRILMADI).
"""
import os
import sys

_seed = sys.argv[sys.argv.index("--seed") + 1] if "--seed" in sys.argv else "0"
if os.environ.get("PYTHONHASHSEED") != _seed:
    os.environ["PYTHONHASHSEED"] = _seed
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

torch.use_deterministic_algorithms(True)

import recbole
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataloader import FullSortEvalDataLoader
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import EvaluatorType, init_seed

WS = Path(__file__).resolve().parents[2]
MUHUR = "sonuclar/muhurlu/H02_MUHUR.json"
YOL_CIHAZ = {"data_path", "checkpoint_dir", "device", "gpu_id", "local_rank", "single_spec", "show_progress"}
IZINLI_FARK = {"eval_args", "valid_neg_sample_args", "test_neg_sample_args"}
P2_EVAL = {"split": {"RS": [0.8, 0.1, 0.1]}, "order": "TO", "group_by": None}
MOD = {"full": "full", "maskeli": "full", "pop100": "pop100", "uni100": "uni100"}
KAPI_TOLERANS = {
    "tanim": ("metrikler (NDCG/HR/MRR/recall/precision@10) 4 ondalıkta ve kullanıcı-ort NDCG@10 6 ondalıkta aynı; "
              "valid_per_sample.csv'den farklı örneklerde |Δsıra| ≤ 1, top-10 sınırını geçen 0, örnek NDCG@10 farkı toplamı 0; "
              "örnek anahtar kümesi ve sayısı aynı; checkpoint en iyi epoch = metrics.json en_iyi_epoch"),
    "gerekce": ("Colab GPU ↔ yerel CPU float32 farkı: ilk kapıda 5/4/9 örnek, hepsi göreli skor farkı ≤1e-6 eşik-yakını öğelerde, "
                "|Δsıra|=1; karşıt last.pth %88 örnekte farklı (kapi/kapi_tani_s*.json)"),
    "onay": "kullanıcı onayı, 2026-10-13 (koordinatör iletisi)",
    "onceki_olcut": "örnek düzeyinde birebir (sıra + eşit skor sayısı); 2026-10-13 00:41–00:42 üç seed'de GEÇMEDİ, test çağrılmadı",
}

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
    """user_token -> sıralı öğe token listesi (RecBole sırası: float32 ts, kararlı, eşitlikte dosya sırası)."""
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", dtype={0: str, 1: str})
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    assert not df.duplicated(["user_id", "item_id"]).any(), "(kullanıcı, öğe) çifti tekil değil"
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    return {u: g["item_id"].tolist() for u, g in df.groupby("user_id", sort=False)}


def nd(r):
    return (1.0 / math.log2(r + 2)) if r < 10 else 0.0


def rr(r):
    return (1.0 / (r + 1)) if r < 10 else 0.0


def ozet(ks, anahtar):
    """örnek-ortalama ve kullanıcı-ortalama NDCG/HR/MRR@10."""
    r = np.array([x[anahtar] for x in ks])
    u = np.array([x["u"] for x in ks])
    m = {"ndcg@10": np.array([nd(v) for v in r]), "hit@10": (r < 10).astype(float), "mrr@10": np.array([rr(v) for v in r])}
    _, inv = np.unique(u, return_inverse=True)
    cnt = np.bincount(inv)
    out = {"n_ornek": int(len(r)), "n_kullanici": int(len(cnt))}
    for k, v in m.items():
        out[k] = float(v.mean())
        out[f"{k}_kullanici_ort"] = float((np.bincount(inv, weights=v) / cnt).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protokol", required=True, choices=list(MOD))
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--kimlik-kapisi", action="store_true",
                    help="yalnız full valid + kimlik kontrolleri; TEST ÇAĞRILMAZ, metrics.json yazılmaz; --out bir JSON rapor yolu")
    ap.add_argument("--duman-yalniz-valid", action="store_true",
                    help="duman: yalnız valid (her protokol) + kontroller; TEST ÇAĞRILMAZ, metrics.json yazılmaz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cihaz", default="cpu")
    a = ap.parse_args()
    if a.kimlik_kapisi:
        assert a.protokol == "full", "kimlik kapısı full valid ile yapılır"
    out_p = Path(a.out).resolve()
    rd = out_p.parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()
    s = a.seed
    run_ref = f"H02_P2_tam_s{s}"
    ckpt_rel, cfg_rel = f"ckpt/{run_ref}/SASRec-best.pth", f"ckpt/{run_ref}/SASRec-last.pth"
    mod = MOD[a.protokol]
    eval_args = dict(P2_EVAL, mode={"valid": mod, "test": mod})

    # --- 1) Mühür ---------------------------------------------------------------------------------
    muhur = json.loads((WS / MUHUR).read_text(encoding="utf-8"))["ckpt"]["checkpointler"]
    sha = {"best": sha256(WS / ckpt_rel), "cfg": sha256(WS / cfg_rel)}
    bek = {"best": muhur[ckpt_rel]["sha256"], "cfg": muhur[cfg_rel]["sha256"]}
    print(f"[k5-h02] protokol={a.protokol} seed={s} sha256 eşleşme: { {k: sha[k] == bek[k] for k in sha} }", flush=True)
    if sha != bek:
        print("[k5-h02] DUR: sha256 mühürle uyuşmuyor", flush=True)
        return 3

    # --- 2) Güvenli yükleme + config --------------------------------------------------------------
    try:
        cb = guvenli_yukle(WS / ckpt_rel)
        last = guvenli_yukle(WS / cfg_rel)
    except pickle.UnpicklingError as e:
        print(f"[k5-h02] DUR: {e}; reddedilen {REDDEDILEN}", flush=True)
        return 4
    cfg_dict = dict(last["config_dict"])
    ayr = json.loads((WS / "runs" / run_ref / "h02_ayrinti.json").read_text(encoding="utf-8"))["config_dict"]
    cfg_ayr_fark = sorted(k for k in set(cfg_dict) | set(ayr)
                          if k not in YOL_CIHAZ and jsonable(cfg_dict.get(k)) != jsonable(ayr.get(k)))
    assert not cfg_ayr_fark, f"last.pth config_dict ≠ h02_ayrinti.json config_dict: {cfg_ayr_fark}"
    assert int(cfg_dict["seed"]) == s and int(last["best_epoch"]) == int(cb["epoch"]), (cfg_dict["seed"], last["best_epoch"], cb["epoch"])
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    cfg_dict["eval_args"] = eval_args

    os.chdir(rd)
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    if str(config["device"]) != a.cihaz:
        print(f"[k5-h02] DUR: RecBole cihazı {config['device']} ≠ {a.cihaz}", flush=True)
        return 5
    egitim_cfg, simdi_cfg = cb["config"].final_config_dict, config.final_config_dict
    cfg_fark = {k: {"egitim": jsonable(egitim_cfg.get(k)), "simdi": jsonable(simdi_cfg.get(k))}
                for k in sorted(set(egitim_cfg) | set(simdi_cfg))
                if k not in YOL_CIHAZ and jsonable(egitim_cfg.get(k)) != jsonable(simdi_cfg.get(k))}
    print(f"[k5-h02] config farkı (yol/cihaz hariç): {list(cfg_fark)}", flush=True)
    if set(cfg_fark) - IZINLI_FARK or (mod == "full" and cfg_fark):
        print(f"[k5-h02] DUR: izin dışı config farkı: {sorted(cfg_fark)}", flush=True)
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
    assert config["eval_type"] == EvaluatorType.RANKING

    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    list_f, len_f = iid_f + config["LIST_SUFFIX"], config["ITEM_LIST_LENGTH_FIELD"]
    L = int(config["MAX_ITEM_LIST_LENGTH"])
    item_num = int(dataset.item_num)

    # Bölme parmak izi: split json ile örnek kümesi (yalnız sayı + (u,i) kümesi; test zaman damgası kullanılmaz)
    sp = json.loads((WS / "data/splits/ml-1m_P2_TO_RS811.json").read_text(encoding="utf-8"))
    beklenen_kume = {f: {(str(u), str(i)) for u, i, _ in sp[f]} for f in ("valid", "test")}
    del sp

    # --- 3) Ham geçmiş (id uzayında) + öğe→konum ------------------------------------------------
    gec_tok = ham_gecmis()
    gec_id, konum = {}, {}
    for u_tok, its in gec_tok.items():
        uid = int(dataset.token2id(uid_f, u_tok))
        arr = np.asarray(dataset.token2id(iid_f, its), dtype=np.int64)
        gec_id[uid] = arr
        konum[uid] = {int(x): k for k, x in enumerate(arr)}

    # --- 4) Değerlendirme: batch fonksiyonu sarılarak örnek başına sıra kaydı ----------------------
    durum = {"faz": None}
    kayit = {"valid": [], "test": []}
    neg_h = {"valid": hashlib.sha256(), "test": hashlib.sha256()}
    uyumsuz = []

    def ornek_kontrol(faz, u, hi, il, seq):
        g = gec_id[u]
        k = konum[u].get(hi)
        if k is None or il != min(k, L) or not np.array_equal(seq[:il], g[k - il:k]):
            uyumsuz.append((faz, u, hi))
            return None
        return k

    if full:
        asil = trainer._full_sort_batch_eval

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
                uids = inter[uid_f][pos_u].numpy()
                seqs = inter[list_f][pos_u].numpy()
                ilen = inter[len_f][pos_u].numpy()
                for j in range(len(pos_u)):
                    u, hi, il = int(uids[j]), int(pos_i[j]), int(ilen[j])
                    k = ornek_kontrol(faz, u, hi, il, seqs[j])
                    if k is None:
                        continue
                    tarih = gec_id[u][:k]                       # örnekten önceki tüm etkileşimler (RecBole sırası)
                    gm = torch.zeros(satir.shape[1], dtype=torch.bool)
                    gm[torch.as_tensor(tarih)] = True
                    hg = bool(gm[hi])
                    gm[hi] = False                              # hedef maskelenmez
                    uj = ust[j]
                    top10 = torch.topk(satir[j], 10).indices
                    kayit[faz].append({"u": u, "hi": hi, "r": int(r_all[j]), "e": int(esit[j]), "aday": int(aday[j]),
                                       "il": il, "k": k, "rm": int((uj & ~gm).sum()), "gust": int((uj & gm).sum()),
                                       "gtop10": int(gm[top10].sum()), "hg": int(hg)})
            return out
        setattr(trainer, "_full_sort_batch_eval", sarmal)
    else:
        def sarmal(batched_data):
            # RecBole 1.2.1 Trainer._neg_sample_batch_eval gövdesi birebir (resmî birleşik-satır çıktısı değişmez) +
            # aynı origin_scores'tan örnek başına sıra.
            interaction, row_idx, positive_u, positive_i = batched_data
            batch_size = interaction.length
            if batch_size <= trainer.test_batch_size:
                origin_scores = trainer.model.predict(interaction.to(trainer.device))
            else:
                origin_scores = trainer._spilt_predict(interaction, batch_size)
            col_idx = interaction[iid_f]
            batch_user_num = positive_u[-1] + 1
            scores = torch.full((batch_user_num, trainer.tot_item_num), -np.inf, device=trainer.device)
            scores[row_idx, col_idx] = origin_scores
            faz = durum["faz"]
            with torch.no_grad():
                os_ = origin_scores.detach().cpu()
                items = interaction[iid_f].cpu()
                users = interaction[uid_f].cpu()
                seqs_all = interaction[list_f].cpu()
                ilen_all = interaction[len_f].cpu()
                vals, cnts = torch.unique_consecutive(row_idx, return_counts=True)
                assert torch.equal(vals, torch.arange(int(batch_user_num))), "row_idx bitişik bloklar değil"
                m_say = torch.bincount(positive_u, minlength=int(batch_user_num))
                bas = torch.cumsum(cnts, 0) - cnts
                p_bas = torch.cumsum(m_say, 0) - m_say
                for ui in range(int(batch_user_num)):
                    b, n, m = int(bas[ui]), int(cnts[ui]), int(m_say[ui])
                    assert n % m == 0 and n // m == 101, ("blok boyu", n, m)
                    blk_i = items[b:b + n].view(101, m)
                    blk_s = os_[b:b + n].view(101, m)
                    blk_u = users[b:b + n]
                    assert bool((blk_u == blk_u[0]).all())
                    assert torch.equal(blk_i[0], positive_i[int(p_bas[ui]):int(p_bas[ui]) + m]), "pozitifler blok başında değil"
                    sq = seqs_all[b:b + n].view(101, m, -1)
                    assert bool((sq == sq[0:1]).all()) and bool((ilen_all[b:b + n].view(101, m) == ilen_all[b:b + m].view(1, m)).all()), \
                        "negatif satırlar pozitifin girdi dizisini taşımıyor"
                    u = int(blk_u[0])
                    for j in range(m):
                        hi = int(blk_i[0, j])
                        negs, ns = blk_i[1:, j], blk_s[1:, j]
                        assert not bool((negs == hi).any()), "hedef negatiflerde"
                        neg_h[faz].update(np.asarray([hi] + negs.tolist(), dtype=np.int64).tobytes())
                        il = int(ilen_all[b + j])
                        k = ornek_kontrol(faz, u, hi, il, sq[0, j].numpy())
                        if k is None:
                            continue
                        ps = blk_s[0, j]
                        kayit[faz].append({"u": u, "hi": hi, "r": int((ns > ps).sum()), "e": int((ns == ps).sum()),
                                           "aday": 101, "il": il, "k": k,
                                           "neg_gecmiste": int(np.isin(negs.numpy(), gec_id[u][:k]).sum())})
            return interaction, scores, positive_u, positive_i
        setattr(trainer, "_neg_sample_batch_eval", sarmal)

    sonuc, sure, kb = {}, {}, {}

    def degerlendir(faz, dl):
        durum["faz"] = faz
        t0 = time.time()
        sonuc[faz] = {k: float(v) for k, v in trainer.evaluate(dl, load_best_model=False, show_progress=False).items()}
        sure[faz] = time.time() - t0
        print(f"[k5-h02] {faz}({mod}) RecBole {sonuc[faz]}  ({sure[faz]:.1f}s)", flush=True)
        if uyumsuz:
            print(f"[k5-h02] DUR: {len(uyumsuz)} örnekte geçmiş/hedef/girdi uyuşmazlığı, ilk: {uyumsuz[:5]}", flush=True)
            return 8
        ks = kayit[faz]
        kume = {(dataset.id2token(uid_f, x["u"]), dataset.id2token(iid_f, x["hi"])) for x in ks}
        if len(ks) != len(beklenen_kume[faz]) or kume != beklenen_kume[faz]:
            print(f"[k5-h02] DUR: {faz} örnek kümesi split json ile aynı değil ({len(ks)} vs {len(beklenen_kume[faz])})", flush=True)
            return 8
        kb[faz] = ozet(ks, "r")
        if full:
            kb[faz]["maskeli"] = ozet(ks, "rm")
            fark = max(abs(kb[faz][m] - sonuc[faz][m]) for m in ("ndcg@10", "hit@10", "mrr@10"))
            kb[faz]["max_abs_fark_recbole"] = fark
            if fark > 1e-4:
                print(f"[k5-h02] DUR: örnek başına yeniden hesap RecBole ile uyuşmuyor (|fark|max {fark:.2e})", flush=True)
                return 7
        else:
            kb[faz]["recbole_birlesik_minus_ornek"] = {m: sonuc[faz][m] - kb[faz][m] for m in ("ndcg@10", "hit@10", "mrr@10")}
        return 0

    # --- 5) VALID + KİMLİK KAPISI (test'ten önce) -----------------------------------------------
    rc = degerlendir("valid", valid_data)
    if rc:
        return rc
    met = json.loads((WS / "runs" / run_ref / "metrics.json").read_text(encoding="utf-8"))
    kapi = {"kaynak": f"runs/{run_ref}/metrics.json + valid_per_sample.csv", "uygulandi": full}
    if full:
        ref = pd.read_csv(WS / "runs" / run_ref / "valid_per_sample.csv", dtype={"user_id": str, "hedef_item_id": str})
        refd = {(u, i): (int(r), int(e)) for u, i, r, e in
                zip(ref["user_id"], ref["hedef_item_id"], ref["sira_0"], ref["esit_skor_sayisi"])}
        kendi = {(dataset.id2token(uid_f, x["u"]), dataset.id2token(iid_f, x["hi"])): (x["r"], x["e"]) for x in kayit["valid"]}
        sira_farki = [k for k, v in kendi.items() if refd.get(k, (None,))[0] != v[0]]
        esit_farki = [k for k, v in kendi.items() if refd.get(k, (None, None))[1] != v[1]]
        kapi.update({
            "metrik_4ondalik": {m: [round(sonuc["valid"][m], 4), met[f"val_{m}"]] for m in
                                ("ndcg@10", "hit@10", "mrr@10", "recall@10", "precision@10")},
            "kullanici_ort_6ondalik": [round(kb["valid"]["ndcg@10_kullanici_ort"], 6), met["val_ndcg@10_kullanici_ort"]],
            "n_ornek": [len(kendi), len(refd), met["val_ornek_sayisi"]], "anahtar_kumesi_esit": set(kendi) == set(refd),
            "sira_farki_ornek": len(sira_farki), "esit_skor_farki_ornek": len(esit_farki),
            "sira_farki_ilk": [list(k) + [refd.get(k), kendi[k]] for k in sira_farki[:10]],
            "en_iyi_epoch_ckpt": int(cb["epoch"]), "en_iyi_epoch_metrics": met["en_iyi_epoch"],
            "best_valid_score_ckpt": float(cb["best_valid_score"]),
        })
        # Onaylı tolerans (kullanıcı onayı 2026-10-13, KAPI_TOLERANS): farklı örneklerde |Δsıra| ≤ 1, top-10 sınırını
        # geçen 0, örnek NDCG farkı toplamı 0; metrikler 4 ondalık + kullanıcı-ort 6 ondalık aynı.
        farkli = sorted(set(sira_farki) | set(esit_farki))
        dsira = [kendi[k][0] - refd[k][0] for k in farkli if k in refd]
        top10_gecen = [k for k in farkli if k in refd and (kendi[k][0] < 10) != (refd[k][0] < 10)]
        ndcg_fark_top = float(sum(nd(kendi[k][0]) - nd(refd[k][0]) for k in farkli if k in refd))
        kapi["tolerans"] = dict(KAPI_TOLERANS)
        kapi["tolerans_olcum"] = {"farkli_ornek": len(farkli), "max_abs_delta_sira": max(map(abs, dsira)) if dsira else 0,
                                  "top10_siniri_gecen": len(top10_gecen), "ornek_ndcg_farki_toplam": ndcg_fark_top}
        kapi["gecti"] = (all(abs(v[0] - v[1]) < 5e-5 for v in kapi["metrik_4ondalik"].values())
                         and abs(kapi["kullanici_ort_6ondalik"][0] - kapi["kullanici_ort_6ondalik"][1]) < 5e-7
                         and kapi["anahtar_kumesi_esit"] and len(kendi) == met["val_ornek_sayisi"]
                         and kapi["tolerans_olcum"]["max_abs_delta_sira"] <= 1 and not top10_gecen
                         and ndcg_fark_top == 0.0
                         and kapi["en_iyi_epoch_ckpt"] == kapi["en_iyi_epoch_metrics"])
    else:
        kapi["not"] = ("örneklenmiş protokolde full valid yok; kimlik sha256 (mühür) + ayrı kimlik kapısı koşumu "
                       "(varyantlar/K5_test_H02/kapi/kimlik_kapisi_s<seed>.json) ile sağlanır")
        kapi["gecti"] = None
    print(f"[k5-h02] KİMLİK KAPISI: {json.dumps(kapi, ensure_ascii=False)[:1500]}", flush=True)
    if kapi["gecti"] is False:
        print("[k5-h02] DUR: kimlik kapısı tutmadı — TEST ÇAĞRILMADI", flush=True)
        if a.kimlik_kapisi:
            out_p.write_text(json.dumps({"seed": s, "kapi": kapi, "recbole_valid": sonuc["valid"], "kb_valid": kb["valid"],
                                         "checkpoint_sha256": sha}, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
        return 9
    if a.kimlik_kapisi:
        out_p.write_text(json.dumps({
            "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": s, "kapi": kapi,
            "recbole_valid": sonuc["valid"], "kb_valid": kb["valid"], "checkpoint_sha256": sha,
            "config_farki_yol_cihaz_haric": cfg_fark, "test_cagrildi": False,
            "ortam": {"python": sys.version.split()[0], "torch": torch.__version__, "recbole": recbole.__version__,
                      "numpy": np.__version__, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                      "torch_threads": torch.get_num_threads()},
            "sure_sn": round(time.time() - t_bas, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[k5-h02] KİMLİK KAPISI GEÇTİ (test çağrılmadı) → {out_p}", flush=True)
        shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
        return 0

    if a.duman_yalniz_valid:
        print(f"[k5-h02] DUMAN (test çağrılmadı): kb_valid={json.dumps(kb['valid'], ensure_ascii=False)} "
              f"recbole_valid={sonuc['valid']} valid_neg_sha={neg_h['valid'].hexdigest() if not full else None} "
              f"sure={sure['valid']:.1f}s", flush=True)
        shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
        return 0

    # --- 6) TEST ----------------------------------------------------------------------------------
    rc = degerlendir("test", test_data)
    if rc:
        return rc

    # --- 7) Çıktılar --------------------------------------------------------------------------------
    sira_anahtar = "rm" if a.protokol == "maskeli" else "r"

    def satirlar_yaz(faz, yol):
        sat = []
        for x in kayit[faz]:
            r = x[sira_anahtar]
            d = {"user_id": dataset.id2token(uid_f, x["u"]), "hedef_item_id": dataset.id2token(iid_f, x["hi"]),
                 "sira_0": r, "esit_skor_sayisi": x["e"], "aday_sayisi": x["aday"],
                 "ndcg@10": nd(r), "hit@10": int(r < 10), "rr@10": rr(r),
                 "girdi_uzunlugu": x["il"], "ornek_oncesi_gecmis_uzunlugu": x["k"]}
            if full:
                d.update({"sira_maskesiz": x["r"], "sira_maskeli": x["rm"], "gecmis_ustte": x["gust"],
                          "gecmis_top10_maskesiz": x["gtop10"], "hedef_gecmiste": x["hg"]})
            else:
                d["negatif_gecmiste"] = x["neg_gecmiste"]
            sat.append(d)
        with open(yol, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sat[0]))
            w.writeheader(); w.writerows(sat)
        return sat

    sat_t = satirlar_yaz("test", rd / "preds_test.csv")
    satirlar_yaz("valid", rd / "preds_valid.csv")

    def kova(n):  # örnek anındaki geçmiş (RecBole sırasında örnekten önceki etkileşim sayısı)
        return "gecmis_le50" if n <= 50 else ("gecmis_51_200" if n <= 200 else "gecmis_gt200")
    alt = {}
    for d in sat_t:
        alt.setdefault(kova(d["ornek_oncesi_gecmis_uzunlugu"]), []).append(d["ndcg@10"])
    alt_grup = {f"test_ndcg@10_{k}": round(float(np.mean(v)), 6) for k, v in sorted(alt.items())}
    alt_grup.update({f"n_{k}": len(v) for k, v in sorted(alt.items())})

    T = kb["test"]["maskeli"] if a.protokol == "maskeli" else kb["test"]
    V = kb["valid"]["maskeli"] if a.protokol == "maskeli" else kb["valid"]
    metrics = {f"test_{m}": T[m] for m in ("ndcg@10", "hit@10", "mrr@10")}
    metrics["test_recall@10"] = T["hit@10"]
    metrics.update({f"test_{m}_kullanici_ort": round(T[f"{m}_kullanici_ort"], 6) for m in ("ndcg@10", "hit@10", "mrr@10")})
    metrics.update({"test_n_ornek": T["n_ornek"], "test_n_kullanici": T["n_kullanici"]})
    if full and a.protokol == "full":
        metrics["test_precision@10"] = sonuc["test"]["precision@10"]
        metrics["test_ndcg@10_recbole"] = sonuc["test"]["ndcg@10"]
    if a.protokol == "maskeli":
        metrics["kontrol_test_ndcg@10_maskesiz"] = sonuc["test"]["ndcg@10"]
    if not full:
        metrics.update({f"test_{m}_recbole_birlesik": sonuc["test"][m] for m in ("ndcg@10", "hit@10", "mrr@10")})
        metrics["negatif_sha256"] = neg_h["test"].hexdigest()
        metrics["ort_negatif_gecmiste"] = round(float(np.mean([d["negatif_gecmiste"] for d in sat_t])), 4)
    metrics.update({f"kontrol_valid_{m}": V[m] for m in ("ndcg@10", "hit@10", "mrr@10")})
    metrics.update({f"kontrol_valid_{m}_kullanici_ort": round(V[f"{m}_kullanici_ort"], 6) for m in ("ndcg@10", "hit@10", "mrr@10")})
    if not full:
        metrics.update({f"kontrol_valid_{m}_recbole_birlesik": sonuc["valid"][m] for m in ("ndcg@10", "hit@10", "mrr@10")})
    metrics["kimlik_kapisi"] = {True: 1, None: -1}.get(kapi["gecti"], 0)
    metrics.update({
        "egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
        "cihaz": f"cpu ({platform.machine()}) — yalnız çıkarım (K5 ikinci açılış, H02_P2); eğitim: Colab "
                 + {42: "T4", 1234: "T4 (epoch 0–9) + A100-40GB (10–99)", 2020: "T4 (0–75) + A100-40GB (76–147)"}[s],
        "param_sayisi": param, "protokol": a.protokol, "bolme": "P2_TO_RS811", "degerlendirme_mod": mod,
        "MAX_ITEM_LIST_LENGTH": L, "degerlendirme_sure_sn": round(sure["valid"] + sure["test"], 2),
        "en_iyi_epoch": int(cb["epoch"]), "ort_aday_sayisi": round(float(np.mean([d["aday_sayisi"] for d in sat_t])), 3),
        "alt_grup": alt_grup,
    })
    if full:
        metrics["hedef_gecmiste_n"] = int(sum(d["hedef_gecmiste"] for d in sat_t))
        metrics["ort_gecmis_top10_maskesiz"] = round(float(np.mean([d["gecmis_top10_maskesiz"] for d in sat_t])), 4)
    Path(a.out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    tani = {
        "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": s,
        "protokol": a.protokol, "mod": mod, "eval_args": eval_args,
        "maske_tanimi": ("her örnek için kullanıcının o örnekten ÖNCEKİ tüm etkileşimleri (RecBole sırası g[:k]: train + valid "
                         "+ aynı kullanıcının daha önceki test örnekleri), L'ye kırpılmadan; hedef maskelenmez; valid'de de "
                         "g[:k]") if a.protokol == "maskeli" else None,
        "orneklenmis_not": None if full else (
            "ana değer örnek başına: hedef kendi girdi dizisiyle, RecBole'un o örnek için çektiği 100 negatife karşı (yalnız "
            "hedef dışlanır). RecBole 1.2.1 resmî çıktısı (recbole_valid/recbole_test) kullanıcının tüm örneklerini tek "
            "satırda birleştirir (çok pozitifli, farklı girdi dizilerinden gelen skorlar aynı satıra yazılır)."),
        "checkpoint": {"yol": ckpt_rel, "sha256": sha["best"], "cfg_kaynagi": cfg_rel, "cfg_sha256": sha["cfg"],
                       "muhur": MUHUR, "en_iyi_epoch": int(cb["epoch"]), "best_valid_score_ckpt": float(cb["best_valid_score"])},
        "config_farki_yol_cihaz_haric": cfg_fark,
        "kimlik_kapisi": kapi,
        "recbole_valid": sonuc["valid"], "recbole_test": sonuc["test"],
        "ornek_bazli": kb,
        "negatif_sha256": None if full else {"valid": neg_h["valid"].hexdigest(), "test": neg_h["test"].hexdigest()},
        "veri": {"user_num": int(dataset.user_num), "item_num": item_num, "veri_hazirlama_sn": round(veri_sn, 1)},
        "ortam": {"python": sys.version.split()[0], "torch": torch.__version__, "recbole": recbole.__version__,
                  "numpy": np.__version__, "platform": platform.platform(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                  "deterministic": torch.are_deterministic_algorithms_enabled(), "torch_threads": torch.get_num_threads()},
        "sure": {"toplam_sn": round(time.time() - t_bas, 1), "valid_sn": round(sure["valid"], 2), "test_sn": round(sure["test"], 2)},
    }
    (rd / "test_tani.json").write_text(json.dumps(tani, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    print(f"[k5-h02] seed {s} {a.protokol}: TEST NDCG@10 {metrics['test_ndcg@10']:.4f} HR@10 {metrics['test_hit@10']:.4f} "
          f"MRR@10 {metrics['test_mrr@10']:.4f} | kullanıcı-ort NDCG@10 {metrics['test_ndcg@10_kullanici_ort']:.4f} | "
          f"n {T['n_ornek']} örnek / {T['n_kullanici']} kullanıcı", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
