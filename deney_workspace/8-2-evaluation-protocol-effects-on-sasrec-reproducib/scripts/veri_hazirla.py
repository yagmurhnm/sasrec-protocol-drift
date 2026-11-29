#!/usr/bin/env python3
"""Faz K2 — MovieLens-1M veri hazirlama (konu 8.2, SASRec protokol etkisi).

Tekrarlanabilir: yerelde ve Colab'da ayni komutla kosar.

    python -I scripts/veri_hazirla.py --ws <WS_KOKU>

Yaptiklari (her adimin ciktisi data/data_manifest.json'a yazilir):
  1. Programatik indirme -> data/raw/  (RecBole resmi atomik zip + GroupLens orijinal zip)
     RecBole url.yaml'daki S3 adresi 403 donerse RecBole/RecSysDatasets README'sindeki
     resmi Google Drive aynasina duser (hangisinin kullanildigi kaydedilir).
  2. Butunluk: boyut, SHA256, GroupLens resmi MD5 (ml-1m.zip.md5) eslesmesi.
  3. Atomik dosya <-> ratings.dat capraz dogrulama (satir satir + kume esitligi).
  4. Ham istatistikler.
  5. RecBole 1.2.1 Config(model='SASRec', dataset='ml-1m') gercek degerleri + create_dataset.
  6. Bolme protokolleri: P1 LOO (RecBole varsayilan), P2 global zamansal RS 8:1:1 (TO, group_by none),
     P2b RecBole TS (bilgi amacli). Split parmak izleri data/splits/*.json.
  7. Sizinti denetimleri (a)-(d) + tie davranisi ve seed bagimsizligi.
Test kumesi yalnizca sayim/istatistik icin okunur; hicbir donusum uygulanmaz.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

RECBOLE_S3_URL = "https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/MovieLens/ml-1m.zip"
# RecSysDatasets README -> Google Drive klasoru 1so0lckI6N6_niVEYaBu-LIcpOdZf99kj
# icindeki ProcessedDatasets/MovieLens/ml-1m.zip dosyasinin kimligi:
RECBOLE_GDRIVE_ID = "1sqgFpwHNWNPaMlVFHbQQXIRaAN9i3KUJ"
RECBOLE_GDRIVE_URL = (
    "https://drive.usercontent.google.com/download?id=" + RECBOLE_GDRIVE_ID + "&export=download&confirm=t"
)
GROUPLENS_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
GROUPLENS_MD5_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5"

SEEDS = [2020, 2021, 2022]


# ----------------------------------------------------------------------------- yardimcilar
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url, dest, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (veri_hazirla.py)"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + ".part", "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(dest + ".part", dest)


def is_zip(path):
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except zipfile.BadZipFile:
        return False


def safe_extract(zpath, dest, allowed=None):
    """Yol-gecisi (zip slip) korumali acma; izinli uye listesi verilirse disindakini reddeder."""
    os.makedirs(dest, exist_ok=True)
    root = os.path.realpath(dest)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        for n in names:
            if n.endswith("/"):
                continue
            if allowed is not None and n not in allowed:
                raise RuntimeError(f"Beklenmeyen zip uyesi: {n}")
            target = os.path.realpath(os.path.join(dest, n))
            if not target.startswith(root + os.sep):
                raise RuntimeError(f"Zip yol gecisi reddedildi: {n}")
        z.extractall(dest)
    return names


def now_utc():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def ts2iso(t):
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def dir_listing(root):
    out = []
    for d, _, files in os.walk(root):
        for fn in sorted(files):
            p = os.path.join(d, fn)
            rel = os.path.relpath(p, root)
            if rel.startswith("hf_cache") or rel.startswith("_recbole_tmp") or rel.startswith("data_manifest."):
                continue
            out.append({"yol": rel, "bayt": os.path.getsize(p)})
    out.sort(key=lambda x: x["yol"])
    return out


# ----------------------------------------------------------------------------- 1-2 indirme
def download_all(data_dir, force=False):
    raw = os.path.join(data_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    log_path = os.path.join(raw, "indirme_kaydi.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}

    # --- RecBole resmi atomik zip
    rb = os.path.join(raw, "recbole_ml-1m.zip")
    if force or not (os.path.exists(rb) and is_zip(rb)):
        attempts = []
        used = None
        for url in (RECBOLE_S3_URL, RECBOLE_GDRIVE_URL):
            try:
                http_get(url, rb)
                if is_zip(rb):
                    used = url
                    attempts.append({"url": url, "sonuc": "OK"})
                    break
                attempts.append({"url": url, "sonuc": "zip degil (HTML/hata sayfasi)"})
            except Exception as e:  # noqa: BLE001
                attempts.append({"url": url, "sonuc": f"HATA: {type(e).__name__}: {e}"})
        if used is None:
            raise SystemExit("RecBole atomik zip indirilemedi: " + json.dumps(attempts))
        log["recbole"] = {"kullanilan_url": used, "denemeler": attempts, "indirme_utc": now_utc()}
    # --- GroupLens orijinal zip
    gl = os.path.join(raw, "grouplens_ml-1m.zip")
    if force or not (os.path.exists(gl) and is_zip(gl)):
        http_get(GROUPLENS_URL, gl)
        log["grouplens"] = {"kullanilan_url": GROUPLENS_URL, "indirme_utc": now_utc()}
    # --- GroupLens resmi MD5
    md5_path = os.path.join(raw, "grouplens_ml-1m.zip.md5")
    if force or not os.path.exists(md5_path):
        http_get(GROUPLENS_MD5_URL, md5_path)
        log["grouplens_md5"] = {"kullanilan_url": GROUPLENS_MD5_URL, "indirme_utc": now_utc()}
    json.dump(log, open(log_path, "w"), indent=2, ensure_ascii=False)

    official_md5 = open(md5_path).read().strip().split("=")[-1].strip()
    out = {
        "indirme_kaydi": log,
        "dosyalar": {},
    }
    for key, p in (("recbole_ml-1m.zip", rb), ("grouplens_ml-1m.zip", gl)):
        with zipfile.ZipFile(p) as z:
            members = [{"ad": i.filename, "bayt": i.file_size, "crc32": format(i.CRC, "08x")} for i in z.infolist()]
        out["dosyalar"][key] = {"bayt": os.path.getsize(p), "sha256": sha256(p), "md5": md5(p), "uyeler": members}
    out["dosyalar"]["grouplens_ml-1m.zip"]["resmi_md5"] = official_md5
    out["dosyalar"]["grouplens_ml-1m.zip"]["md5_eslesme"] = (
        out["dosyalar"]["grouplens_ml-1m.zip"]["md5"] == official_md5
    )
    out["dosyalar"]["recbole_ml-1m.zip"]["resmi_hash"] = "yayinlanmamis (RecBole hash yayinlamiyor)"

    # --- acma
    atomic_dir = os.path.join(data_dir, "ml-1m")
    safe_extract(rb, atomic_dir, allowed={"ml-1m.inter", "ml-1m.item", "ml-1m.user", "README.md"})
    gl_dir = os.path.join(raw, "grouplens")
    safe_extract(gl, gl_dir, allowed={"ml-1m/", "ml-1m/movies.dat", "ml-1m/ratings.dat", "ml-1m/README", "ml-1m/users.dat"})
    out["acilan"] = {
        "atomik": {fn: {"bayt": os.path.getsize(os.path.join(atomic_dir, fn)), "sha256": sha256(os.path.join(atomic_dir, fn))}
                   for fn in sorted(os.listdir(atomic_dir))},
        "grouplens": {fn: {"bayt": os.path.getsize(os.path.join(gl_dir, "ml-1m", fn)), "sha256": sha256(os.path.join(gl_dir, "ml-1m", fn))}
                      for fn in sorted(os.listdir(os.path.join(gl_dir, "ml-1m")))},
    }
    return out, atomic_dir, os.path.join(gl_dir, "ml-1m")


# ----------------------------------------------------------------------------- 3-4 ham
def load_raw(gl_ml1m_dir, atomic_dir):
    ratings = pd.read_csv(os.path.join(gl_ml1m_dir, "ratings.dat"), sep="::", engine="python", header=None,
                          names=["user_id", "item_id", "rating", "timestamp"], dtype=np.int64)
    inter = pd.read_csv(os.path.join(atomic_dir, "ml-1m.inter"), sep="\t", header=0)
    inter_header = list(inter.columns)
    inter.columns = ["user_id", "item_id", "rating", "timestamp"]
    for c in inter.columns:
        inter[c] = inter[c].astype(np.int64)
    return ratings, inter, inter_header


def cross_check(ratings, inter, gl_ml1m_dir, atomic_dir):
    res = {"ratings_dat_satir": int(len(ratings)), "ml1m_inter_satir": int(len(inter))}
    same_len = len(ratings) == len(inter)
    res["satir_sirasi_birebir_ayni"] = bool(same_len and (ratings.values == inter.values).all())
    a = ratings.sort_values(list(ratings.columns), kind="mergesort").values
    b = inter.sort_values(list(inter.columns), kind="mergesort").values
    res["kume_esit_(u,i,r,t)"] = bool(same_len and (a == b).all())
    # item / user dosyalari
    movies = pd.read_csv(os.path.join(gl_ml1m_dir, "movies.dat"), sep="::", engine="python", header=None, encoding="latin-1")
    users = pd.read_csv(os.path.join(gl_ml1m_dir, "users.dat"), sep="::", engine="python", header=None)
    item_at = pd.read_csv(os.path.join(atomic_dir, "ml-1m.item"), sep="\t", header=0, encoding="latin-1")
    user_at = pd.read_csv(os.path.join(atomic_dir, "ml-1m.user"), sep="\t", header=0)
    res["movies_dat_satir"] = int(len(movies))
    res["ml1m_item_satir"] = int(len(item_at))
    res["ml1m_item_baslik"] = list(item_at.columns)
    res["item_id_kumesi_esit"] = set(movies[0].tolist()) == set(item_at.iloc[:, 0].astype(int).tolist())
    res["users_dat_satir"] = int(len(users))
    res["ml1m_user_satir"] = int(len(user_at))
    res["ml1m_user_baslik"] = list(user_at.columns)
    res["user_id_kumesi_esit"] = set(users[0].tolist()) == set(user_at.iloc[:, 0].astype(int).tolist())
    return res


def raw_stats(df):
    s = {}
    s["kullanici"] = int(df.user_id.nunique())
    s["oge_etkilesimli"] = int(df.item_id.nunique())
    s["etkilesim"] = int(len(df))
    s["yogunluk"] = s["etkilesim"] / (s["kullanici"] * s["oge_etkilesimli"])
    s["seyreklik"] = 1 - s["yogunluk"]
    s["rating_dagilimi"] = {int(k): int(v) for k, v in df.rating.value_counts().sort_index().items()}
    s["rating_ortalama"] = float(df.rating.mean())
    uc = df.groupby("user_id").size()
    ic = df.groupby("item_id").size()
    q = lambda x: {"min": int(x.min()), "q25": float(x.quantile(.25)), "medyan": float(x.median()),
                   "ortalama": float(x.mean()), "q75": float(x.quantile(.75)), "maks": int(x.max())}
    s["kullanici_basina_etkilesim"] = q(uc)
    s["oge_basina_etkilesim"] = q(ic)
    s["kullanici_<20_etkilesim"] = int((uc < 20).sum())
    s["oge_<5_etkilesim"] = int((ic < 5).sum())
    s["oge_tek_etkilesim"] = int((ic == 1).sum())
    s["zaman_min"] = ts2iso(df.timestamp.min())
    s["zaman_max"] = ts2iso(df.timestamp.max())
    s["zaman_min_unix"] = int(df.timestamp.min())
    s["zaman_max_unix"] = int(df.timestamp.max())
    yrs = pd.to_datetime(df.timestamp, unit="s", utc=True).dt.year.value_counts().sort_index()
    s["yil_dagilimi"] = {int(k): int(v) for k, v in yrs.items()}
    # 5-core (yinelemeli, kullanici>=5 ve oge>=5) — yalniz bilgi: RecBole varsayilaninda UYGULANMAZ
    d = df[["user_id", "item_id"]]
    while True:
        u = d.groupby("user_id").size(); i = d.groupby("item_id").size()
        keep = d.user_id.map(u).ge(5) & d.item_id.map(i).ge(5)
        if keep.all():
            break
        d = d[keep]
    s["bilgi_5core_sonrasi"] = {"kullanici": int(d.user_id.nunique()), "oge": int(d.item_id.nunique()), "etkilesim": int(len(d))}
    return s


def leakage_raw(df):
    r = {}
    r["(c)_tekrar_(user,item)_cifti"] = int(df.duplicated(["user_id", "item_id"]).sum())
    r["(c)_tekrar_(user,item,timestamp)"] = int(df.duplicated(["user_id", "item_id", "timestamp"]).sum())
    r["(c)_tam_satir_tekrari"] = int(df.duplicated().sum())
    # (d) ties: kullanici ici zaman sirali (kararli) ardisik ciftler
    d = df.reset_index().rename(columns={"index": "dosya_sirasi"})
    # RecBole 'timestamp:float' alanini torch.float32'ye cevirir -> ~1e9 civarinda 64 sn cozunurluk.
    d["ts32"] = d.timestamp.values.astype(np.float32).astype(np.int64)
    dev = np.abs(d.ts32.values - d.timestamp.values)
    r["(d)_float32_yuvarlama_maks_sapma_sn"] = int(dev.max())
    r["(d)_float32_yuvarlama_ortalama_sapma_sn"] = float(dev.mean())
    r["(d)_float32_degisen_timestamp_orani"] = float((dev > 0).mean())
    r["(d)_benzersiz_timestamp_saniye"] = int(d.timestamp.nunique())
    r["(d)_benzersiz_timestamp_float32"] = int(d.ts32.nunique())
    same_u_file = d.user_id.values[1:] == d.user_id.values[:-1]
    r["(d)_dosya_sirasi_kullanici_ici_zamanca_azalmayan_orani"] = float(
        (d.timestamp.values[1:] >= d.timestamp.values[:-1])[same_u_file].mean())
    for key, tag in (("timestamp", "saniye"), ("ts32", "float32")):
        e = d.sort_values(["user_id", key, "dosya_sirasi"], kind="mergesort")
        same_user = e.user_id.values[1:] == e.user_id.values[:-1]
        same_ts = e[key].values[1:] == e[key].values[:-1]
        n_pairs = int(same_user.sum())
        n_tie = int((same_user & same_ts).sum())
        r["(d)_ardisik_cift_sayisi"] = n_pairs
        r[f"(d)_ayni_timestamp_ardisik_cift_{tag}"] = n_tie
        r[f"(d)_tie_orani_{tag}"] = n_tie / n_pairs
    d = d.sort_values(["user_id", "timestamp", "dosya_sirasi"], kind="mergesort")
    # en az bir baska etkilesimle ayni (user, timestamp)'i paylasan etkilesim orani
    grp = d.groupby(["user_id", "timestamp"]).size()
    r["(d)_baska_etkilesimle_ayni_saniyede_olan_etkilesim"] = int(grp[grp > 1].sum())
    r["(d)_bu_etkilesimlerin_orani"] = float(grp[grp > 1].sum() / len(d))
    r["(d)_global_ayni_timestamp_paylasan_etkilesim_orani"] = float(
        (df.timestamp.map(df.timestamp.value_counts()) > 1).mean())
    return r, d


# ----------------------------------------------------------------------------- 5 RecBole
CONFIG_KEYS = ["load_col", "unload_col", "unused_col", "rm_dup_inter", "val_interval",
               "filter_inter_by_user_or_item", "user_inter_num_interval", "item_inter_num_interval",
               "threshold", "normalize_all", "normalize_field", "MAX_ITEM_LIST_LENGTH", "eval_args",
               "repeatable", "train_neg_sample_args", "eval_neg_sample_args", "metrics", "topk",
               "valid_metric", "seed", "reproducibility", "loss_type", "MODEL_TYPE", "benchmark_filename",
               "USER_ID_FIELD", "ITEM_ID_FIELD", "TIME_FIELD"]

# RecBole belgelerinin sequential modeller icin zorunlu kildigi iki ayar (gerekce manifestte):
SEQ_REQUIRED = {"train_neg_sample_args": None, "load_col": {"inter": ["user_id", "item_id", "timestamp"]}}


def make_config(data_dir, extra=None, seed=None):
    from recbole.config import Config
    cd = {"data_path": data_dir, "use_gpu": False, "show_progress": False, "state": "WARNING"}
    cd.update(SEQ_REQUIRED)
    if extra:
        cd.update(extra)
    if seed is not None:
        cd["seed"] = seed
    return Config(model="SASRec", dataset="ml-1m", config_dict=cd)


def cfg_dump(cfg):
    out = {}
    for k in CONFIG_KEYS:
        v = cfg[k]
        out[k] = v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else str(v)
    return json.loads(json.dumps(out, default=str))


def recbole_defaults_probe(data_dir):
    """Saf varsayilan (yalniz CE icin zorunlu train_neg_sample_args=None) ne yapar?"""
    from recbole.config import Config
    from recbole.data import create_dataset
    r = {}
    try:
        Config(model="SASRec", dataset="ml-1m", config_dict={"data_path": data_dir, "use_gpu": False})
        r["hic_override_yok_Config"] = "OK"
    except Exception as e:  # noqa: BLE001
        r["hic_override_yok_Config"] = f"{type(e).__name__}: {str(e)[:200]}"
    cfg = Config(model="SASRec", dataset="ml-1m",
                 config_dict={"data_path": data_dir, "use_gpu": False, "train_neg_sample_args": None, "state": "WARNING"})
    r["yalniz_neg_none_config"] = cfg_dump(cfg)
    ds = create_dataset(cfg)
    r["yalniz_neg_none_kalan_alanlar"] = list(ds.field2type.keys())
    try:
        ds.build()
        r["yalniz_neg_none_build"] = "OK"
    except Exception as e:  # noqa: BLE001
        r["yalniz_neg_none_build"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
    return r


def ds_split_frame(ds, which):
    """Bolunmus RecBole veri kumesinden hedef (target) etkilesimleri ham token'larla dondur."""
    u = ds.inter_feat[ds.uid_field].numpy()
    i = ds.inter_feat[ds.iid_field].numpy()
    t = ds.inter_feat[ds.time_field].numpy()
    L = ds.inter_feat[ds.item_list_length_field].numpy()
    return pd.DataFrame({
        "user_id": ds.id2token(ds.uid_field, u).astype(np.int64),
        "item_id": ds.id2token(ds.iid_field, i).astype(np.int64),
        "ts_f32": t.astype(np.int64),
        "item_length": L.astype(np.int64),
        "split": which,
    })


def attach_true_ts(parts, ratings):
    """RecBole float32 zaman damgasi yaninda (user,item) -> gercek saniye (ML-1M'de (u,i) tekil)."""
    m = ratings[["user_id", "item_id", "timestamp"]]
    out = []
    for p in parts:
        q = p.merge(m, on=["user_id", "item_id"], how="left", validate="one_to_one")
        assert q.timestamp.notna().all() and len(q) == len(p)
        out.append(q)
    return out


def fingerprint(df):
    arr = df[["user_id", "item_id", "timestamp"]].to_numpy(dtype=np.int64)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_protocol(data_dir, extra=None, seed=None):
    from recbole.data import create_dataset
    from recbole.utils import init_seed
    cfg = make_config(data_dir, extra=extra, seed=seed)
    init_seed(cfg["seed"], cfg["reproducibility"])
    ds = create_dataset(cfg)
    stats_txt = str(ds)
    pre = {
        "user_num_(padding_dahil)": int(ds.user_num),
        "item_num_(padding_dahil)": int(ds.item_num),
        "inter_num": int(ds.inter_num),
        "avg_actions_of_users": float(ds.avg_actions_of_users),
        "avg_actions_of_items": float(ds.avg_actions_of_items),
        "sparsity": float(ds.sparsity),
        "alanlar": list(ds.field2type.keys()),
    }
    t0 = time.time()
    tr, va, te = ds.build()  # data_preparation() icinde cagrilan ayni fonksiyon
    parts = [ds_split_frame(x, n) for x, n in ((tr, "train"), (va, "valid"), (te, "test"))]
    return cfg, pre, stats_txt, parts, time.time() - t0


def split_counts(parts):
    out = {}
    for p in parts:
        n = p.split.iloc[0] if len(p) else "?"
        out[n] = {"ornek_(hedef_etkilesim)": int(len(p)), "kullanici": int(p.user_id.nunique()),
                  "oge_(hedef)": int(p.item_id.nunique()),
                  "zaman_min": ts2iso(p.timestamp.min()) if len(p) else None,
                  "zaman_max": ts2iso(p.timestamp.max()) if len(p) else None,
                  "zaman_min_unix": int(p.timestamp.min()) if len(p) else None,
                  "zaman_max_unix": int(p.timestamp.max()) if len(p) else None,
                  "float32_zaman_min_unix": int(p.ts_f32.min()) if len(p) else None,
                  "float32_zaman_max_unix": int(p.ts_f32.max()) if len(p) else None,
                  "parmak_izi_sha256": fingerprint(p)}
    return out


# ----------------------------------------------------------------------------- 6-7 protokoller + sizinti
def loo_reference(d_sorted, key="ts32"):
    """Etkilesim duzeyi LOO: kullanici ici (key, dosya_sirasi) kararli sira; son=test, sondan ikinci=valid.
    key='ts32' RecBole'un gercek davranisi (float32 timestamp); key='timestamp' saniye cozunurlugu."""
    d = d_sorted.sort_values(["user_id", key, "dosya_sirasi"], kind="mergesort").copy()
    d["sira"] = d.groupby("user_id").cumcount()
    d["n"] = d.user_id.map(d.groupby("user_id").size())
    d["rol"] = np.where(d.sira == d.n - 1, "test", np.where(d.sira == d.n - 2, "valid", "train"))
    return d


def loo_leakage(dref, rb_parts):
    r = {}
    tr = dref[dref.rol == "train"]; va = dref[dref.rol == "valid"]; te = dref[dref.rol == "test"]
    r["etkilesim_duzeyi"] = {"train_etkilesim_(ilk_etkilesim_dahil)": int(len(tr)), "valid": int(len(va)), "test": int(len(te)),
                             "train_kullanici": int(tr.user_id.nunique()), "valid_kullanici": int(va.user_id.nunique()),
                             "test_kullanici": int(te.user_id.nunique())}
    # RecBole hedefleriyle eslesme
    rb_te = rb_parts[2][["user_id", "item_id", "timestamp"]].sort_values("user_id").reset_index(drop=True)
    rb_va = rb_parts[1][["user_id", "item_id", "timestamp"]].sort_values("user_id").reset_index(drop=True)
    rb_tr_n = len(rb_parts[0])
    r["RecBole_train_ornek_=_train_etkilesim_-_kullanici"] = bool(rb_tr_n == len(tr) - tr.user_id.nunique())
    my_te = te[["user_id", "item_id", "timestamp"]].sort_values("user_id").reset_index(drop=True)
    my_va = va[["user_id", "item_id", "timestamp"]].sort_values("user_id").reset_index(drop=True)
    r["referans_LOO_ile_RecBole_test_ayni"] = bool(rb_te.equals(my_te))
    r["referans_LOO_ile_RecBole_valid_ayni"] = bool(rb_va.equals(my_va))
    # (a) test ogesi ayni kullanicinin train'inde var mi
    trs = set(zip(tr.user_id, tr.item_id))
    r["(a)_test_ogesi_ayni_kullanicinin_trainde"] = int(sum((u, i) in trs for u, i in zip(te.user_id, te.item_id)))
    r["(a)_valid_ogesi_ayni_kullanicinin_trainde"] = int(sum((u, i) in trs for u, i in zip(va.user_id, va.item_id)))
    r["(a)_test_ogesi_ayni_kullanicinin_validinde"] = int(sum(a == b for a, b in zip(my_te.item_id, my_va.item_id)))
    # (a') test hedef ogesi train'de HIC gorulmemis (soguk oge)
    tr_items = set(tr.item_id)
    r["(a')_test_ogesi_trainde_hic_yok"] = int((~te.item_id.isin(tr_items)).sum())
    r["(a')_valid_ogesi_trainde_hic_yok"] = int((~va.item_id.isin(tr_items)).sum())
    # (b) global zamansal sizinti (Ji vd. 2023 tipi)
    train_ts = np.sort(tr.timestamp.values)
    n_tr = len(train_ts)
    for name, part in (("test", te), ("valid", va)):
        t = part.timestamp.values
        later = n_tr - np.searchsorted(train_ts, t, side="right")  # baska kullanicilarin (kendi train'i hep <= t)
        frac = later / n_tr
        r[f"(b)_{name}_ornek_sayisi"] = int(len(t))
        r[f"(b)_{name}_en_az_1_sonraki_train_etkilesimi_olan"] = int((later > 0).sum())
        r[f"(b)_{name}_en_az_1_sonraki_train_orani"] = float((later > 0).mean())
        r[f"(b)_{name}_sonraki_train_payi_ortalama"] = float(frac.mean())
        r[f"(b)_{name}_sonraki_train_payi_medyan"] = float(np.median(frac))
        r[f"(b)_{name}_sonraki_train_payi_>=%50_olan_oran"] = float((frac >= 0.5).mean())
        r[f"(b)_{name}_zaman_min"] = ts2iso(t.min()); r[f"(b)_{name}_zaman_medyan"] = ts2iso(np.median(t))
        r[f"(b)_{name}_zaman_max"] = ts2iso(t.max())
    # (b') train etkilesimlerinin kaci en erken test etkilesiminden / test medyanindan sonra?
    te_med = np.median(te.timestamp.values)
    r["(b')_train_etkilesimi_test_medyan_zamanindan_sonra"] = int((tr.timestamp.values > te_med).sum())
    r["(b')_train_etkilesimi_test_medyan_zamanindan_sonra_orani"] = float((tr.timestamp.values > te_med).mean())
    r["(b')_train_zaman_max"] = ts2iso(tr.timestamp.max())
    # (d) LOO sinirinda tie: hangi ogenin test olacagi belirsiz kullanicilar
    g = dref.groupby("user_id")
    last_ts = g.timestamp.transform("max")
    n_at_last = dref[dref.timestamp == last_ts].groupby("user_id").size()
    r["(d)_son_zaman_damgasinda_>1_etkilesimi_olan_kullanici_(test_belirsiz)"] = int((n_at_last > 1).sum())
    r["(d)_test_valid_ayni_timestamp_kullanici"] = int((my_te.timestamp.values == my_va.timestamp.values).sum())
    # valid ile son train ayni timestamp?
    last_tr = tr.groupby("user_id").timestamp.max().reindex(my_va.user_id).values
    r["(d)_valid_son_train_ayni_timestamp_kullanici"] = int((last_tr == my_va.timestamp.values).sum())
    # float32 kovasi icinde de belirsizlik
    last32 = g.ts32.transform("max")
    n_at_last32 = dref[dref.ts32 == last32].groupby("user_id").size()
    r["(d)_son_float32_damgasinda_>1_etkilesimi_olan_kullanici"] = int((n_at_last32 > 1).sum())
    # saniye cozunurluklu (dogru) LOO ile RecBole float32 LOO farki
    sec = loo_reference(dref, key="timestamp")
    sec_te = sec[sec.rol == "test"].sort_values("user_id"); sec_va = sec[sec.rol == "valid"].sort_values("user_id")
    r["(d)_saniye_LOO_vs_RecBole_LOO_test_ogesi_farkli_kullanici"] = int((sec_te.item_id.values != my_te.item_id.values).sum())
    r["(d)_saniye_LOO_vs_RecBole_LOO_valid_ogesi_farkli_kullanici"] = int((sec_va.item_id.values != my_va.item_id.values).sum())
    r["(d)_RecBole_test_ogesi_gercekte_kullanicinin_son_saniyesinde_degil"] = int(
        (my_te.timestamp.values < sec_te.timestamp.values).sum())
    # Tie'larin ters cozulmesi (ayni float32 kovasinda dosya sirasi tersine) halinde test ogesi degisen kullanici sayisi
    alt = dref.sort_values(["user_id", "ts32", "dosya_sirasi"], ascending=[True, True, False], kind="mergesort")
    alt_te = alt.groupby("user_id").tail(1).sort_values("user_id")
    r["(d)_tie_ters_cozulurse_test_ogesi_degisen_kullanici"] = int((alt_te.item_id.values != my_te.item_id.values).sum())
    alt_va = alt.groupby("user_id").nth(-2).sort_values("user_id")
    r["(d)_tie_ters_cozulurse_valid_ogesi_degisen_kullanici"] = int((alt_va.item_id.values != my_va.item_id.values).sum())
    return r, my_va, my_te


def global_split_leakage(parts):
    tr, va, te = parts
    r = {}
    r["float32_train_max_<=_valid_min"] = bool(tr.ts_f32.max() <= va.ts_f32.min())
    r["float32_valid_max_<=_test_min"] = bool(va.ts_f32.max() <= te.ts_f32.min())
    r["saniye_train_max_<=_valid_min"] = bool(tr.timestamp.max() <= va.timestamp.min())
    r["saniye_valid_max_<=_test_min"] = bool(va.timestamp.max() <= te.timestamp.min())
    r["saniye_valid_min_sonrasi_train_ornegi"] = int((tr.timestamp > va.timestamp.min()).sum())
    r["saniye_test_min_sonrasi_valid_ornegi"] = int((va.timestamp > te.timestamp.min()).sum())
    r["saniye_test_min_sonrasi_train_ornegi"] = int((tr.timestamp > te.timestamp.min()).sum())
    r["train_max_ts"] = ts2iso(tr.timestamp.max()); r["valid_min_ts"] = ts2iso(va.timestamp.min())
    r["valid_max_ts"] = ts2iso(va.timestamp.max()); r["test_min_ts"] = ts2iso(te.timestamp.min())
    r["sinir_train/valid_ayni_float32_kovasi_train_tarafi"] = int((tr.ts_f32 == va.ts_f32.min()).sum())
    r["sinir_train/valid_ayni_float32_kovasi_valid_tarafi"] = int((va.ts_f32 == va.ts_f32.min()).sum())
    r["sinir_valid/test_ayni_float32_kovasi_valid_tarafi"] = int((va.ts_f32 == te.ts_f32.min()).sum())
    r["sinir_valid/test_ayni_float32_kovasi_test_tarafi"] = int((te.ts_f32 == te.ts_f32.min()).sum())
    tr_users = set(tr.user_id)
    r["test_kullanicisi_trainde_hedefi_olmayan"] = int(len(set(te.user_id) - tr_users))
    r["test_ornegi_kullanicisi_trainde_yok"] = int((~te.user_id.isin(tr_users)).sum())
    r["valid_kullanicisi_trainde_hedefi_olmayan"] = int(len(set(va.user_id) - tr_users))
    tr_items = set(tr.item_id)
    r["test_hedef_ogesi_train_hedeflerinde_yok"] = int((~te.item_id.isin(tr_items)).sum())
    r["valid_hedef_ogesi_train_hedeflerinde_yok"] = int((~va.item_id.isin(tr_items)).sum())
    trs = set(zip(tr.user_id, tr.item_id))
    r["test_(user,item)_trainde_de_var"] = int(sum((u, i) in trs for u, i in zip(te.user_id, te.item_id)))
    r["test_ornegi_basina_kullanici_sayisi_dagilimi"] = {
        "kullanici_basina_test_ornegi_medyan": float(te.groupby("user_id").size().median()),
        "kullanici_basina_test_ornegi_maks": int(te.groupby("user_id").size().max())}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True, help="deney workspace koku")
    ap.add_argument("--force", action="store_true", help="indirmeyi tekrarla")
    ap.add_argument("--atla-seed-kontrol", action="store_true")
    a = ap.parse_args()
    cmd = " ".join(sys.argv[1:])
    sys.argv = sys.argv[:1]  # RecBole Config komut satirini (--k=v) okur; bizim argumanlarimizi gormesin
    ws = os.path.abspath(a.ws)
    data_dir = os.path.join(ws, "data")
    os.makedirs(os.path.join(data_dir, "splits"), exist_ok=True)
    tmp = os.path.join(data_dir, "_recbole_tmp")  # RecBole log/saved klasorleri buraya dussun
    os.makedirs(tmp, exist_ok=True)
    os.chdir(tmp)

    import recbole, torch  # noqa: E401
    M = {"betik": "scripts/veri_hazirla.py", "komut": f"python -I scripts/veri_hazirla.py {cmd}",
         "kosum_utc": now_utc(), "python": sys.version.split()[0], "recbole": recbole.__version__,
         "torch": torch.__version__, "pandas": pd.__version__, "numpy": np.__version__,
         "platform": sys.platform}
    print("[1/7] indirme + butunluk"); sys.stdout.flush()
    M["indirme"], atomic_dir, gl_dir = download_all(data_dir, force=a.force)

    print("[2/7] capraz dogrulama"); sys.stdout.flush()
    ratings, inter, inter_header = load_raw(gl_dir, atomic_dir)
    M["capraz_dogrulama"] = cross_check(ratings, inter, gl_dir, atomic_dir)
    M["capraz_dogrulama"]["ml1m_inter_baslik"] = inter_header

    print("[3/7] ham istatistik"); sys.stdout.flush()
    M["ham"] = raw_stats(ratings)
    M["ham_sizinti"], d_sorted = leakage_raw(ratings)
    readme = open(os.path.join(gl_dir, "README"), encoding="latin-1").read()
    start = readme.find("USAGE LICENSE"); end = readme.find("ACKNOWLEDGEMENTS")
    M["lisans_readme_alinti"] = readme[start:end].strip() if start >= 0 else None
    cit = readme.find("CITATION")
    M["atif_readme_alinti"] = readme[cit:cit + 900].strip() if cit >= 0 else None

    print("[4/7] RecBole varsayilan probu"); sys.stdout.flush()
    M["recbole_saf_varsayilan"] = recbole_defaults_probe(data_dir)

    print("[5/7] P1 LOO (RecBole varsayilan)"); sys.stdout.flush()
    cfg, pre, stats_txt, p1, sec = build_protocol(data_dir, seed=SEEDS[0])
    p1 = attach_true_ts(p1, ratings)
    M["recbole_config_P1"] = cfg_dump(cfg)
    M["recbole_create_dataset"] = pre
    M["recbole_create_dataset_str"] = stats_txt
    M["P1_LOO"] = {"eval_args": cfg["eval_args"], "sayilar": split_counts(p1), "build_saniye": round(sec, 1)}
    dref = loo_reference(d_sorted, key="ts32")
    M["P1_LOO"]["sizinti"], my_va, my_te = loo_leakage(dref, p1)
    # seed bagimsizligi
    if not a.atla_seed_kontrol:
        fps = {}
        for s in SEEDS[1:]:
            _, _, _, ps, _ = build_protocol(data_dir, seed=s)
            ps = attach_true_ts(ps, ratings)
            fps[s] = {n: fingerprint(x) for n, x in zip(("train", "valid", "test"), ps)}
        fps[SEEDS[0]] = {n: fingerprint(x) for n, x in zip(("train", "valid", "test"), p1)}
        M["P1_LOO"]["seed_bagimsizligi"] = {
            "parmak_izleri": {str(k): v for k, v in fps.items()},
            "tum_seedlerde_ayni": all(fps[s] == fps[SEEDS[0]] for s in SEEDS)}
    split_p1 = {
        "protokol": "P1_LOO", "recbole": recbole.__version__, "eval_args": cfg["eval_args"],
        "config_override": SEQ_REQUIRED, "tie_kurali": "kullanici ici float32'ye yuvarlanmis timestamp'e gore KARARLI (stable) siralama; esitlikte ml-1m.inter dosya sirasi", "timestamp_kolonu": "gercek saniye (ratings.dat)",
        "parmak_izi_sha256": {k: v["parmak_izi_sha256"] for k, v in M["P1_LOO"]["sayilar"].items()},
        "kolonlar": ["user_id", "item_id", "timestamp"],
        "valid": my_va[["user_id", "item_id", "timestamp"]].values.tolist(),
        "test": my_te[["user_id", "item_id", "timestamp"]].values.tolist(),
    }
    json.dump(split_p1, open(os.path.join(data_dir, "splits", "ml-1m_P1_LOO.json"), "w"))

    print("[6/7] P2 global zamansal RS 8:1:1 (TO, group_by none)"); sys.stdout.flush()
    p2_extra = {"eval_args": {"split": {"RS": [0.8, 0.1, 0.1]}, "order": "TO", "group_by": None, "mode": "full"}}
    cfg2, _, _, p2, sec2 = build_protocol(data_dir, extra=p2_extra, seed=SEEDS[0])
    p2 = attach_true_ts(p2, ratings)
    M["P2_global_TO_RS811"] = {"eval_args": cfg2["eval_args"], "sayilar": split_counts(p2),
                              "sizinti": global_split_leakage(p2), "build_saniye": round(sec2, 1)}
    split_p2 = {
        "protokol": "P2_global_TO_RS811", "recbole": recbole.__version__, "eval_args": cfg2["eval_args"],
        "config_override": SEQ_REQUIRED, "tie_kurali": "tum hedef ornekler float32 timestamp'e gore KARARLI siralanir; konumsal %80/%10/%10 kesim", "timestamp_kolonu": "gercek saniye (ratings.dat)",
        "parmak_izi_sha256": {k: v["parmak_izi_sha256"] for k, v in M["P2_global_TO_RS811"]["sayilar"].items()},
        "kolonlar": ["user_id", "item_id", "timestamp"],
        "valid": p2[1][["user_id", "item_id", "timestamp"]].values.tolist(),
        "test": p2[2][["user_id", "item_id", "timestamp"]].values.tolist(),
    }
    json.dump(split_p2, open(os.path.join(data_dir, "splits", "ml-1m_P2_TO_RS811.json"), "w"))

    print("[6b/7] P2b RecBole TS (bilgi)"); sys.stdout.flush()
    p2b_extra = {"eval_args": {"split": {"TS": [0.8, 0.1, 0.1]}, "order": "TO", "group_by": "user", "mode": "full"}}
    try:
        cfg3, _, _, p3, _ = build_protocol(data_dir, extra=p2b_extra, seed=SEEDS[0])
        p3 = attach_true_ts(p3, ratings)
        M["P2b_recbole_TS811"] = {"eval_args": cfg3["eval_args"], "sayilar": split_counts(p3)}
    except Exception as e:  # noqa: BLE001
        M["P2b_recbole_TS811"] = {"hata": f"{type(e).__name__}: {e}"}

    print("[6c/7] P1-5core (bilgi: literaturdeki 5-core on-isleme ile LOO)"); sys.stdout.flush()
    p1c_extra = {"user_inter_num_interval": "[5,inf)", "item_inter_num_interval": "[5,inf)"}
    cfg4, pre4, _, p4, _ = build_protocol(data_dir, extra=p1c_extra, seed=SEEDS[0])
    p4 = attach_true_ts(p4, ratings)
    M["P1_LOO_5core_bilgi"] = {"override": p1c_extra, "create_dataset": pre4, "sayilar": split_counts(p4)}

    print("[7/7] dizin listesi + json"); sys.stdout.flush()
    os.chdir(ws)
    try:
        os.rmdir(tmp)
    except OSError:
        pass
    M["data_dizini"] = dir_listing(data_dir)
    M["data_dizini_toplam_bayt"] = int(sum(x["bayt"] for x in M["data_dizini"]))
    with open(os.path.join(data_dir, "data_manifest.json"), "w") as f:
        json.dump(M, f, indent=2, ensure_ascii=False, default=str)
    print("OK ->", os.path.join(data_dir, "data_manifest.json"))


if __name__ == "__main__":
    main()
