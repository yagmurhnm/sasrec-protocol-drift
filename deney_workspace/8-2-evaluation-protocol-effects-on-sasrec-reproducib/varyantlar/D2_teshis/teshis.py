#!/usr/bin/env python3
"""D-2 TEŞHİS (kullanıcı onayı 2026-10-13 "TEŞHİS KOŞ"): H03'ün L=50→200 ters yönü için konum/maske/padding
denetimi. YALNIZ ÇIKARIM ve sentetik birim denetimi; eğitim YOK, test YOK (test_data üzerinde hiç dönülmez,
data_preparation'ın döndürdüğü test yükleyicisi oluşturulur oluşturulmaz silinir).

Ön-kayıt: varyantlar/D2_teshis/BEKLENTI.md (bu betik ilk kez çalıştırılmadan önce yazıldı). Eşikler orada
ve aşağıdaki ESIK sözlüğünde aynıdır.

Alt komutlar
  seed       : bir seed için (b) birim denetimleri [L200 ve L50 checkpoint'i] + (a) valid teşhisi [L200].
               --yalniz-birim → yalnız (b) + (b9) veri sayımı; veri kümesi kurulmaz, valid'e dokunulmaz (duman).
  birlestir  : 3 seed'in run klasörlerinden kullanıcı düzeyi tabloları okur; seed-eşli Δ, kullanıcı düzeyi
               bootstrap %95 GA, ön-kayıtlı okuma (O1–O4) ve ARIZA/İNCELE bayraklarını yazar.

(a) L200 checkpoint'i, RecBole'un kendi valid yolu (Trainer._full_sort_batch_eval, maskesiz full) ile üç
    girdi biçiminde puanlanır: kesiksiz (genişlik 200, eğitimdeki gibi), kirpik50_w200 (girdinin son 50 öğesi,
    sola hizalı, genişlik 200), kirpik50_w50 (aynı öğeler, genişlik 50). Önce kimlik: kesiksiz valid ==
    runs/H03_len200_tam_s<seed>/metrics.json (+ kova değerleri + preds_valid.csv kullanıcı sırası).
(b) Sentetik girdilerle, gerçek eğitilmiş ağırlıklar üzerinde deterministik denetimler (b1–b8) + (b9) eğitim
    öneklerinin son-sorgu konumu sayımı (ml-1m.inter'den).

Çıkış kodları: 0 tamam (teşhis bulguları JSON'da; ARIZA bulgusu çıkış kodunu değiştirmez) · 3 mühür ·
4 izin dışı pickle · 5 cihaz · 6 config farkı · 7 kullanıcı-bazlı yeniden hesap RecBole ile uyuşmuyor ·
8 girdi/geçmiş uyuşmazlığı · 9 kimlik denetimi tutmadı (ölçüm geçersiz, kırpık geçiş yapılmaz).
"""
import os
import sys

HASH_SEED = "0"
if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
    os.environ["PYTHONHASHSEED"] = HASH_SEED
    os.execv(sys.executable, [sys.executable] + sys.argv)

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

WS = Path(__file__).resolve().parents[2]
BURASI = Path(__file__).resolve().parent
SEEDLER = (42, 1234, 2020)
KIRP = 50
MUHUR = "sonuclar/muhurlu/H03_MUHUR.json"
YOL_CIHAZ = {"data_path", "checkpoint_dir", "device", "gpu_id", "local_rank", "single_spec", "show_progress"}

# Ön-kayıtlı eşikler (BEKLENTI.md ile birebir)
ESIK = {
    "sayisal_tol": 1e-5,        # b1–b4 beklenen üst sınır (kayan nokta sırası)
    "ariza_tol": 1e-4,          # b1–b4, a4 skor: bunun üstü ARIZA
    "kesin_sifir": 1e-6,        # b5 etkilenmeyen, a3 ≤50 skor farkı
    "duyarlilik_alt": 1e-3,     # b4/b5 "etkilenir" durumunda en az fark
    "sira_uyumsuz_en_cok": 10,  # a1/a4 kullanıcı sırası farkı sayısı (|Δ|≤1, top-10 dışı)
    "kova_tol": 1e-5,           # a1 kova NDCG metrics.json alt_grup ile
    "recbole_tol": 1e-4,        # kullanıcı-bazlı ortalama vs RecBole evaluate
    "init_bandi": (0.12, 0.20), # b6: N(0, 0.02^2) satırının normu 0.02*sqrt(64)=0.16
    "a5_dTU": 0.015,            # a5: Δ(kırpık − kesiksiz) ≥ bu ve GA alt > 0 → ARIZA sinyali
    "incele_dTB": (-0.015, 0.005),
    "incele_dTU_alt": -0.03,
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


def nd(r):
    return (1.0 / math.log2(r + 2)) if r < 10 else 0.0


def kova(n):  # H03 kartı / h03_egit.py ile aynı: valid öncesi TRAIN geçmiş uzunluğu (n_ham − 2)
    return "gecmis_le50" if n <= 50 else ("gecmis_51_200" if n <= 200 else "gecmis_gt200")


KOVALAR = ("tumu", "gecmis_le50", "gecmis_51_200", "gecmis_gt200", "gecmis_gt50", "gecmis_51_100", "gecmis_101_200")


def kova_uyesi(k, ad):
    return {"tumu": True, "gecmis_le50": k <= 50, "gecmis_51_200": 50 < k <= 200, "gecmis_gt200": k > 200,
            "gecmis_gt50": k > 50, "gecmis_51_100": 50 < k <= 100, "gecmis_101_200": 100 < k <= 200}[ad]


def muhur_denetle(rel):
    m = json.loads((WS / MUHUR).read_text(encoding="utf-8"))["checkpointler"]
    gercek, bek = sha256(WS / rel), (m.get(rel) or {}).get("sha256")
    return gercek, bek, gercek == bek


def ckpt_yolu(kol, seed):
    return f"ckpt/{kol}_tam_s{seed}/SASRec-best.pth"


# ---------------------------------------------------------------------------------------------------------
# (b) Birim denetimleri: gerçek ağırlıklar, sentetik girdi, veri kümesi kurulmaz
# ---------------------------------------------------------------------------------------------------------
class _Stub:
    def __init__(self, n):
        self.n = n

    def num(self, field):
        return self.n


def birim_model(cb):
    from recbole.model.sequential_recommender import SASRec
    cfg = dict(cb["config"].final_config_dict)
    cfg["device"] = torch.device("cpu")
    n_items = int(cb["state_dict"]["item_embedding.weight"].shape[0])
    m = SASRec(cfg, _Stub(n_items))
    m.load_state_dict(cb["state_dict"])
    m.eval()
    return m, cfg, n_items


def sentetik(g, n_items, uz, W):
    seq = torch.zeros(len(uz), W, dtype=torch.long)
    for i, l in enumerate(uz):
        seq[i, :l] = torch.randint(1, n_items, (l,), generator=g)
    return seq, torch.tensor(uz, dtype=torch.long)


def fwd(m, seq, ln):
    with torch.no_grad():
        return m.forward(seq, ln)


def top10(m, out):
    with torch.no_grad():
        s = out @ m.item_embedding.weight.T
        s[:, 0] = -float("inf")
        return torch.topk(s, 10, dim=1).indices


def mx(a, b):
    return float((a - b).abs().max())


def birim_denetim(cb, etiket):
    m, cfg, n_items = birim_model(cb)
    L = int(cfg["MAX_ITEM_LIST_LENGTH"])
    g = torch.Generator().manual_seed(0)
    uz = [1, 2, 7, 20, 21, 30, 49, 50] + ([51, 120, 121, 150, 199, 200] if L >= 200 else [])
    S, LN = sentetik(g, n_items, uz, L)
    T, A, D, K = ESIK["sayisal_tol"], ESIK["ariza_tol"], ESIK["duyarlilik_alt"], ESIK["kesin_sifir"]
    sonuc = {"etiket": etiket, "L": L, "n_items": n_items, "uzunluklar": uz}

    # b8 determinizm (eval, dropout kapalı)
    o1, o2 = fwd(m, S, LN), fwd(m, S, LN)
    sonuc["b8_determinizm"] = {"egitim_modu": m.training, "ayni": bool(torch.equal(o1, o2)),
                               "gecti": bool(torch.equal(o1, o2)) and not m.training}

    # b1 padding genişliğinden bağımsızlık (sağa padding: genişlik W ∈ {ℓ, 50, 64, L} ∩ [ℓ, L]) + toplu/tekil
    tek = {}
    b1 = []
    for i, l in enumerate(uz):
        base = fwd(m, S[i:i + 1], LN[i:i + 1])
        tek[l] = base
        for w in sorted({l, 50, 64, L}):
            if l <= w <= L:
                o = fwd(m, S[i:i + 1, :w], LN[i:i + 1])
                b1.append({"uzunluk": l, "genislik": w, "max_abs": mx(o, base),
                           "top10_ayni": bool(torch.equal(top10(m, o), top10(m, base)))})
    toplu = fwd(m, S, LN)
    toplu_fark = mx(toplu, torch.cat([tek[l] for l in uz]))
    b1_max = max(x["max_abs"] for x in b1)
    sonuc["b1_padding_genisligi"] = {
        "satirlar": b1, "max_abs": b1_max, "toplu_vs_tekil_max_abs": toplu_fark,
        "top10_hepsi_ayni": all(x["top10_ayni"] for x in b1),
        "beklenen": f"≤{T}", "gecti": b1_max <= A and toplu_fark <= A and all(x["top10_ayni"] for x in b1),
        "beklenen_icinde": b1_max <= T and toplu_fark <= T}

    # b2 nedensel maske: ℓ sonrası konumlara padding yerine rastgele GERÇEK öğe (uzunluk aynı) → çıktı değişmemeli
    b2 = []
    for i, l in enumerate(uz):
        if l < L:
            s2 = S[i:i + 1].clone()
            s2[0, l:] = torch.randint(1, n_items, (L - l,), generator=g)
            b2.append({"uzunluk": l, "max_abs": mx(fwd(m, s2, LN[i:i + 1]), tek[l])})
    b2_max = max(x["max_abs"] for x in b2)
    sonuc["b2_nedensel_maske"] = {"satirlar": b2, "max_abs": b2_max, "beklenen": f"≤{T}",
                                  "gecti": b2_max <= A, "beklenen_icinde": b2_max <= T}

    # b3 padding (anahtar) maskesi: (i) yapısal, (ii) işlevsel — iç sıfır + padding vektörü (item_embedding[0]) bozulur
    ls3 = [30, 120] if L >= 200 else [30, 40]
    s3, l3 = sentetik(g, n_items, ls3, L)
    s3[:, 5] = 0
    s3[:, 12] = 0
    M = m.get_attention_mask(s3)
    W3 = s3.size(1)
    kanahtar = (s3 != 0)[:, None, None, :].expand(-1, 1, W3, W3)
    ust = torch.tril(torch.ones(W3, W3, dtype=torch.bool))[None, None]
    bek_M = torch.where(kanahtar & ust, 0.0, -10000.0)
    yapisal = bool(torch.equal(M, bek_M))
    sag = S[[uz.index(30)]], LN[[uz.index(30)]]
    once_ic, once_sag = fwd(m, s3, l3), fwd(m, *sag)
    yedek = m.item_embedding.weight.data[0].clone()
    m.item_embedding.weight.data[0] += 10.0 * torch.randn(yedek.shape, generator=g)
    sonra_ic, sonra_sag = fwd(m, s3, l3), fwd(m, *sag)
    m.item_embedding.weight.data[0] = yedek
    assert torch.equal(m.item_embedding.weight.data[0], cb["state_dict"]["item_embedding.weight"][0])
    f_ic, f_sag = mx(sonra_ic, once_ic), mx(sonra_sag, once_sag)
    sonuc["b3_padding_maskesi"] = {
        "yapisal_esit": yapisal, "maske_degerleri": "0.0 izinli / -10000.0 maskeli (toplamsal)",
        "ic_sifir_konumlari": [5, 12], "uzunluklar": ls3,
        "padding_vektoru_bozulunca_max_abs_ic_sifir": f_ic, "padding_vektoru_bozulunca_max_abs_sag_padding": f_sag,
        "beklenen": f"yapısal eşit; işlevsel ≤{T}", "gecti": yapisal and f_ic <= A and f_sag <= A,
        "beklenen_icinde": yapisal and f_ic <= T and f_sag <= T}

    # b4 gather_indexes: çıktı = son katmanın (ℓ−1). konumu; ℓ−1 ile çağrı = son öğe sıfırlanmış dizinin ℓ−1 çıktısı
    yak = {}
    h = m.trm_encoder.register_forward_hook(lambda mod, i, o: yak.__setitem__("o", o))
    o = fwd(m, S, LN)
    h.remove()
    elle = yak["o"][-1][torch.arange(len(uz)), LN - 1]
    gather_esit = bool(torch.equal(o, elle))
    b4 = []
    for i, l in enumerate(uz):
        if l >= 2:
            s4 = S[i:i + 1].clone()
            s4[0, l - 1] = 0
            om1 = fwd(m, S[i:i + 1], LN[i:i + 1] - 1)
            b4.append({"uzunluk": l, "len_eksi1_vs_sonoge_sifir": mx(om1, fwd(m, s4, LN[i:i + 1] - 1)),
                       "len_eksi1_vs_len_duyarlilik": mx(om1, tek[l])})
    b4a = max(x["len_eksi1_vs_sonoge_sifir"] for x in b4)
    b4d = min(x["len_eksi1_vs_len_duyarlilik"] for x in b4)
    sonuc["b4_gather_indexes"] = {"cikti_eq_son_katman_konum_len_eksi1": gather_esit, "satirlar": b4,
                                  "max_abs_tutarlilik": b4a, "min_duyarlilik": b4d,
                                  "beklenen": f"birebir; tutarlılık ≤{T}; duyarlılık ≥{D}",
                                  "gecti": gather_esit and b4a <= A and b4d >= D,
                                  "beklenen_icinde": gather_esit and b4a <= T and b4d >= D}

    # b5 konum indekslemesi: position_ids = arange(genişlik), sola hizalı → öğe t, satır t; son sorgu satırı ℓ−1
    yak2 = {}
    h = m.position_embedding.register_forward_hook(lambda mod, i, o: yak2.__setitem__("ids", i[0].clone()))
    fwd(m, S[:, :L], LN)
    ids_L = yak2["ids"]
    fwd(m, S[:2, :7], LN[:2])
    ids_7 = yak2["ids"]
    h.remove()
    ids_ok = bool(torch.equal(ids_L, torch.arange(L).expand(len(uz), L))) and \
        bool(torch.equal(ids_7, torch.arange(7).expand(2, 7)))
    p = 120 if L >= 200 else 20
    etk = {121, 150, 199, 200} if L >= 200 else {21, 30, 49, 50}
    etk_yok = {30, 50, 120} if L >= 200 else {2, 7, 20}
    yedek = m.position_embedding.weight.data[p].clone()
    once = {l: tek[l] for l in etk | etk_yok}
    m.position_embedding.weight.data[p] += 1.0 * torch.randn(yedek.shape, generator=g)
    sonra = {l: fwd(m, S[[uz.index(l)]], LN[[uz.index(l)]]) for l in etk | etk_yok}
    m.position_embedding.weight.data[p] = yedek
    assert torch.equal(m.position_embedding.weight.data, cb["state_dict"]["position_embedding.weight"])
    b5 = {str(l): {"etkilenmeli": l in etk, "max_abs": mx(sonra[l], once[l])} for l in sorted(etk | etk_yok)}
    b5_ok = all((v["max_abs"] >= D) if v["etkilenmeli"] else (v["max_abs"] <= K) for v in b5.values())
    sonuc["b5_konum_indeksleme"] = {
        "position_ids_eq_arange_genislik": ids_ok, "bozulan_satir": p, "uzunluk_basina": b5,
        "son_sorgu_konum_satiri": {str(l): l - 1 for l in uz},
        "beklenen": f"ids=arange; satır {p} bozulunca ℓ>{p} etkilenir (≥{D}), ℓ≤{p} etkilenmez (≤{K})",
        "gecti": ids_ok and b5_ok, "beklenen_icinde": ids_ok and b5_ok}

    # b6 konum tablosu satır normları (destekleyici)
    P = cb["state_dict"]["position_embedding.weight"].float()
    nrm = P.norm(dim=1)
    cos_kom = torch.nn.functional.cosine_similarity(P[:-1], P[1:], dim=1)
    a_, b_ = ESIK["init_bandi"]
    gruplar = ({"0_49": (0, 50), "50_198": (50, 199), "199": (199, 200)} if L >= 200
               else {"0_48": (0, 49), "49": (49, 50)})
    b6 = {}
    for ad, (u, v) in gruplar.items():
        n_ = nrm[u:v]
        b6[ad] = {"n_satir": v - u, "norm_medyan": float(n_.median()), "norm_min": float(n_.min()),
                  "norm_max": float(n_.max()), "init_bandinda_oran": float(((n_ >= a_) & (n_ <= b_)).float().mean()),
                  "komsu_cos_ort": float(cos_kom[u:min(v, L - 1)].mean()) if u < L - 1 else None}
    if L >= 200:
        imza = b6["50_198"]["init_bandinda_oran"] >= 0.5 and b6["0_49"]["init_bandinda_oran"] <= 0.1
        sonuc["b6_konum_tablosu"] = {"tablo_sekli": list(P.shape), "gruplar": b6,
                                     "egitilmemis_imzasi": imza, "gecti": (list(P.shape) == [200, 64]) and not imza}
    else:
        sonuc["b6_konum_tablosu"] = {"tablo_sekli": list(P.shape), "gruplar": b6, "gecti": list(P.shape) == [50, 64]}

    # b7 gradyan akışı (eval modu: dropout kapalı → deterministik; kayıp RecBole calculate_loss, CE)
    from recbole.data.interaction import Interaction
    ITEM_SEQ, ITEM_SEQ_LEN, ITEM_ID = m.ITEM_SEQ, m.ITEM_SEQ_LEN, m.POS_ITEM_ID
    vakalar = [[30, 150], [30], [200]] if L >= 200 else [[10, 40], [10], [50]]
    b7 = []
    for vk in vakalar:
        s7, l7 = sentetik(g, n_items, vk, L)
        hedef = torch.randint(1, n_items, (len(vk),), generator=g)
        m.zero_grad(set_to_none=True)
        kayip = m.calculate_loss(Interaction({ITEM_SEQ: s7, ITEM_SEQ_LEN: l7, ITEM_ID: hedef}))
        kayip.backward()
        gr = m.position_embedding.weight.grad
        nz = (gr != 0).any(dim=1)
        bek = torch.arange(L) < max(vk)
        b7.append({"uzunluklar": vk, "sifir_olmayan_satir_sayisi": int(nz.sum()),
                   "beklenen_sifir_olmayan": int(bek.sum()), "desen_esit": bool(torch.equal(nz, bek))})
    m.zero_grad(set_to_none=True)
    sonuc["b7_gradyan_akisi"] = {"vakalar": b7, "beklenen": "satır p'ye gradyan ⇔ p < max(ℓ)",
                                 "gecti": all(x["desen_esit"] for x in b7)}
    sonuc["param_sayisi"] = sum(q.numel() for q in m.parameters())
    sonuc["gecti_hepsi"] = all(v["gecti"] for k, v in sonuc.items() if isinstance(v, dict) and "gecti" in v)
    return sonuc


def ham_gecmis():
    """user_token -> sıralı öğe token listesi (P1 bağ kuralı: float32 ts, kararlı, eşitlikte dosya sırası)."""
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", dtype={0: str, 1: str})
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    return {u: g["item_id"].tolist() for u, g in df.groupby("user_id", sort=False)}


def b9_sayim():
    """Eğitim öneklerinin son-sorgu konumu (RecBole SASRec kaybı yalnız gather(len−1)'de): konum = min(len, L) − 1."""
    ham = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", usecols=[0], dtype=str)
    n = ham.iloc[:, 0].value_counts().to_numpy()
    ntr = n - 3                                    # LOO: train önek uzunlukları 1..n−3
    out = {"train_hedef_toplam": int(ntr.sum()), "kart_degeri": 982089}
    for L in (50, 200):
        # önek uzunluğu 1..min(t, L−1) → konum uzunluk−1 (her biri bir kez); uzunluk ≥ L → konum L−1 (t−L+1 kez)
        son = np.zeros(L, dtype=np.int64)
        for t in ntr:
            t = int(t)
            son[:min(t, L - 1)] += 1
            if t >= L:
                son[L - 1] += t - L + 1
        assert int(son.sum()) == int(ntr.sum())
        out[f"L{L}"] = {"son_konum_sayisi": son.tolist(), "toplam": int(son.sum())}
    s50, s200 = np.array(out["L50"]["son_konum_sayisi"]), np.array(out["L200"]["son_konum_sayisi"])
    out["ozet"] = {"L50_konum49": int(s50[49]), "L50_konum0_48_medyan": float(np.median(s50[:49])),
                   "L200_konum49": int(s200[49]), "L200_konum0_48_medyan": float(np.median(s200[:49])),
                   "L200_konum50_198_medyan": float(np.median(s200[50:199])), "L200_konum50_198_min": int(s200[50:199].min()),
                   "L200_konum50_198_max": int(s200[50:199].max()), "L200_konum199": int(s200[199]),
                   "L200_son_konumu_ge50_oran": float(s200[50:].sum() / s200.sum())}
    return out


# ---------------------------------------------------------------------------------------------------------
# (a) Valid teşhisi
# ---------------------------------------------------------------------------------------------------------
def kirp(seq, ln, K, W):
    """Sola hizalı RecBole dizisinden son K öğe; sonuç sola hizalı, genişlik W, sağı 0."""
    B = seq.size(0)
    m_ = torch.clamp(ln, max=K)
    bas = (ln - m_).unsqueeze(1)
    j = torch.arange(K).unsqueeze(0)
    idx = torch.clamp(bas + j, max=seq.size(1) - 1)
    al = torch.gather(seq, 1, idx)
    al = torch.where(j < m_.unsqueeze(1), al, torch.zeros_like(al))
    out = torch.zeros(B, W, dtype=seq.dtype)
    out[:, :K] = al
    return out, m_


def valid_teshis(a, rd, kayit):
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.data.interaction import Interaction
    from recbole.model.sequential_recommender import SASRec
    from recbole.trainer import Trainer
    from recbole.utils import init_seed

    rel = ckpt_yolu("H03_len200", a.seed)
    cb = guvenli_yukle(WS / rel)
    run_ref = WS / f"runs/H03_len200_tam_s{a.seed}"
    cfg_dict = dict(json.loads((run_ref / "h03_ayrinti.json").read_text(encoding="utf-8"))["config_dict"])
    assert int(cfg_dict["seed"]) == a.seed and int(cfg_dict["MAX_ITEM_LIST_LENGTH"]) == 200
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    os.chdir(rd)
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    if str(config["device"]) != "cpu":
        print(f"[d2] DUR: cihaz {config['device']} ≠ cpu", flush=True)
        return 5
    eg, si = cb["config"].final_config_dict, config.final_config_dict
    cfg_fark = sorted(k for k in set(eg) | set(si) if k not in YOL_CIHAZ and jsonable(eg.get(k)) != jsonable(si.get(k)))
    kayit["a"] = {"config_farki_yol_cihaz_haric": cfg_fark}
    print(f"[d2] config farkı (yol/cihaz hariç): {cfg_fark}", flush=True)
    if cfg_fark:
        return 6
    assert config["enable_amp"] is False

    init_seed(config["seed"], config["reproducibility"])
    t0 = time.time()
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    del test_data  # TEST KİLİTLİ: test yükleyicisi üzerinde hiç dönülmez
    veri_sn = time.time() - t0
    model = SASRec(config, train_data.dataset).to("cpu")
    del train_data
    model.load_state_dict(cb["state_dict"])
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    trainer = Trainer(config, model)
    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    SEQ, SEQL = model.ITEM_SEQ, model.ITEM_SEQ_LEN
    L = int(config["MAX_ITEM_LIST_LENGTH"])

    # --- a1 kimlik (RecBole evaluate, kesiksiz) ---
    ref_m = json.loads((run_ref / "metrics.json").read_text(encoding="utf-8"))
    t1 = time.time()
    res = {k: float(v) for k, v in trainer.evaluate(valid_data, load_best_model=False, show_progress=False).items()}
    kimlik = {"recbole_valid": res, "ref_val_ndcg@10": ref_m["val_ndcg@10"], "ref_val_hit@10": ref_m["val_hit@10"],
              "ndcg_esit_4hane": round(res["ndcg@10"], 4) == ref_m["val_ndcg@10"],
              "hit_esit_4hane": round(res["hit@10"], 4) == ref_m["val_hit@10"], "sure_sn": round(time.time() - t1, 2)}
    print(f"[d2] a1 kimlik: valid NDCG@10 {res['ndcg@10']:.6f} vs metrics.json {ref_m['val_ndcg@10']}", flush=True)
    if not (kimlik["ndcg_esit_4hane"] and kimlik["hit_esit_4hane"]):
        kayit["a"]["a1_kimlik"] = kimlik
        print("[d2] DUR: kimlik denetimi tutmadı (a1)", flush=True)
        return 9

    # --- üç girdi biçimiyle kullanıcı başına sıra ---
    asil = model.full_sort_predict
    durum = {"v": "kesiksiz"}

    def sarmal(inter):
        if durum["v"] == "kesiksiz":
            return asil(inter)
        W = L if durum["v"] == "kirpik50_w200" else KIRP
        yeni_seq, yeni_len = kirp(inter[SEQ], inter[SEQL], KIRP, W)
        i2 = Interaction({k: inter[k] for k in inter.columns})
        i2[SEQ] = yeni_seq
        i2[SEQL] = yeni_len
        return asil(i2)

    model.full_sort_predict = sarmal
    gec_tok = ham_gecmis()
    gec_id = {int(dataset.token2id(uid_f, u)): np.asarray(dataset.token2id(iid_f, its), dtype=np.int64)
              for u, its in gec_tok.items()}
    VAR = ("kesiksiz", "kirpik50_w200", "kirpik50_w50")
    satir = []
    uyumsuz = []
    f_le50 = 0.0
    f_w = 0.0
    t2 = time.time()
    with torch.no_grad():
        for batch in valid_data:
            sk = {}
            for v in VAR:
                durum["v"] = v
                inter, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
                sk[v] = scores[pos_u]
            seqs, ilen, uids = inter[SEQ][pos_u], inter[SEQL][pos_u], inter[uid_f][pos_u]
            kseq, klen = kirp(seqs, ilen, KIRP, KIRP)
            sr = {}
            for v in VAR:
                h = sk[v][torch.arange(len(pos_u)), pos_i]
                sr[v] = ((sk[v] > h.unsqueeze(1)).sum(1), (sk[v] == h.unsqueeze(1)).sum(1) - 1)
            dw = (sk["kirpik50_w200"][:, 1:] - sk["kirpik50_w50"][:, 1:]).abs().max(dim=1).values
            dk = (sk["kesiksiz"][:, 1:] - sk["kirpik50_w200"][:, 1:]).abs().max(dim=1).values
            f_w = max(f_w, float(dw.max()))
            for j in range(len(pos_u)):
                u = int(uids[j])
                g_ = gec_id[u]
                k = len(g_) - 2
                il = int(ilen[j])
                tarih = g_[:k]
                ok = (g_[k] == int(pos_i[j]) and il == min(k, L) and np.array_equal(seqs[j][:il].numpy(), tarih[-L:])
                      and bool((seqs[j][il:] == 0).all()) and bool((seqs[j][:il] != 0).all())
                      and int(klen[j]) == min(k, KIRP) and np.array_equal(kseq[j][:int(klen[j])].numpy(), tarih[-KIRP:]))
                if not ok:
                    uyumsuz.append(u)
                    continue
                if k <= 50:
                    f_le50 = max(f_le50, float(dk[j]))
                rec = {"user_id": dataset.id2token(uid_f, u), "gecmis_uzunlugu": k, "kova": kova(k),
                       "girdi_kesiksiz": il, "girdi_kirpik": int(klen[j])}
                for v in VAR:
                    rec[f"sira_{v}"] = int(sr[v][0][j])
                    rec[f"esit_{v}"] = int(sr[v][1][j])
                satir.append(rec)
    gecis_sn = time.time() - t2
    if uyumsuz:
        print(f"[d2] DUR: {len(uyumsuz)} kullanıcıda girdi/geçmiş uyuşmazlığı, ilk {uyumsuz[:5]}", flush=True)
        return 8
    n_kull = int(dataset.user_num) - 1
    kb = float(np.mean([nd(r["sira_kesiksiz"]) for r in satir]))
    if len(satir) != n_kull or abs(kb - res["ndcg@10"]) > ESIK["recbole_tol"]:
        print(f"[d2] DUR: kullanıcı-bazlı yeniden hesap uyuşmuyor (n {len(satir)}, |fark| {abs(kb - res['ndcg@10']):.2e})")
        return 7

    # a1 devam: kova + preds_valid.csv kullanıcı sırası
    pv = pd.read_csv(run_ref / "preds_valid.csv", dtype={"user_id": str})
    pv = dict(zip(pv["user_id"], zip(pv["sira_0"], pv["gecmis_uzunlugu"])))
    fark = [(r["user_id"], int(pv[r["user_id"]][0]), r["sira_kesiksiz"]) for r in satir
            if int(pv[r["user_id"]][0]) != r["sira_kesiksiz"]]
    gecmis_uyumsuz = sum(1 for r in satir if int(pv[r["user_id"]][1]) != r["gecmis_uzunlugu"])
    ndcg_degisen = sum(1 for _, p_, s_ in fark if nd(p_) != nd(s_))
    kova_ref = ref_m["alt_grup"]
    kova_fark = {}
    for kv in ("gecmis_le50", "gecmis_51_200", "gecmis_gt200"):
        v_ = float(np.mean([nd(r["sira_kesiksiz"]) for r in satir if r["kova"] == kv]))
        kova_fark[kv] = {"olculen": round(v_, 6), "ref": kova_ref[f"val_ndcg@10_{kv}"],
                         "n": sum(1 for r in satir if r["kova"] == kv), "ref_n": kova_ref[f"n_{kv}"],
                         "abs_fark": abs(v_ - kova_ref[f"val_ndcg@10_{kv}"])}
    kimlik.update({
        "kullanici_bazli_ndcg@10": kb, "preds_valid_sira_farki_n": len(fark), "preds_valid_sira_farki": fark[:20],
        "preds_valid_max_abs_sira_farki": max([abs(p_ - s_) for _, p_, s_ in fark], default=0),
        "preds_valid_ndcg_degisen_kullanici": ndcg_degisen, "gecmis_uzunlugu_uyumsuz": gecmis_uyumsuz,
        "kova": kova_fark})
    kimlik["gecti"] = (kimlik["ndcg_esit_4hane"] and kimlik["hit_esit_4hane"] and ndcg_degisen == 0
                       and len(fark) <= ESIK["sira_uyumsuz_en_cok"] and kimlik["preds_valid_max_abs_sira_farki"] <= 1
                       and gecmis_uyumsuz == 0
                       and all(v["abs_fark"] <= ESIK["kova_tol"] and v["n"] == v["ref_n"] for v in kova_fark.values()))
    kayit["a"]["a1_kimlik"] = kimlik
    if not kimlik["gecti"]:
        print(f"[d2] DUR: kimlik denetimi tutmadı (a1): {json.dumps(kimlik, ensure_ascii=False)[:600]}", flush=True)
        return 9

    # a3 ≤50 kovasında kırpma işlemsiz olmalı; a4 genişlik 200 vs 50
    le = [r for r in satir if r["gecmis_uzunlugu"] <= 50]
    a3_sira = sum(1 for r in le if r["sira_kesiksiz"] != r["sira_kirpik50_w200"])
    w_fark = [r for r in satir if r["sira_kirpik50_w200"] != r["sira_kirpik50_w50"]]
    w_nd = sum(1 for r in w_fark if nd(r["sira_kirpik50_w200"]) != nd(r["sira_kirpik50_w50"]))
    w_max = max([abs(r["sira_kirpik50_w200"] - r["sira_kirpik50_w50"]) for r in w_fark], default=0)
    kayit["a"]["a3_le50_islemsiz"] = {"n": len(le), "sira_farkli_kullanici": a3_sira, "max_abs_skor_farki": f_le50,
                                      "beklenen": f"0 kullanıcı, skor farkı ≤{ESIK['kesin_sifir']}",
                                      "ariza": a3_sira > 0 or f_le50 > ESIK["kesin_sifir"]}
    kayit["a"]["a4_genislik_200_vs_50"] = {"sira_farkli_kullanici": len(w_fark), "ndcg_degisen": w_nd,
                                           "max_abs_sira_farki": w_max, "max_abs_skor_farki": f_w,
                                           "beklenen": f"0 NDCG değişimi; ≤{ESIK['sira_uyumsuz_en_cok']} ±1 sıra; skor ≤{ESIK['ariza_tol']}",
                                           "ariza": w_nd > 0 or len(w_fark) > ESIK["sira_uyumsuz_en_cok"] or w_max > 1
                                           or f_w > ESIK["ariza_tol"]}

    # özet: kol başına kova NDCG/HR (L50 = runs/baseline_L50_tam_s<seed>/preds_valid.csv)
    pl = pd.read_csv(WS / f"runs/baseline_L50_tam_s{a.seed}/preds_valid.csv", dtype={"user_id": str})
    pl = dict(zip(pl["user_id"], pl["sira_0"]))
    for r in satir:
        r["sira_L50"] = int(pl[r["user_id"]])
    ozet = {}
    for kol, ana in (("kesiksiz", "sira_kesiksiz"), ("kirpik50", "sira_kirpik50_w200"), ("L50", "sira_L50")):
        for kv in KOVALAR:
            sel = [r[ana] for r in satir if kova_uyesi(r["gecmis_uzunlugu"], kv)]
            ozet[f"{kol}_ndcg@10_{kv}"] = round(float(np.mean([nd(x) for x in sel])), 6)
            ozet[f"{kol}_hit@10_{kv}"] = round(float(np.mean([x < 10 for x in sel])), 6)
            ozet[f"n_{kv}"] = len(sel)
    for kv in KOVALAR:
        ozet[f"dTU_ndcg@10_{kv}"] = round(ozet[f"kirpik50_ndcg@10_{kv}"] - ozet[f"kesiksiz_ndcg@10_{kv}"], 6)
        ozet[f"dTB_ndcg@10_{kv}"] = round(ozet[f"kirpik50_ndcg@10_{kv}"] - ozet[f"L50_ndcg@10_{kv}"], 6)
        ozet[f"dUB_ndcg@10_{kv}"] = round(ozet[f"kesiksiz_ndcg@10_{kv}"] - ozet[f"L50_ndcg@10_{kv}"], 6)
    kayit["a"]["ozet"] = ozet
    kayit["a"]["sure"] = {"veri_sn": round(veri_sn, 1), "uc_gecis_sn": round(gecis_sn, 1)}
    with open(rd / "teshis_kullanici.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satir[0]))
        w.writeheader()
        w.writerows(satir)
    kayit["a"]["ckpt_epoch"] = int(cb["epoch"])
    return 0


def cmd_seed(a):
    t_bas = time.time()
    if a.threads:
        torch.set_num_threads(a.threads)
    rd = Path(a.out).resolve().parent
    rd.mkdir(parents=True, exist_ok=True)
    kayit = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": a.seed,
             "mod": "yalniz_birim (duman)" if a.yalniz_birim else "tam (birim + valid)", "esikler": ESIK,
             "onkayit": {"dosya": "varyantlar/D2_teshis/BEKLENTI.md",
                         "sha256": sha256(BURASI / "BEKLENTI.md") if (BURASI / "BEKLENTI.md").exists() else None},
             "betik_sha256": sha256(Path(__file__).resolve()), "muhur": {}, "birim": {}}
    for kol in ("H03_len200", "baseline_L50"):
        rel = ckpt_yolu(kol, a.seed)
        gercek, bek, ok = muhur_denetle(rel)
        kayit["muhur"][rel] = {"sha256": gercek, "muhur": bek, "esit": ok}
        print(f"[d2] mühür {rel}: {ok}", flush=True)
        if not ok:
            return 3
    try:
        cbs = {kol: guvenli_yukle(WS / ckpt_yolu(kol, a.seed)) for kol in ("H03_len200", "baseline_L50")}
    except pickle.UnpicklingError as e:
        print(f"[d2] DUR: {e}; reddedilen {REDDEDILEN}", flush=True)
        return 4
    for kol, cb in cbs.items():
        t0 = time.time()
        kayit["birim"][kol] = birim_denetim(cb, kol)
        kayit["birim"][kol]["sure_sn"] = round(time.time() - t0, 2)
        print(f"[d2] birim {kol}: gecti_hepsi={kayit['birim'][kol]['gecti_hepsi']} "
              f"({ {k: v['gecti'] for k, v in kayit['birim'][kol].items() if isinstance(v, dict) and 'gecti' in v} })",
              flush=True)
    kayit["b9_son_konum_sayimi"] = b9_sayim()
    print(f"[d2] b9: {kayit['b9_son_konum_sayimi']['ozet']}", flush=True)
    rc = 0
    if not a.yalniz_birim:
        rc = valid_teshis(a, rd, kayit)
    kayit["rc"] = rc
    kayit["ortam"] = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                      "platform": platform.platform(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                      "deterministic": torch.are_deterministic_algorithms_enabled(),
                      "torch_threads": torch.get_num_threads()}
    kayit["toplam_sn"] = round(time.time() - t_bas, 1)
    json_yol = rd / ("teshis_birim_duman.json" if a.yalniz_birim else "teshis.json")
    json_yol.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    if a.yalniz_birim or rc != 0:
        return rc
    oz = kayit["a"]["ozet"]
    metrics = {f"teshis_{k}": v for k, v in oz.items() if not k.startswith("n_")}
    metrics.update({
        "teshis_kimlik_gecti": int(kayit["a"]["a1_kimlik"]["gecti"]),
        "teshis_a3_ariza": int(kayit["a"]["a3_le50_islemsiz"]["ariza"]),
        "teshis_a4_ariza": int(kayit["a"]["a4_genislik_200_vs_50"]["ariza"]),
        "teshis_birim_L200_gecti": int(kayit["birim"]["H03_len200"]["gecti_hepsi"]),
        "teshis_birim_L50_gecti": int(kayit["birim"]["baseline_L50"]["gecti_hepsi"]),
        "egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
        "cihaz": f"cpu ({platform.machine()}) — yalnız çıkarım (D2 teşhis); eğitim: Colab A100 (H03 tam aşama)",
        "param_sayisi": kayit["birim"]["H03_len200"]["param_sayisi"], "MAX_ITEM_LIST_LENGTH": 200, "kirpma_K": KIRP,
        "degerlendirme_sure_sn": kayit["a"]["sure"]["uc_gecis_sn"], "en_iyi_epoch": kayit["a"]["ckpt_epoch"],
        "alt_grup": {k: v for k, v in oz.items() if k.startswith("n_")},
    })
    Path(a.out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[d2] seed {a.seed}: kesiksiz {oz['kesiksiz_ndcg@10_tumu']:.4f} kırpık50 {oz['kirpik50_ndcg@10_tumu']:.4f} "
          f"L50 {oz['L50_ndcg@10_tumu']:.4f} | >50: dTU {oz['dTU_ndcg@10_gecmis_gt50']:+.4f} dTB {oz['dTB_ndcg@10_gecmis_gt50']:+.4f}",
          flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------
# birleştir
# ---------------------------------------------------------------------------------------------------------
def boot_ga(d, B=10000, rng_seed=20261013, parca=500):
    rng = np.random.default_rng(rng_seed)
    n = len(d)
    ort = []
    for i in range(0, B, parca):
        idx = rng.integers(0, n, size=(min(parca, B - i), n))
        ort.append(d[idx].mean(1))
    ort = np.concatenate(ort)
    return [float(np.percentile(ort, 2.5)), float(np.percentile(ort, 97.5))]


def cmd_birlestir(a):
    tablolar, tjs = {}, {}
    for s in SEEDLER:
        rd = WS / "runs" / f"D2_teshis_s{s}"
        done = json.loads((rd / ".done").read_text(encoding="utf-8"))
        assert done["rc"] == 0 and done.get("metrics_var"), (s, done.get("rc"))
        tablolar[s] = pd.read_csv(rd / "teshis_kullanici.csv", dtype={"user_id": str}).set_index("user_id")
        tjs[s] = json.loads((rd / "teshis.json").read_text(encoding="utf-8"))
    kull = tablolar[SEEDLER[0]].index
    for s in SEEDLER:
        assert set(tablolar[s].index) == set(kull)
    ndf = np.vectorize(nd)
    gec = tablolar[SEEDLER[0]].loc[kull, "gecmis_uzunlugu"].to_numpy()
    kol_sira = {"U": "sira_kesiksiz", "T": "sira_kirpik50_w200", "B": "sira_L50"}
    N = {k: np.stack([ndf(tablolar[s].loc[kull, c].to_numpy()) for s in SEEDLER]) for k, c in kol_sira.items()}
    H = {k: np.stack([(tablolar[s].loc[kull, c].to_numpy() < 10).astype(float) for s in SEEDLER])
         for k, c in kol_sira.items()}
    sonuc = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seedler": list(SEEDLER),
             "kollar": {"U": "L200 kesiksiz", "T": "L200 girdi son 50'ye kırpık (genişlik 200)",
                        "B": "baseline_L50 A100 (preds_valid.csv)"},
             "bootstrap": {"B": 10000, "rng": 20261013, "yontem": "kullanıcı metriği 3 seed üzerinden ortalanır, "
                           "kova içinde yüzdelik bootstrap; seed varyansı GA'ya girmez"},
             "kova": {}, "esikler": ESIK}
    for kv in KOVALAR:
        msk = np.array([kova_uyesi(int(k), kv) for k in gec])
        d = {"n": int(msk.sum())}
        for kol in "UTB":
            per = N[kol][:, msk].mean(1)
            d[f"{kol}_ndcg@10_seed"] = [round(float(x), 6) for x in per]
            d[f"{kol}_ndcg@10_ort"] = round(float(per.mean()), 6)
            d[f"{kol}_ndcg@10_std"] = round(float(per.std(ddof=1)), 6)
            d[f"{kol}_hit@10_ort"] = round(float(H[kol][:, msk].mean()), 6)
        for ad, (x, y) in {"dTU": ("T", "U"), "dTB": ("T", "B"), "dUB": ("U", "B")}.items():
            per = (N[x][:, msk] - N[y][:, msk]).mean(1)
            kd = (N[x][:, msk] - N[y][:, msk]).mean(0)
            d[f"{ad}_seed"] = [round(float(v), 6) for v in per]
            d[f"{ad}_ort"] = round(float(per.mean()), 6)
            d[f"{ad}_std"] = round(float(per.std(ddof=1)), 6)
            d[f"{ad}_GA95"] = [round(v, 6) for v in boot_ga(kd)]
            d[f"{ad}_hit@10_ort"] = round(float((H[x][:, msk] - H[y][:, msk]).mean()), 6)
        sonuc["kova"][kv] = d
    # ön-kayıtlı okuma (birincil kova: gecmis_gt50)
    g50 = sonuc["kova"]["gecmis_gt50"]
    tu_lo, tu_hi = g50["dTU_GA95"]
    tb_lo, tb_hi = g50["dTB_GA95"]
    if tb_hi < 0 and tu_lo <= 0:
        okuma = "O1 ağırlık kaynaklı: aynı girdide L200 < L50; kırpma L200'ü düzeltmiyor"
    elif tu_lo > 0 and tb_lo <= 0 <= tb_hi:
        okuma = "O2 girdi kaynaklı: kırpma L200'ü L50 düzeyine getiriyor; >50 öğe vermek zarar"
    elif tu_lo > 0 and tb_hi < 0:
        okuma = "O3 karışık: kırpma kısmen düzeltiyor, aynı girdide de açık kalıyor"
    else:
        okuma = "O4 belirsiz: ön-kayıtlı desenlerin hiçbiri"
    a5 = {kv: (sonuc["kova"][kv]["dTU_ort"] >= ESIK["a5_dTU"] and sonuc["kova"][kv]["dTU_GA95"][0] > 0)
          for kv in ("gecmis_51_200", "gecmis_gt200")}
    incele = {kv: {"dTB_aralik_disi": not (ESIK["incele_dTB"][0] <= sonuc["kova"][kv]["dTB_ort"] <= ESIK["incele_dTB"][1]),
                   "dTU_cok_dusuk": sonuc["kova"][kv]["dTU_ort"] <= ESIK["incele_dTU_alt"]}
              for kv in ("gecmis_51_200", "gecmis_gt200", "gecmis_gt50")}
    det = {s: {"a1_kimlik": tjs[s]["a"]["a1_kimlik"]["gecti"], "a3_ariza": tjs[s]["a"]["a3_le50_islemsiz"]["ariza"],
               "a4_ariza": tjs[s]["a"]["a4_genislik_200_vs_50"]["ariza"],
               "birim_L200": {k: v["gecti"] for k, v in tjs[s]["birim"]["H03_len200"].items()
                              if isinstance(v, dict) and "gecti" in v},
               "birim_L50": {k: v["gecti"] for k, v in tjs[s]["birim"]["baseline_L50"].items()
                             if isinstance(v, dict) and "gecti" in v}} for s in SEEDLER}
    # BEKLENTI §3: b6 yalnız destekleyici → karar girdisine girmez, ayrı raporlanır
    ariza_birim = any(not all(v for k, v in det[s][kol].items() if not k.startswith("b6"))
                      for s in SEEDLER for kol in ("birim_L200", "birim_L50"))
    b6_imza = any(not det[s][kol].get("b6_konum_tablosu", True) for s in SEEDLER for kol in ("birim_L200", "birim_L50"))
    ariza_a = any(det[s]["a3_ariza"] or det[s]["a4_ariza"] or not det[s]["a1_kimlik"] for s in SEEDLER) or any(a5.values())
    sonuc["deterministik"] = det
    sonuc["okuma_gecmis_gt50"] = okuma
    sonuc["a5_ariza_sinyali"] = a5
    sonuc["incele"] = incele
    sonuc["karar_girdisi"] = {
        "konum_padding_yolu_ARIZA": bool(ariza_birim or ariza_a),
        "gerekce": {"birim_b1_b5_b7_b8": ariza_birim, "a1_a3_a4_a5": ariza_a},
        "destekleyici_b6_egitilmemis_imza_ya_da_bicim": b6_imza,
        "not": "Nihai yorum deney-tahlilci'nindir; bu alan yalnız ön-kayıtlı kuralların mekanik çıktısıdır."}
    out = WS / a.out
    out.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    for kv in ("tumu", "gecmis_le50", "gecmis_51_200", "gecmis_gt200", "gecmis_gt50"):
        d = sonuc["kova"][kv]
        print(f"[d2] {kv:15s} n={d['n']:5d} U {d['U_ndcg@10_ort']:.4f} T {d['T_ndcg@10_ort']:.4f} B {d['B_ndcg@10_ort']:.4f} | "
              f"T−U {d['dTU_ort']:+.4f} {d['dTU_GA95']} | T−B {d['dTB_ort']:+.4f} {d['dTB_GA95']}")
    print(f"[d2] okuma: {okuma} | ARIZA: {sonuc['karar_girdisi']['konum_padding_yolu_ARIZA']} → {out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    s = alt.add_parser("seed")
    s.add_argument("--seed", type=int, required=True, choices=SEEDLER)
    s.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json (yalniz-birim'de yalnız klasör için)")
    s.add_argument("--yalniz-birim", action="store_true", help="duman: yalnız (b)+(b9); valid'e dokunulmaz")
    s.add_argument("--threads", type=int, default=None)
    b = alt.add_parser("birlestir")
    b.add_argument("--out", default="sonuclar/D2_teshis.json")
    a = ap.parse_args()
    return cmd_seed(a) if a.komut == "seed" else cmd_birlestir(a)


if __name__ == "__main__":
    sys.exit(main())
