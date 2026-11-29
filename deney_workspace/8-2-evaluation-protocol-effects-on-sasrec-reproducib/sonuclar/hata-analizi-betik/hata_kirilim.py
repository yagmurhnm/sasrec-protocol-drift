#!/usr/bin/env python3
"""K3.5 hata analizi — SASRec (RecBole 1.2.1, P1 LOO, VALID) kullanıcı düzeyi kırılımları.

Eğitim YOK, test YOK. Girdiler (salt okunur):
  runs/baseline_ithal_s{42,1234,2020}/preds_valid.csv          ebeveyn (T4, L=50), full maskesiz
  runs/h01a3_{uni100,pop100}_s*/preds_valid.csv                H01 örneklenmiş kollar (aynı ağırlıklar)
  runs/{baseline_L50,H03_len200}_tam_s*/preds_valid.csv        H03 (A100, L=50 / L=200)
  sonuclar/hata-analizi-betik/cikti/maskeli_<run>.csv          maskeli_yeniden_puanla.py çıktısı
  data/ml-1m/ml-1m.inter                                        popülerlik / zaman / geçmiş (son 2 öğe atılır)
Çıktılar (sonuclar/):
  hata-analizi-kirilim.csv    eksen × kova × kol: n, NDCG@10 / HR@10 seed başına, ort ± std, kullanıcı-bootstrap %95 GA
  hata-analizi-fark.csv       eksen × kova × karşılaştırma: eşli kullanıcı farkı, seed başına, GA
  hata-analizi-kararlilik.csv seed'ler arası kullanıcı düzeyi kararlılık
  hata-analizi-kullanici.csv  kullanıcı başına öznitelikler + seed-ortalaması metrikler (K5'te önce/sonra için)
  hata-analizi-betik/cikti/ozet.json  rapordaki tekil sayılar
Kullanım: python3 -I sonuclar/hata-analizi-betik/hata_kirilim.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SON = WS / "sonuclar"
CIK = Path(__file__).resolve().parent / "cikti"
SEEDS = (42, 1234, 2020)
B = 5000
RNG = np.random.default_rng(20261012)


def ndcg(r):
    r = np.asarray(r)
    return np.where(r < 10, 1.0 / np.log2(r + 2.0), 0.0)


# ------------------------------------------------------------------ veri: geçmiş, popülerlik, zaman
def veri():
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t")
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    df["konum"] = df.groupby("user_id").cumcount()
    df["n"] = df.groupby("user_id")["item_id"].transform("size")
    tr = df[df["konum"] < df["n"] - 2]                      # eğitim
    va = df[df["konum"] == df["n"] - 2].set_index("user_id")  # valid (test = konum n-1, KULLANILMAZ)
    pop = tr["item_id"].value_counts()
    gecmis = tr.groupby("user_id")["item_id"].apply(set)
    son_ts = tr.groupby("user_id")["timestamp"].max()
    ilk_ts = tr.groupby("user_id")["timestamp"].min()
    # valid ile aynı saniyeyi paylaşan eğitim etkileşimi sayısı (bağ kuralına bağımlı hedef)
    tr_v = tr.merge(va[["timestamp"]].rename(columns={"timestamp": "vts"}), left_on="user_id", right_index=True)
    ayni_sn = (tr_v["timestamp"] == tr_v["vts"]).groupby(tr_v["user_id"]).sum()
    # RecBole sıralaması float32 timestamp'le (~64 sn çözünürlük): valid ile aynı float32 değerini paylaşan eğitim
    # etkileşimi -> sıra dosya düzeniyle belirleniyor; ham ts'si valid'den SONRA olan eğitim öğesi (ters sıra)
    tr_v = tr_v.merge(va[["ts32"]].rename(columns={"ts32": "vts32"}), left_on="user_id", right_index=True)
    ayni32 = (tr_v["ts32"] == tr_v["vts32"]).groupby(tr_v["user_id"]).sum()
    ters = (tr_v["timestamp"] > tr_v["vts"]).groupby(tr_v["user_id"]).sum()
    return tr, va, pop, gecmis, son_ts, ilk_ts, ayni_sn, ayni32, ters


def kademe_esik(pop):
    """Öğe sayısına göre: head = en popüler %20 öğe, torso = sonraki %30, tail = kalan %50 (train sayımı)."""
    s = pop.sort_values(ascending=False)
    n = len(s)
    head = set(s.index[: int(round(0.2 * n))]); torso = set(s.index[int(round(0.2 * n)): int(round(0.5 * n))])
    return head, torso, s


def kademe(i, head, torso):
    return "head" if i in head else ("torso" if i in torso else "tail")


# ------------------------------------------------------------------ preds
def oku(run):
    return pd.read_csv(WS / "runs" / run / "preds_valid.csv").set_index("user_id").sort_index()


def oku_m(run):
    return pd.read_csv(CIK / f"maskeli_{run}.csv").set_index("user_id").sort_index()


def boot_ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    tr, va, pop, gecmis, son_ts, ilk_ts, ayni_sn, ayni32, ters = veri()
    head, torso, pop_sirali = kademe_esik(pop)

    # ---- kollar: per-seed per-user sıra matrisi
    kollar = {
        "full_maskesiz": {s: oku(f"baseline_ithal_s{s}") for s in SEEDS},
        "uni100": {s: oku(f"h01a3_uni100_s{s}") for s in SEEDS},
        "pop100": {s: oku(f"h01a3_pop100_s{s}") for s in SEEDS},
        "L50_A100": {s: oku(f"baseline_L50_tam_s{s}") for s in SEEDS},
        "L200_A100": {s: oku(f"H03_len200_tam_s{s}") for s in SEEDS},
    }
    users = kollar["full_maskesiz"][42].index
    for k, d in kollar.items():
        for s in SEEDS:
            assert (d[s].index == users).all(), (k, s)
            assert (d[s]["hedef_item_id"].values == kollar["full_maskesiz"][42]["hedef_item_id"].values).all(), (k, s)
    mask = {"full_maskeli": {s: oku_m(f"baseline_ithal_s{s}") for s in SEEDS},
            "L50_A100_maskeli": {s: oku_m(f"baseline_L50_tam_s{s}") for s in SEEDS},
            "L200_A100_maskeli": {s: oku_m(f"H03_len200_tam_s{s}") for s in SEEDS}}
    for s in SEEDS:  # maskesiz sıra preds ile aynı olmalı (betik zaten denetledi; burada tekrar)
        assert (mask["full_maskeli"][s]["sira_preds"].values == kollar["full_maskesiz"][s]["sira_0"].values).all()
        assert (mask["L50_A100_maskeli"][s]["sira_preds"].values == kollar["L50_A100"][s]["sira_0"].values).all()
        assert (mask["L200_A100_maskeli"][s]["sira_preds"].values == kollar["L200_A100"][s]["sira_0"].values).all()

    sira = {k: {s: d[s]["sira_0"].values for s in SEEDS} for k, d in kollar.items()}
    sira["full_maskeli"] = {s: mask["full_maskeli"][s]["sira_maskeli"].values for s in SEEDS}
    sira["L50_A100_maskeli"] = {s: mask["L50_A100_maskeli"][s]["sira_maskeli"].values for s in SEEDS}
    sira["L200_A100_maskeli"] = {s: mask["L200_A100_maskeli"][s]["sira_maskeli"].values for s in SEEDS}

    # ---- kullanıcı öznitelikleri
    b42 = kollar["full_maskesiz"][42]
    U = pd.DataFrame(index=users)
    U["hedef"] = b42["hedef_item_id"].values
    assert (va.loc[users, "item_id"].values == U["hedef"].values).all(), "valid hedef yeniden kurulumu uyuşmuyor"
    U["gecmis_uzunlugu"] = b42["gecmis_uzunlugu"].values
    assert (tr.groupby("user_id").size().loc[users].values == U["gecmis_uzunlugu"].values).all()
    U["hedef_train_pop"] = pop.reindex(U["hedef"]).fillna(0).astype(int).values
    h01pop = kollar["uni100"][42]["hedef_train_pop"].values
    U["_pop_h01_uyum"] = (U["hedef_train_pop"].values == h01pop)
    U["hedef_kademe"] = [kademe(i, head, torso) for i in U["hedef"]]
    U["hedef_gecmiste"] = [int(h in gecmis[u]) for u, h in zip(users, U["hedef"])]
    U["valid_ts"] = va.loc[users, "timestamp"].values
    U["son_egitim_ts"] = son_ts.loc[users].values
    U["ilk_egitim_ts"] = ilk_ts.loc[users].values
    U["bosluk_sn"] = U["valid_ts"] - U["son_egitim_ts"]
    U["etkin_gun"] = (U["valid_ts"] - U["ilk_egitim_ts"]) / 86400.0
    U["ayni_saniye_egitim"] = ayni_sn.reindex(users).fillna(0).astype(int).values
    U["ayni_f32_egitim"] = ayni32.reindex(users).fillna(0).astype(int).values
    U["ters_sirali_egitim"] = ters.reindex(users).fillna(0).astype(int).values

    # top-10 öznitelikleri (her seed): geçmiş öğesi sayısı, head payı
    def top10_ozellik(kol, s):
        d = kollar[kol][s]
        g, hd = [], []
        for u, t in zip(d.index, d["top10_item_id"].values):
            it = [int(x) for x in t.split()]
            g.append(sum(1 for x in it if x in gecmis[u]))
            hd.append(sum(1 for x in it if x in head))
        return np.array(g), np.array(hd)
    gt, ht = {}, {}
    for s in SEEDS:
        gt[s], ht[s] = top10_ozellik("full_maskesiz", s)
        assert (gt[s] == mask["full_maskeli"][s]["gecmis_top10"].values).all()
        assert (mask["full_maskeli"][s]["hedef_gecmiste"].values == 0).all()
    U["gecmis_top10_ort"] = np.mean([gt[s] for s in SEEDS], 0)
    U["head_top10_ort"] = np.mean([ht[s] for s in SEEDS], 0)

    # ---- kovalar
    def kv_uzunluk(L):
        return np.select([L <= 50, L <= 100, L <= 200, L <= 400], ["a_<=50", "b_51-100", "c_101-200", "d_201-400"], "e_401+")
    U["k_uzunluk"] = kv_uzunluk(U["gecmis_uzunlugu"].values)
    U["k_uzunluk3"] = np.select([U.gecmis_uzunlugu <= 50, U.gecmis_uzunlugu <= 200], ["a_<=50", "b_51-200"], "c_>200")
    U["k_kademe"] = U["hedef_kademe"].map({"head": "a_head", "torso": "b_torso", "tail": "c_tail"})
    qs = np.quantile(U["hedef_train_pop"], [0.2, 0.4, 0.6, 0.8])
    U["k_hedefpop_q"] = ["q%d" % (int(np.searchsorted(qs, p, side="right")) + 1) for p in U["hedef_train_pop"]]
    vt = pd.to_datetime(U["valid_ts"], unit="s")
    U["k_zaman"] = np.select([vt < "2000-07-01", vt < "2000-10-01", vt < "2001-01-01", vt < "2002-01-01"],
                             ["a_2000Q2", "b_2000Q3", "c_2000Q4", "d_2001"], "e_2002-03")
    bs = U["bosluk_sn"].values
    U["k_bosluk"] = np.select([bs == 0, bs <= 60, bs <= 3600, bs <= 86400, bs <= 30 * 86400],
                              ["a_0sn(ayni-saniye)", "b_1-60sn", "c_1dk-1sa", "d_1sa-1gun", "e_1-30gun"], "f_>30gun")
    ed = U["etkin_gun"].values
    U["k_etkin"] = np.select([ed < 1, ed < 30, ed < 365], ["a_<1gun", "b_1-30gun", "c_30-365gun"], "d_>=365gun")
    g = U["gecmis_top10_ort"].values
    U["k_gecmis_top10"] = np.select([g < 1, g < 3, g < 5], ["a_[0,1)", "b_[1,3)", "c_[3,5)"], "d_>=5")
    a32 = U["ayni_f32_egitim"].values
    U["k_bag_f32"] = np.select([a32 == 0, a32 <= 2, a32 <= 9], ["a_bag_yok", "b_1-2", "c_3-9"], "d_>=10")
    U["k_ters_sira"] = np.where(U["ters_sirali_egitim"].values >= 1, "b_var(gecmiste_valid'den_sonraki_oge)", "a_yok")
    U["k_tum"] = "tum"

    eksenler = ["k_tum", "k_uzunluk", "k_uzunluk3", "k_kademe", "k_hedefpop_q", "k_zaman", "k_bosluk", "k_etkin",
                "k_gecmis_top10", "k_bag_f32", "k_ters_sira"]

    # ---- kırılım tablosu
    rows = []
    kol_list = ["full_maskesiz", "full_maskeli", "uni100", "pop100", "L50_A100", "L200_A100", "L50_A100_maskeli",
                "L200_A100_maskeli"]
    for e in eksenler:
        for kv, idx in U.groupby(e).indices.items():
            for kol in kol_list:
                for met in ("ndcg@10", "hr@10"):
                    per = [(ndcg(sira[kol][s][idx]) if met == "ndcg@10" else (sira[kol][s][idx] < 10).astype(float))
                           for s in SEEDS]
                    sm = [float(p.mean()) for p in per]
                    lo, hi = boot_ci(np.mean(per, 0))
                    rows.append({"eksen": e, "kova": kv, "n": len(idx), "kol": kol, "metrik": met,
                                 "s42": sm[0], "s1234": sm[1], "s2020": sm[2], "ort": float(np.mean(sm)),
                                 "std": float(np.std(sm, ddof=1)), "ga95_alt": lo, "ga95_ust": hi})
    K = pd.DataFrame(rows)
    K.to_csv(SON / "hata-analizi-kirilim.csv", index=False, float_format="%.6f")

    # ---- eşli farklar
    kars = [("full_maskeli", "full_maskesiz"), ("uni100", "full_maskesiz"), ("pop100", "full_maskesiz"),
            ("L200_A100", "L50_A100"), ("L200_A100_maskeli", "L50_A100_maskeli")]
    rows = []
    for e in eksenler:
        for kv, idx in U.groupby(e).indices.items():
            for a, b in kars:
                for met in ("ndcg@10", "hr@10"):
                    f = (lambda r: ndcg(r)) if met == "ndcg@10" else (lambda r: (r < 10).astype(float))
                    per = [f(sira[a][s][idx]) - f(sira[b][s][idx]) for s in SEEDS]
                    sm = [float(p.mean()) for p in per]
                    base = float(np.mean([f(sira[b][s][idx]).mean() for s in SEEDS]))
                    lo, hi = boot_ci(np.mean(per, 0))
                    rows.append({"eksen": e, "kova": kv, "n": len(idx), "karsilastirma": f"{a} - {b}", "metrik": met,
                                 "s42": sm[0], "s1234": sm[1], "s2020": sm[2], "fark_ort": float(np.mean(sm)),
                                 "std": float(np.std(sm, ddof=1)), "ga95_alt": lo, "ga95_ust": hi,
                                 "oran": (float(np.mean(sm)) + base) / base if base > 0 else np.nan})
    F = pd.DataFrame(rows)
    F.to_csv(SON / "hata-analizi-fark.csv", index=False, float_format="%.6f")

    # ---- seed kararlılığı
    rows = []
    oz = {}
    for kol in ("full_maskesiz", "L50_A100", "L200_A100"):
        R = np.stack([sira[kol][s] for s in SEEDS])          # 3 × n
        H = (R < 10).astype(int); N = ndcg(R)
        hs = H.sum(0)
        for e in ("k_tum", "k_uzunluk3", "k_kademe"):
            for kv, idx in U.groupby(e).indices.items():
                hh = hs[idx]
                rows.append({"kol": kol, "eksen": e, "kova": kv, "n": len(idx),
                             "hit_3/3": float((hh == 3).mean()), "hit_2/3": float((hh == 2).mean()),
                             "hit_1/3": float((hh == 1).mean()), "hit_0/3": float((hh == 0).mean()),
                             "hit_kararsiz_orani": float(((hh > 0) & (hh < 3)).mean()),
                             "ndcg_kullanici_std_ort": float(N[:, idx].std(0, ddof=1).mean()),
                             "log_sira_std_medyan": float(np.median(np.log2(R[:, idx] + 1).std(0, ddof=1)))})
        # seed çiftleri arası Spearman (kullanıcı sırası)
        sp = {}
        for i in range(3):
            for j in range(i + 1, 3):
                sp[f"{SEEDS[i]}-{SEEDS[j]}"] = float(pd.Series(R[i]).rank().corr(pd.Series(R[j]).rank()))
        # seed çiftleri arası hit çevirme oranı
        flip = {f"{SEEDS[i]}-{SEEDS[j]}": float((H[i] != H[j]).mean()) for i in range(3) for j in range(i + 1, 3)}
        oz[f"kararlilik_{kol}"] = {"spearman_sira": sp, "hit_cevirme": flip,
                                   "hit_3/3": float((hs == 3).mean()), "hit_0/3": float((hs == 0).mean()),
                                   "hit_kararsiz": float(((hs > 0) & (hs < 3)).mean())}
    # model (L50→L200, aynı seed) çevirmesi vs seed çevirmesi
    H50 = np.stack([(sira["L50_A100"][s] < 10) for s in SEEDS]); H200 = np.stack([(sira["L200_A100"][s] < 10) for s in SEEDS])
    oz["model_cevirme_L50_L200_ayni_seed"] = {str(s): float((H50[i] != H200[i]).mean()) for i, s in enumerate(SEEDS)}
    oz["model_net_hit_L200_eksi_L50"] = {str(s): int(H200[i].sum() - H50[i].sum()) for i, s in enumerate(SEEDS)}
    pd.DataFrame(rows).to_csv(SON / "hata-analizi-kararlilik.csv", index=False, float_format="%.6f")

    # ---- tekil özetler
    allR = {s: sira["full_maskesiz"][s] for s in SEEDS}
    oz["n_kullanici"] = int(len(U))
    oz["pop_h01_ile_ayni_orani"] = float(U["_pop_h01_uyum"].mean())
    oz["kademe_esik"] = {"oge_sayisi_train": int(len(pop_sirali)), "katalog_item_num_haric_pad": 3706,
                         "head_oge": len(head), "torso_oge": len(torso),
                         "tail_oge": int(len(pop_sirali) - len(head) - len(torso)),
                         "head_min_pop": int(pop_sirali.iloc[len(head) - 1]),
                         "torso_min_pop": int(pop_sirali.iloc[len(head) + len(torso) - 1]),
                         "head_etkilesim_payi": float(pop_sirali.iloc[:len(head)].sum() / pop_sirali.sum())}
    oz["hedef_kademe_dagilimi"] = U["hedef_kademe"].value_counts().to_dict()
    oz["top10_head_payi_seed"] = {str(s): float(ht[s].mean() / 10) for s in SEEDS}
    oz["hedef_head_payi"] = float((U["hedef_kademe"] == "head").mean())
    tum_top10 = {s: np.concatenate([[int(x) for x in t.split()] for t in kollar["full_maskesiz"][s]["top10_item_id"]]) for s in SEEDS}
    oz["top10_farkli_oge_sayisi_seed"] = {str(s): int(len(np.unique(tum_top10[s]))) for s in SEEDS}
    oz["top10_tail_slot_payi_seed"] = {str(s): float(np.mean([kademe(i, head, torso) == "tail" for i in tum_top10[s]])) for s in SEEDS}
    oz["hedef_tail_payi"] = float((U["hedef_kademe"] == "tail").mean())
    oz["hedef_gecmiste_toplam"] = int(U["hedef_gecmiste"].sum())
    oz["gecmis_top10_ort_seed"] = {str(s): float(gt[s].mean()) for s in SEEDS}
    oz["gecmis_top10_en_az1_orani_seed"] = {str(s): float((gt[s] >= 1).mean()) for s in SEEDS}
    oz["gecmis_top10_slot_payi_seed"] = {str(s): float(gt[s].sum() / (10 * len(U))) for s in SEEDS}
    oz["gecmis_ustte_medyan_seed"] = {str(s): float(np.median(mask["full_maskeli"][s]["gecmis_ustte"])) for s in SEEDS}
    oz["hit_maskesiz_maskeli_kazanilan_kullanici_seed"] = {
        str(s): int(((sira["full_maskeli"][s] < 10) & (sira["full_maskesiz"][s] >= 10)).sum()) for s in SEEDS}
    oz["bosluk_0sn_orani"] = float((U["bosluk_sn"] == 0).mean())
    oz["ayni_saniye_egitim_en_az1_orani"] = float((U["ayni_saniye_egitim"] >= 1).mean())
    oz["ayni_saniye_egitim_medyan_(>=1 olanlarda)"] = float(U.loc[U.ayni_saniye_egitim >= 1, "ayni_saniye_egitim"].median())
    oz["ayni_f32_egitim_en_az1_orani"] = float((U["ayni_f32_egitim"] >= 1).mean())
    oz["ters_sirali_egitim_en_az1_orani"] = float((U["ters_sirali_egitim"] >= 1).mean())
    oz["ters_sirali_egitim_toplam"] = int(U["ters_sirali_egitim"].sum())
    oz["k_bag_f32_dagilimi"] = U["k_bag_f32"].value_counts().to_dict()
    # karıştırıcı denetimi: bağ etkisi yalnız zaman boşluğu mu? (boşluk ≤60 sn alt kümesinde bağ var/yok)
    nd_f = np.mean([ndcg(sira["full_maskesiz"][s]) for s in SEEDS], 0)
    capraz = {}
    for bk, bm in (("bosluk<=60sn", U["bosluk_sn"].values <= 60), ("bosluk>60sn", U["bosluk_sn"].values > 60)):
        for tk, tm in (("bag_f32_yok", U["ayni_f32_egitim"].values == 0), ("bag_f32_var", U["ayni_f32_egitim"].values >= 1)):
            m = bm & tm
            capraz[f"{bk}|{tk}"] = {"n": int(m.sum()), "ndcg_full_maskesiz_seed_ort": float(nd_f[m].mean()) if m.any() else None,
                                    "ga95": list(boot_ci(nd_f[m])) if m.any() else None}
    oz["capraz_bosluk_x_bag"] = capraz
    # ml-1m.inter dosya sırası, aynı (kullanıcı, float32 ts) bağında öğe kimliğine göre düzenli mi? (bağ içi sıra = dosya sırası)
    trall = tr.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    ayni = (trall["user_id"].values[1:] == trall["user_id"].values[:-1]) & (trall["ts32"].values[1:] == trall["ts32"].values[:-1])
    art = (trall["item_id"].values[1:] > trall["item_id"].values[:-1])
    hamayni = ayni & (trall["timestamp"].values[1:] == trall["timestamp"].values[:-1])
    oz["bag_ici_ardisik_cift"] = {"n_cift_f32": int(ayni.sum()), "item_id_artan_orani_f32": float(art[ayni].mean()),
                                  "n_cift_ham_ayni_sn": int(hamayni.sum()), "item_id_artan_orani_ham": float(art[hamayni].mean()),
                                  "ham_ts_azalan_orani_f32_bag_ici": float((trall["timestamp"].values[1:] < trall["timestamp"].values[:-1])[ayni].mean())}
    # float64 (ham saniye) kararlı sıralamayla valid hedefi ne olurdu? (yalnız sondan ikinci konum; test kimliğine bakılmaz)
    ham = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t"); ham.columns = ["user_id", "item_id", "rating", "timestamp"]
    ham["sira"] = np.arange(len(ham)); ham = ham.sort_values(["user_id", "timestamp", "sira"], kind="mergesort")
    ham["konum"] = ham.groupby("user_id").cumcount(); ham["n"] = ham.groupby("user_id")["item_id"].transform("size")
    v64 = ham[ham["konum"] == ham["n"] - 2].set_index("user_id")["item_id"].reindex(users)
    oz["valid_hedefi_float64_siralamada_farkli_kullanici"] = int((v64.values != U["hedef"].values).sum())
    oz["sira>500_orani_seed"] = {str(s): float((allR[s] >= 500).mean()) for s in SEEDS}
    oz["sira_medyan_seed"] = {str(s): float(np.median(allR[s])) for s in SEEDS}
    oz["hedefpop_q_sinirlari"] = [float(x) for x in qs]
    (CIK / "ozet.json").write_text(json.dumps(oz, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    # ---- kullanıcı tablosu
    for kol in ("full_maskesiz", "full_maskeli", "uni100", "pop100", "L50_A100", "L200_A100"):
        U[f"ndcg_{kol}_ort"] = np.mean([ndcg(sira[kol][s]) for s in SEEDS], 0)
    U.drop(columns=["_pop_h01_uyum"]).to_csv(SON / "hata-analizi-kullanici.csv", float_format="%.6f")
    print(json.dumps(oz, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
