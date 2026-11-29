#!/usr/bin/env python3
"""HAKEM_R9 (hakem sonrası, test sonrası ek kontrol): örneklenmiş metriklerin tam sıradan analitik beklentisi.

Ön-kayıt: varyantlar/HAKEM_R9/BEKLENTI.md (bu betikten önce yazıldı; mühür HAKEM_ortak/ONKAYIT_MUHUR.txt).
YALNIZ ÇIKARIM: eğitim yok; test_data oluşturulduğu anda silinir, üzerinde dönülmez; yalnız valid.

Alt komutlar
  seed      : ebeveyn checkpoint'i (MUHUR.json) ile full valid skorları → kullanıcı başına r_u (hedeften yüksek skorlu
              öğe sayısı) ve pop q kütlesi; uni100 kesin Markov dağılımı, pop100/uni100 Monte Carlo (RecBole kuralları:
              yalnız hedef dışlanır, yerine koyarak, tekrar tekilleşir), binom yaklaşımı; gözlenen = runs/h01a3_*.
  birlestir : 3 seed + kovalar (sonuclar/hata-analizi-kullanici.csv) → sonuclar/HAKEM_R9.json, HAKEM_R9_kova.csv.
Çıkış: 0 · 3 mühür · 4 pickle · 5 cihaz · 6 config · 8 kullanıcı/hedef uyuşmazlığı · 9 kimlik tutmadı.
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "HAKEM_ortak"))
import ortak  # noqa: E402
from ortak import WS, REF, SEEDLER, G10, Dur, nd, ndcg_v, sha256  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import binom  # noqa: E402

BURASI = Path(__file__).resolve().parent
K_NEG = 100
R_MC = 1000


def markov_uni(r, M):
    """D = farklı üst öğe sayısı; durum 0..9, 10 = ≥10 (yutucu). Her çekiliş hedef dışı M öğeden tekdüze."""
    n = len(r)
    P = np.zeros((n, 11))
    P[:, 0] = 1.0
    d = np.arange(10)
    pnew = np.clip((r[:, None] - d[None, :]) / M, 0.0, 1.0)
    for _ in range(K_NEG):
        hareket = P[:, :10] * pnew
        P[:, :10] -= hareket
        P[:, 1:11] += hareket
    return P


def ozet_dagilim(P10):
    """P10: n×10, P(D=k), k<10 → E/Var NDCG ve HR."""
    e = P10 @ G10
    e2 = P10 @ (G10 ** 2)
    h = P10.sum(1)
    return e, np.maximum(e2 - e ** 2, 0), h, h * (1 - h)


def binom_yaklasim(p):
    k = np.arange(10)
    P10 = binom.pmf(k[None, :], K_NEG, np.clip(p, 0, 1)[:, None])
    return ozet_dagilim(P10)


def monte_carlo(ust, hedef, prob, rng, R=R_MC, parca=50):
    """ust: n×I bool (hedeften kesin yüksek skorlu öğe), hedef: n, prob: I (öğe olasılığı, prob[0]=0).
    RecBole kuralı: 100 çekiliş prob'dan, hedefe eşit olan yeniden çekilir, tekrar tekilleşir."""
    cdf = np.cumsum(prob)
    cdf = cdf / cdf[-1]
    I = len(prob)
    n = len(hedef)
    E, V, H, VH, AD = (np.zeros(n) for _ in range(5))
    for b0 in range(0, n, parca):
        b1 = min(n, b0 + parca)
        b = b1 - b0
        dr = np.minimum(np.searchsorted(cdf, rng.random((b, R, K_NEG)), side="right"), I - 1).astype(np.int16)
        hd = hedef[b0:b1].astype(np.int16)[:, None, None]
        m = dr == hd
        while m.any():
            dr[m] = np.minimum(np.searchsorted(cdf, rng.random(int(m.sum())), side="right"), I - 1).astype(np.int16)
            m = dr == hd
        s = np.sort(dr, axis=2)
        ilk = np.ones(s.shape, dtype=bool)
        ilk[:, :, 1:] = s[:, :, 1:] != s[:, :, :-1]
        ust_b = ust[b0:b1]
        yuk = ust_b[np.arange(b)[:, None, None], s.astype(np.int64)]
        D = (yuk & ilk).sum(2)
        g = np.where(D < 10, 1.0 / np.log2(np.minimum(D, 10) + 2.0), 0.0)
        hr = (D < 10).astype(float)
        E[b0:b1], V[b0:b1] = g.mean(1), g.var(1)
        H[b0:b1], VH[b0:b1] = hr.mean(1), hr.var(1)
        AD[b0:b1] = ilk.sum(2).mean(1) + 1.0
    return E, V, H, VH, AD


def cmd_seed(a):
    t_bas = time.time()
    if a.threads:
        torch.set_num_threads(a.threads)
    rd = Path(a.out).resolve().parent
    kayit = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": a.seed,
             "etiket": "hakem sonrası, test sonrası ek kontrol (R9)",
             "onkayit": {"dosya": "varyantlar/HAKEM_R9/BEKLENTI.md", "sha256": sha256(BURASI / "BEKLENTI.md")},
             "betik_sha256": sha256(Path(__file__).resolve()), "ortak_sha256": sha256(Path(ortak.__file__).resolve())}
    try:
        ctx = ortak.kur("ebeveyn", a.seed, "full", rd, "cpu")
        kayit["muhur"] = ctx.muhur
        kayit["config_farki_yol_cihaz_haric"] = ctx.config_farki
        # pop100 aday listesi: H01 ile aynı yol (valid örnekleyicisinin _get_candidates_list'i)
        ctx_pop = ortak.kur("ebeveyn", a.seed, "pop100", rd / "_pop", "cpu")
        cand = np.asarray(ctx_pop.valid_data._sampler._get_candidates_list(), dtype=np.int64)
        assert ctx_pop.valid_data._sampler.distribution == "popularity" and ctx_pop.valid_data._sampler.alpha == 1.0
        del ctx_pop
        shutil.rmtree(rd / "_pop", ignore_errors=True)
    except Dur as e:
        print(f"[r9] DUR rc={e.rc}: {e}", flush=True)
        return e.rc
    I = ctx.item_num
    sayim = np.bincount(cand, minlength=I).astype(float)
    kayit["pop_aday"] = {"satir": int(len(cand)), "farkli_oge": int((sayim > 0).sum()), "beklenen": [994169, 3702]}
    print(f"[r9] pop aday listesi {len(cand)} satır, {(sayim > 0).sum()} farklı öğe", flush=True)
    if len(cand) != 994169 or int((sayim > 0).sum()) != 3702:
        print("[r9] DUR: pop aday listesi H01 ile aynı değil", flush=True)
        return 9
    p_pop = sayim / sayim.sum()
    p_pop[0] = 0.0
    p_uni = np.ones(I)
    p_uni[0] = 0.0
    p_uni /= p_uni.sum()

    # --- full skorlar (RecBole _full_sort_batch_eval, maskesiz) ---
    uid_f = ctx.uid_f
    t1 = time.time()
    U, T, R_, E_, PA, UST = [], [], [], [], [], []
    with torch.no_grad():
        for batch in ctx.valid_data:
            inter, scores, pos_u, pos_i = ctx.trainer._full_sort_batch_eval(batch)
            rows = scores[pos_u].float().cpu()
            h = rows[torch.arange(len(pos_u)), pos_i.cpu()]
            ust = rows > h.unsqueeze(1)
            esit = (rows == h.unsqueeze(1)).sum(1) - 1
            U.extend(inter[uid_f][pos_u].cpu().tolist())
            T.extend(pos_i.cpu().tolist())
            R_.extend(ust.sum(1).tolist())
            E_.extend(esit.tolist())
            UST.append(ust.numpy())
    UST = np.concatenate(UST)
    U, T, R_, E_ = (np.asarray(x, dtype=np.int64) for x in (U, T, R_, E_))
    gecis_sn = time.time() - t1
    tok = np.array([ctx.dataset.id2token(uid_f, int(u)) for u in U])
    PA = (UST * p_pop[None, :]).sum(1) / (1.0 - p_pop[T])

    # --- kimlik: ebeveyn metrics.json (4 hane) + preds_valid sira_0 ---
    ref_m = ortak.ref_metrics(f"baseline_ithal_s{a.seed}")
    ref_p = ortak.ref_preds(f"baseline_ithal_s{a.seed}")
    nd_full, hr_full = ndcg_v(R_), (R_ < 10).astype(float)
    kim = {"ndcg@10": float(nd_full.mean()), "hit@10": float(hr_full.mean()),
           "ref_ndcg@10": ref_m["val_ndcg@10"], "ref_hit@10": ref_m["val_hit@10"],
           "ndcg_4hane": round(float(nd_full.mean()), 4) == ref_m["val_ndcg@10"],
           "hit_4hane": round(float(hr_full.mean()), 4) == ref_m["val_hit@10"],
           "n": int(len(U)), "esit_skorlu_kullanici": int((E_ > 0).sum())}
    if set(tok) != set(ref_p.index) or len(tok) != len(ref_p):
        print("[r9] DUR: kullanıcı kümesi preds ile aynı değil", flush=True)
        return 8
    hedef_tok = np.array([ctx.dataset.id2token(ctx.iid_f, int(t)) for t in T])
    if not (ref_p.loc[tok, "hedef_item_id"].astype(str).values == hedef_tok).all():
        print("[r9] DUR: hedefler preds ile aynı değil", flush=True)
        return 8
    kim["sira"] = ortak.sira_kimlik(dict(zip(tok, R_)), ref_p["sira_0"].to_dict())
    kim["gecti"] = kim["ndcg_4hane"] and kim["hit_4hane"] and kim["sira"]["gecti"]
    kayit["kimlik"] = kim
    print(f"[r9] kimlik: NDCG {kim['ndcg@10']:.6f} vs {kim['ref_ndcg@10']} | sıra farkı {kim['sira']['sira_farkli']} "
          f"→ {'GEÇTİ' if kim['gecti'] else 'TUTMADI'}", flush=True)
    if not kim["gecti"]:
        (rd / "r9_tani.json").write_text(json.dumps(ortak.jsonable(kayit), ensure_ascii=False, indent=2), encoding="utf-8")
        return 9

    # --- analitik beklentiler ---
    M = I - 2  # 3,706 gerçek öğe − hedef
    t2 = time.time()
    Pm = markov_uni(R_.astype(float), M)
    u_e, u_v, u_h, u_vh = ozet_dagilim(Pm[:, :10])
    ub_e, ub_v, ub_h, _ = binom_yaklasim(R_ / M)
    pb_e, pb_v, pb_h, _ = binom_yaklasim(PA)
    rng = np.random.default_rng(20261014 + a.seed)
    um_e, um_v, um_h, um_vh, um_ad = monte_carlo(UST, T, p_uni, rng)
    pm_e, pm_v, pm_h, pm_vh, pm_ad = monte_carlo(UST, T, p_pop, rng)
    analitik_sn = time.time() - t2

    # beklenen benzersiz aday (kesin): uni 1 + M(1−(1−1/M)^100); pop 1 + Σ_{j≠t}(1−(1−q_j/(1−q_t))^100)
    ad_uni_kesin = 1 + M * (1 - (1 - 1 / M) ** K_NEG)
    qc = p_pop[None, :] / (1 - p_pop[T])[:, None]
    qc[np.arange(len(T)), T] = 0.0
    ad_pop_kesin = 1 + (1 - (1 - qc) ** K_NEG).sum(1)
    del qc

    # --- gözlenen (H01 tek çekiliş) ---
    gz = {}
    for prot in ("uni100", "pop100"):
        d = ortak.ref_preds(f"h01a3_{prot}_s{a.seed}")
        if set(d.index) != set(tok) or not (d.loc[tok, "hedef_item_id"].astype(str).values == hedef_tok).all():
            print(f"[r9] DUR: {prot} preds kullanıcı/hedef uyuşmuyor", flush=True)
            return 8
        gz[prot] = d.loc[tok]
    tab = pd.DataFrame({
        "user_id": tok, "hedef": hedef_tok, "r_full": R_, "esit_full": E_, "pA_pop": PA,
        "full_ndcg": nd_full, "full_hr": hr_full,
        "uni_E_ndcg": u_e, "uni_V_ndcg": u_v, "uni_E_hr": u_h, "uni_V_hr": u_vh,
        "uni_E_ndcg_binom": ub_e, "uni_E_hr_binom": ub_h, "uni_E_ndcg_mc": um_e, "uni_E_hr_mc": um_h,
        "pop_E_ndcg": pm_e, "pop_V_ndcg": pm_v, "pop_E_hr": pm_h, "pop_V_hr": pm_vh,
        "pop_E_ndcg_binom": pb_e, "pop_E_hr_binom": pb_h,
        "uni_E_aday": np.full(len(T), ad_uni_kesin), "pop_E_aday": ad_pop_kesin,
        "uni_mc_aday": um_ad, "pop_mc_aday": pm_ad,
        "obs_uni_ndcg": gz["uni100"]["ndcg@10"].values, "obs_uni_hr": gz["uni100"]["hit@10"].values.astype(float),
        "obs_pop_ndcg": gz["pop100"]["ndcg@10"].values, "obs_pop_hr": gz["pop100"]["hit@10"].values.astype(float),
        "obs_uni_aday": gz["uni100"]["aday_sayisi"].values, "obs_pop_aday": gz["pop100"]["aday_sayisi"].values,
    })
    tab.to_csv(rd / "r9_kullanici.csv", index=False, float_format="%.8f")
    n = len(tab)

    def satir(prot, met):
        o, e = tab[f"obs_{prot}_{met}"].mean(), tab[f"{prot}_E_{met}"].mean()
        se = float(np.sqrt(tab[f"{prot}_V_{met}"].sum()) / n)
        return {"gozlenen": float(o), "beklenen": float(e), "se": se, "z": float((o - e) / se) if se > 0 else None,
                "full": float(tab[f"full_{met}"].mean()),
                "mekanik_pay": float((e - tab[f"full_{met}"].mean()) / (o - tab[f"full_{met}"].mean())),
                "binom": float(tab[f"{prot}_E_{met}_binom"].mean())}
    toplam = {f"{p}_{m}": satir(p, m) for p in ("uni", "pop") for m in ("ndcg", "hr")}
    toplam["uni_ndcg"]["markov_eksi_mc"] = float(tab["uni_E_ndcg"].mean() - tab["uni_E_ndcg_mc"].mean())
    toplam["aday"] = {"uni_kesin": float(ad_uni_kesin), "uni_mc": float(um_ad.mean()), "uni_gozlenen": float(tab["obs_uni_aday"].mean()),
                      "pop_kesin": float(ad_pop_kesin.mean()), "pop_mc": float(pm_ad.mean()),
                      "pop_gozlenen": float(tab["obs_pop_aday"].mean())}
    kayit["toplam"] = toplam
    kayit["sure"] = {"veri_sn": ctx.veri_sn, "full_gecis_sn": round(gecis_sn, 1), "analitik_sn": round(analitik_sn, 1),
                     "toplam_sn": round(time.time() - t_bas, 1)}
    kayit["ortam"] = ortak.ortam()
    (rd / "r9_tani.json").write_text(json.dumps(ortak.jsonable(kayit), ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = {"hakem_r9_full_ndcg@10": toplam["uni_ndcg"]["full"], "hakem_r9_full_hit@10": toplam["uni_hr"]["full"]}
    for k, v in toplam.items():
        if k == "aday":
            continue
        for kk in ("gozlenen", "beklenen", "se", "z", "mekanik_pay", "binom"):
            metrics[f"hakem_r9_{k}_{kk}"] = v[kk]
    metrics.update({f"hakem_r9_aday_{k}": v for k, v in toplam["aday"].items()})
    metrics.update({"hakem_r9_kimlik_gecti": 1, "egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
                    "cihaz": f"{ortak.cihaz_adi()} — yalnız çıkarım (HAKEM R9); eğitim Colab T4",
                    "param_sayisi": int(sum(p.numel() for p in ctx.model.parameters())), "en_iyi_epoch": ctx.epoch,
                    "degerlendirme_sure_sn": round(gecis_sn, 2), "R_monte_carlo": R_MC})
    Path(a.out).write_text(json.dumps(ortak.jsonable(metrics), ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    for k in ("uni_ndcg", "pop_ndcg"):
        v = toplam[k]
        print(f"[r9] s{a.seed} {k}: full {v['full']:.4f} gözlenen {v['gozlenen']:.4f} beklenen {v['beklenen']:.4f} "
              f"(se {v['se']:.4f}, z {v['z']:+.2f}, mekanik pay {v['mekanik_pay']:.3f}, binom {v['binom']:.4f})", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- birleştir
EKSENLER_BIRINCIL = ("k_kademe", "k_uzunluk3")
EKSENLER = ("k_tum", "k_kademe", "k_uzunluk3", "k_uzunluk", "k_hedefpop_q", "k_bosluk")


def cmd_birlestir(a):
    tablolar = {}
    for s in SEEDLER:
        rd = WS / "runs" / f"HAKEM_R9_s{s}"
        done = json.loads((rd / ".done").read_text(encoding="utf-8"))
        assert done["rc"] == 0 and done.get("metrics_var"), (s, done)
        tablolar[s] = pd.read_csv(rd / "r9_kullanici.csv", dtype={"user_id": str}).set_index("user_id")
    kul = pd.read_csv(WS / "sonuclar/hata-analizi-kullanici.csv", dtype={"user_id": str}).set_index("user_id")
    idx = tablolar[SEEDLER[0]].index
    for s in SEEDLER:
        assert set(tablolar[s].index) == set(kul.index)
    satirlar = []
    for e in EKSENLER:
        for kv, grp in kul.groupby(e):
            us = grp.index
            nb = len(us)
            for prot in ("uni", "pop"):
                for met in ("ndcg", "hr"):
                    o_s, e_s, f_s, se_s, b_s, z_s = [], [], [], [], [], []
                    for s in SEEDLER:
                        t = tablolar[s].loc[us]
                        o_s.append(t[f"obs_{prot}_{met}"].mean())
                        e_s.append(t[f"{prot}_E_{met}"].mean())
                        f_s.append(t[f"full_{met}"].mean())
                        b_s.append(t[f"{prot}_E_{met}_binom"].mean())
                        se = float(np.sqrt(t[f"{prot}_V_{met}"].sum()) / nb)
                        se_s.append(se)
                        z_s.append((o_s[-1] - e_s[-1]) / se if se > 0 else np.nan)
                    o, ee, f = np.mean(o_s), np.mean(e_s), np.mean(f_s)
                    se = float(np.sqrt(np.sum(np.square(se_s))) / 3)
                    z = (o - ee) / se if se > 0 else np.nan
                    pay = (ee - f) / (o - f) if (o - f) != 0 else np.nan
                    satirlar.append({
                        "eksen": e, "kova": kv, "n": nb, "protokol": prot + "100", "metrik": met + "@10",
                        "full": f, "gozlenen": o, "beklenen": ee, "binom": np.mean(b_s),
                        "gozlenen_eksi_beklenen": o - ee, "se": se, "z": z,
                        "z_seed": [round(float(x), 3) for x in z_s], "gozlenen_seed": [round(float(x), 6) for x in o_s],
                        "beklenen_seed": [round(float(x), 6) for x in e_s],
                        "mutlak_sisme_gozlenen": o - f, "mutlak_sisme_beklenen": ee - f,
                        "oran_gozlenen": o / f if f > 0 else np.nan, "oran_beklenen": ee / f if f > 0 else np.nan,
                        "mekanik_pay": pay, "binom_eksi_kesin": np.mean(b_s) - ee})
    K = pd.DataFrame(satirlar)
    K.drop(columns=["z_seed", "gozlenen_seed", "beklenen_seed"]).to_csv(WS / "sonuclar/HAKEM_R9_kova.csv", index=False,
                                                                       float_format="%.6f")
    # ön-kayıtlı okuma (BEKLENTI §4–5), NDCG@10 üzerinden, protokol başına
    okuma = {}
    for prot in ("uni100", "pop100"):
        b = K[(K.protokol == prot) & (K.metrik == "ndcg@10") & (K.eksen.isin(EKSENLER_BIRINCIL))]
        z_ok = bool((b["z"].abs() <= 3).all())
        pay_ok = bool(all(((0.90 <= r.mekanik_pay <= 1.10) if r.n >= 500 else (0.80 <= r.mekanik_pay <= 1.20))
                          for r in b.itertuples()))
        m2 = [r.kova for r in b.itertuples() if abs(r.z) > 3 and
              (all(x > 0 for x in r.z_seed) or all(x < 0 for x in r.z_seed))]
        tum = K[(K.protokol == prot) & (K.metrik == "ndcg@10") & (K.eksen == "k_tum")].iloc[0]
        if z_ok and pay_ok:
            ok = "M1 şişme heterojenliği mekanik (tam sıra dağılımından öngörülür)"
        elif m2:
            ok = f"M2 mekanik olmayan artık: {m2}"
        else:
            ok = "M3 belirsiz"
        okuma[prot] = {"okuma": ok, "birincil_z_hepsi_le3": z_ok, "birincil_mekanik_pay_aralikta": pay_ok,
                       "birincil": b[["eksen", "kova", "n", "full", "gozlenen", "beklenen", "z", "mekanik_pay",
                                      "oran_gozlenen", "oran_beklenen"]].round(6).to_dict("records"),
                       "toplam": {"gozlenen": round(tum.gozlenen, 6), "beklenen": round(tum.beklenen, 6),
                                  "fark": round(tum.gozlenen - tum.beklenen, 6), "z": round(tum.z, 3),
                                  "toplam_fark_le_0.005": bool(abs(tum.gozlenen - tum.beklenen) <= 0.005)},
                       "binom_eksi_kesin_max_abs": float(K[(K.protokol == prot)]["binom_eksi_kesin"].abs().max())}
    tani = {s: json.loads((WS / "runs" / f"HAKEM_R9_s{s}" / "r9_tani.json").read_text(encoding="utf-8")) for s in SEEDLER}
    sonuc = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "etiket": "hakem sonrası, test sonrası ek kontrol (R9); yalnız valid",
             "onkayit": "varyantlar/HAKEM_R9/BEKLENTI.md", "seedler": list(SEEDLER), "R_monte_carlo": R_MC,
             "okuma": okuma,
             "kimlik": {s: tani[s]["kimlik"] for s in SEEDLER},
             "toplam_seed": {s: tani[s]["toplam"] for s in SEEDLER},
             "tablo": "sonuclar/HAKEM_R9_kova.csv",
             "not": "SE yalnız negatif çekiliş varyansını içerir (analitik); z = (gözlenen − beklenen)/SE, seed ortalaması "
                    "SE = sqrt(Σ SE_s²)/3. Mekanik pay = (beklenen − full)/(gözlenen − full)."}
    (WS / "sonuclar/HAKEM_R9.json").write_text(json.dumps(ortak.jsonable(sonuc), ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    for prot, v in okuma.items():
        print(f"[r9] {prot}: {v['okuma']} | toplam gözlenen {v['toplam']['gozlenen']:.4f} beklenen {v['toplam']['beklenen']:.4f} "
              f"z {v['toplam']['z']:+.2f}")
        for r in v["birincil"]:
            print(f"     {r['eksen']:<11} {str(r['kova']):<10} n={r['n']:<5} full {r['full']:.4f} göz {r['gozlenen']:.4f} "
                  f"bek {r['beklenen']:.4f} z {r['z']:+.2f} pay {r['mekanik_pay']:.3f} oran göz/bek "
                  f"{r['oran_gozlenen']:.2f}/{r['oran_beklenen']:.2f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    s = alt.add_parser("seed")
    s.add_argument("--seed", type=int, required=True, choices=SEEDLER)
    s.add_argument("--out", required=True)
    s.add_argument("--threads", type=int, default=None)
    alt.add_parser("birlestir")
    a = ap.parse_args()
    return cmd_seed(a) if a.komut == "seed" else cmd_birlestir(a)


if __name__ == "__main__":
    sys.exit(main())
