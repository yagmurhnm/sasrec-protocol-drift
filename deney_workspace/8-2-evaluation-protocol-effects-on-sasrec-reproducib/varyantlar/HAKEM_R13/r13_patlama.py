#!/usr/bin/env python3
"""HAKEM_R13 (hakem sonrası, test sonrası ek kontrol): aynı-saniye patlama yapısı × full NDCG@10 ve L200−L50 farkı.

DAMGASIZ ANALİZ (kosum.py run'ı değil): model çalıştırılmaz; girdiler valid ürünleri (runs/*/preds_valid.csv,
metrics.json) ve ham veri (data/ml-1m/ml-1m.inter, HAM SANİYE int64). Eğitim yok, test yok (test hedefi yalnız
geçmiş kurulurken son konum olarak atlanır, hiçbir yerde kullanılmaz).
Ön-kayıt: varyantlar/HAKEM_R13/BEKLENTI.md (mühür HAKEM_ortak/ONKAYIT_MUHUR.txt).
Çıktı: sonuclar/HAKEM_R13.json, sonuclar/HAKEM_R13_kova.csv. Çıkış: 0 · 9 kimlik tutmadı.
Kullanım: python -I varyantlar/HAKEM_R13/r13_patlama.py
"""
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
SEEDLER = (42, 1234, 2020)
KOLLAR = {"ebeveyn": "baseline_ithal_s{}", "L50": "baseline_L50_tam_s{}", "L200": "H03_len200_tam_s{}"}
B = 10000
RNG_SEED = 20261014


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ndcg(r):
    r = np.asarray(r)
    return np.where(r < 10, 1.0 / np.log2(np.minimum(r, 10) + 2.0), 0.0)


def boot_ort(d, rng, B=B, parca=500):
    d = np.asarray(d, float)
    out = []
    for i in range(0, B, parca):
        out.append(d[rng.integers(0, len(d), size=(min(parca, B - i), len(d)))].mean(1))
    return np.concatenate(out)


def ga(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def kova_bosluk(g):
    return np.select([g < 0, g == 0, g <= 60, g <= 3600, g <= 86400],
                     ["0_ters(<0)", "1_ayni_saniye", "2_<1dk(1-60sn)", "3_<1sa(1dk-1sa)", "4_1sa-1gun"], "5_>1gun")


def kova_bag(a):
    return np.select([a == 0, a <= 2, a <= 9], ["a_bag_yok", "b_1-2", "c_3-9"], "d_>=10")


def kova_gecmis(k):
    return np.select([k <= 50, k <= 200], ["a_<=50", "b_51-200"], "c_>200")


def main():
    girdiler = {}
    inter = WS / "data/ml-1m/ml-1m.inter"
    girdiler[str(inter.relative_to(WS))] = sha(inter)
    df = pd.read_csv(inter, sep="\t", dtype={0: str, 1: str, 3: np.int64})
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    df["konum"] = df.groupby("user_id").cumcount()
    df["n"] = df.groupby("user_id")["item_id"].transform("size")
    tr = df[df["konum"] < df["n"] - 2]
    va = df[df["konum"] == df["n"] - 2].set_index("user_id")
    son = tr.groupby("user_id").tail(1).set_index("user_id")          # model girdisindeki son öğe (P1 sırası)
    U = pd.DataFrame(index=va.index)
    U["hedef"] = va["item_id"]
    U["valid_ts"] = va["timestamp"].astype(np.int64)
    U["valid_ts32"] = va["ts32"]
    U["gecmis_uzunlugu"] = tr.groupby("user_id").size()
    U["max_egitim_ts"] = tr.groupby("user_id")["timestamp"].max().astype(np.int64)
    U["son_girdi_ts"] = son["timestamp"].astype(np.int64)
    U["G"] = U["valid_ts"] - U["max_egitim_ts"]
    U["G_son"] = U["valid_ts"] - U["son_girdi_ts"]
    trv = tr.merge(U[["valid_ts32"]], left_on="user_id", right_index=True)
    U["ayni_f32_egitim"] = (trv["ts32"] == trv["valid_ts32"]).groupby(trv["user_id"]).sum().reindex(U.index).fillna(0).astype(int)
    U["k_G"] = kova_bosluk(U["G"].values)
    U["k_Gson"] = kova_bosluk(U["G_son"].values)
    U["k_bag"] = kova_bag(U["ayni_f32_egitim"].values)
    U["k_gecmis"] = kova_gecmis(U["gecmis_uzunlugu"].values)
    U["k_tum"] = "tum"

    # ---- kimlik: K3.5 kullanıcı tablosu
    kimlik = {}
    hk = WS / "sonuclar/hata-analizi-kullanici.csv"
    girdiler[str(hk.relative_to(WS))] = sha(hk)
    K35 = pd.read_csv(hk, dtype={"user_id": str}).set_index("user_id").loc[U.index]
    kimlik["bosluk_sn_esit"] = bool((K35["bosluk_sn"].values == U["G"].values).all())
    kimlik["ayni_f32_esit"] = bool((K35["ayni_f32_egitim"].values == U["ayni_f32_egitim"].values).all())
    kimlik["gecmis_uzunlugu_esit"] = bool((K35["gecmis_uzunlugu"].values == U["gecmis_uzunlugu"].values).all())
    kimlik["hedef_esit"] = bool((K35["hedef"].astype(str).values == U["hedef"].values).all())
    kimlik["n_ayni_saniye"] = int((U["G"] == 0).sum())
    kimlik["n_1sa_1gun"] = int((U["k_G"] == "4_1sa-1gun").sum())
    kimlik["n_ters"] = int((U["G"] < 0).sum())

    # ---- preds
    sira, nd, hr = {}, {}, {}
    for kol, kalip in KOLLAR.items():
        sira[kol], nd[kol], hr[kol] = {}, {}, {}
        for s in SEEDLER:
            run = WS / "runs" / kalip.format(s)
            for f in ("preds_valid.csv", "metrics.json"):
                girdiler[str((run / f).relative_to(WS))] = sha(run / f)
            p = pd.read_csv(run / "preds_valid.csv", dtype={"user_id": str, "hedef_item_id": str}).set_index("user_id")
            assert set(p.index) == set(U.index)
            p = p.loc[U.index]
            m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            r = p["sira_0"].values.astype(int)
            sira[kol][s], nd[kol][s], hr[kol][s] = r, ndcg(r), (r < 10).astype(float)
            kimlik[f"{kol}_s{s}"] = {
                "ndcg_4hane": round(float(nd[kol][s].mean()), 4) == m["val_ndcg@10"],
                "hit_4hane": round(float(hr[kol][s].mean()), 4) == m["val_hit@10"],
                "hedef_esit": bool((p["hedef_item_id"].values == U["hedef"].values).all()),
                "gecmis_esit": bool((p["gecmis_uzunlugu"].values == U["gecmis_uzunlugu"].values).all())}
    e_ayni = float(np.mean([nd["ebeveyn"][s][(U["G"] == 0).values].mean() for s in SEEDLER]))
    e_d = float(np.mean([nd["ebeveyn"][s][(U["k_G"] == "4_1sa-1gun").values].mean() for s in SEEDLER]))
    kimlik["KRL353_ayni_saniye_ndcg"] = {"olculen": round(e_ayni, 6), "beklenen": 0.216087, "esit": round(e_ayni, 6) == 0.216087}
    kimlik["KRL401_1sa1gun_ndcg"] = {"olculen": round(e_d, 6), "beklenen": 0.0, "esit": e_d == 0.0}
    kimlik["n_beklenen"] = {"ayni_saniye": [kimlik["n_ayni_saniye"], 1886], "1sa_1gun": [kimlik["n_1sa_1gun"], 40]}
    gecti = (kimlik["bosluk_sn_esit"] and kimlik["ayni_f32_esit"] and kimlik["gecmis_uzunlugu_esit"] and kimlik["hedef_esit"]
             and kimlik["n_ayni_saniye"] == 1886 and kimlik["n_1sa_1gun"] == 40
             and kimlik["KRL353_ayni_saniye_ndcg"]["esit"] and kimlik["KRL401_1sa1gun_ndcg"]["esit"]
             and all(v["ndcg_4hane"] and v["hit_4hane"] and v["hedef_esit"] and v["gecmis_esit"]
                     for k, v in kimlik.items() if k.startswith(("ebeveyn_s", "L50_s", "L200_s"))))
    kimlik["gecti"] = bool(gecti)
    print(f"[r13] kimlik {'GEÇTİ' if gecti else 'TUTMADI'}: {json.dumps(kimlik, ensure_ascii=False)[:900]}")
    if not gecti:
        return 9

    rng = np.random.default_rng(RNG_SEED)
    N = len(U)
    ndm = {k: np.mean([nd[k][s] for s in SEEDLER], 0) for k in KOLLAR}
    hrm = {k: np.mean([hr[k][s] for s in SEEDLER], 0) for k in KOLLAR}
    toplam = {f"{a}-{b}": float((ndm[a] - ndm[b]).mean()) for a, b in (("L200", "L50"), ("L200", "ebeveyn"), ("L50", "ebeveyn"))}

    satirlar = []
    for eksen in ("k_tum", "k_G", "k_Gson", "k_bag", "k_gecmis"):
        for kv, idx in U.reset_index().groupby(eksen).indices.items():
            idx = np.asarray(idx)
            row = {"eksen": eksen, "kova": kv, "n": len(idx), "nufus_payi": len(idx) / N}
            for kol in KOLLAR:
                per = [float(nd[kol][s][idx].mean()) for s in SEEDLER]
                row[f"{kol}_ndcg"] = float(np.mean(per))
                row[f"{kol}_ndcg_sd"] = float(np.std(per, ddof=1))
                row[f"{kol}_hr"] = float(np.mean([hr[kol][s][idx].mean() for s in SEEDLER]))
            for a, b in (("L200", "L50"), ("L200", "ebeveyn")):
                per = [float((nd[a][s][idx] - nd[b][s][idx]).mean()) for s in SEEDLER]
                d = ndm[a][idx] - ndm[b][idx]
                row[f"d_{a}-{b}"] = float(d.mean())
                row[f"d_{a}-{b}_seed"] = per
                row[f"d_{a}-{b}_ga"] = ga(boot_ort(d, rng))
                row[f"d_{a}-{b}_katki"] = float(d.sum() / N)
                row[f"d_{a}-{b}_pay"] = float(d.sum() / N / toplam[f"{a}-{b}"])
                row[f"d_{a}-{b}_hr"] = float((hrm[a][idx] - hrm[b][idx]).mean())
            satirlar.append(row)
    # çapraz: G kovası × geçmiş
    capraz = []
    for (g, h), idx in U.reset_index().groupby(["k_G", "k_gecmis"]).indices.items():
        idx = np.asarray(idx)
        d = ndm["L200"][idx] - ndm["L50"][idx]
        capraz.append({"k_G": g, "k_gecmis": h, "n": len(idx), "L50_ndcg": float(ndm["L50"][idx].mean()),
                       "L200_ndcg": float(ndm["L200"][idx].mean()), "d_L200-L50": float(d.mean()),
                       "d_L200-L50_ga": ga(boot_ort(d, rng)) if len(idx) >= 2 else None,
                       "katki": float(d.sum() / N)})

    # ---- birincil istatistik D (ön-kayıt §3)
    def D_ist(maske_grup, maske_evren, eksen_adi):
        d = ndm["L200"] - ndm["L50"]
        g0 = d[maske_grup & maske_evren]
        g1 = d[~maske_grup & maske_evren]
        b0, b1 = boot_ort(g0, rng), boot_ort(g1, rng)
        return {"evren": eksen_adi, "n_grup": int(len(g0)), "n_diger": int(len(g1)),
                "d_grup": float(g0.mean()), "d_diger": float(g1.mean()), "D": float(g0.mean() - g1.mean()),
                "D_ga": ga(b0 - b1), "grup_payi_toplam_d": float(g0.sum() / d[maske_evren].sum()),
                "grup_nufus_payi": float(len(g0) / maske_evren.sum())}
    ayni = (U["G"] == 0).values
    tum = np.ones(N, bool)
    gt50 = (U["gecmis_uzunlugu"] > 50).values
    D = D_ist(ayni, tum, "tüm kullanıcılar")
    D50 = D_ist(ayni, gt50, "geçmiş > 50")
    Dson = D_ist((U["G_son"] == 0).values, tum, "tüm kullanıcılar (G' ile, ikincil)")
    lo, hi = D["D_ga"]
    if hi < 0 and D["grup_payi_toplam_d"] > D["grup_nufus_payi"]:
        okuma = "P+ patlama adayıyla tutarlı: L200 kaybı aynı-saniye kovasında yoğunlaşıyor (nedensellik iddia edilmez)"
    elif lo > 0:
        okuma = "P−ters: kayıp patlama dışındaki kullanıcılarda yoğunlaşıyor"
    elif hi < 0:
        okuma = "P− (GA(D) üst < 0 ama pay koşulu sağlanmadı) — ön-kayıtlı P+ tanımına uymuyor"
    else:
        okuma = "P− patlama adayı desteklenmiyor: GA(D) 0'ı kapsıyor"
    lo5, hi5 = D50["D_ga"]
    ayristirma = ("patlama etkisi uzunluk bileşiminden ayrı (D_>50 aynı yönde, GA 0'ı dışlıyor)"
                  if (np.sign(D50["D"]) == np.sign(D["D"]) and (hi5 < 0 or lo5 > 0))
                  else "uzunlukla karışık / ayrıştırılamadı (D_>50 GA 0'ı kapsıyor ya da işaret farklı)")
    sonuc = {
        "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "etiket": "hakem sonrası, test sonrası ek kontrol (R13); DAMGASIZ ANALİZ; yalnız valid",
        "onkayit": {"dosya": "varyantlar/HAKEM_R13/BEKLENTI.md", "sha256": sha(WS / "varyantlar/HAKEM_R13/BEKLENTI.md")},
        "betik_sha256": sha(Path(__file__).resolve()), "girdi_sha256": girdiler,
        "bootstrap": {"B": B, "rng": RNG_SEED, "yontem": "kullanıcı metriği 3 seed üzerinden ortalanır; kova içinde "
                      "yüzdelik bootstrap; D için iki grup bağımsız yeniden örneklenir; seed varyansı GA'ya girmez"},
        "kimlik": kimlik, "toplam_d": toplam, "D_birincil": D, "D_gecmis_gt50": D50, "D_G_son": Dson,
        "okuma": okuma, "ayristirma_gecmis_gt50": ayristirma,
        "kova": satirlar, "capraz_G_x_gecmis": capraz,
        "tanim": {"G": "valid ham saniye − geçmişteki en büyük ham saniye (KRL-353/401 ile aynı)",
                  "G_son": "valid ham saniye − model girdisindeki son öğenin ham saniyesi (P1 float32 sırası)",
                  "kovalar": "ters <0 | aynı saniye 0 | (0,60] | (60,3600] | (3600,86400] | >86400 sn"},
    }
    (WS / "sonuclar/HAKEM_R13.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2, default=float),
                                               encoding="utf-8")
    flat = []
    for r in satirlar:
        f = {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}
        flat.append(f)
    pd.DataFrame(flat).to_csv(WS / "sonuclar/HAKEM_R13_kova.csv", index=False, float_format="%.6f")
    print(f"[r13] toplam Δ L200−L50 {toplam['L200-L50']:+.4f} | D {D['D']:+.4f} {np.round(D['D_ga'], 4).tolist()} "
          f"(aynı sn Δ {D['d_grup']:+.4f}, diğer {D['d_diger']:+.4f}, pay {D['grup_payi_toplam_d']:.2f} vs nüfus "
          f"{D['grup_nufus_payi']:.2f}) → {okuma}")
    print(f"[r13] >50: D {D50['D']:+.4f} {np.round(D50['D_ga'], 4).tolist()} → {ayristirma}")
    for r in satirlar:
        if r["eksen"] in ("k_G", "k_bag", "k_tum"):
            print(f"  {r['eksen']:<6} {r['kova']:<18} n={r['n']:<5} ebeveyn {r['ebeveyn_ndcg']:.4f} L50 {r['L50_ndcg']:.4f} "
                  f"L200 {r['L200_ndcg']:.4f} | Δ {r['d_L200-L50']:+.4f} {np.round(r['d_L200-L50_ga'], 4).tolist()} "
                  f"pay {r['d_L200-L50_pay']:+.2f} (nüfus {r['nufus_payi']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
