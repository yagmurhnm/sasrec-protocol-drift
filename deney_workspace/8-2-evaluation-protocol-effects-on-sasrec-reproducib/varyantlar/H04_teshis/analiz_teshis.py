#!/usr/bin/env python3
"""H04 KIRMIZI teşhisi — özet hesapları (YALNIZ OKUMA; eğitim/test yok). Girdi: teshis_puanla.py çıktıları
(cikti/puan_*.csv, ozet_*.json), runs/*/metrics.json ve h03_ayrinti.json epoch kayıtları.
Bulgu kartı kuralları (B-a/B-b/B-c) burada HESAPLANMAZ: kapı KIRMIZI, kart gereği yorumlanmaz.
Buradaki farklar ve GA'lar yalnız teşhis içindir (betimsel).

Çıktı: cikti/teshis_ozet.json ; stdout'a tablo.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
C = Path(__file__).resolve().parent / "cikti"
SEEDS = [42, 1234, 2020]
G = {s: f"H04_gru4rec_tam_s{s}" for s in SEEDS}
S = {s: f"baseline_L50_tam_s{s}" for s in SEEDS}
B, RNG = 10000, 20261014


def nd(r):
    r = np.asarray(r)
    return np.where(r < 10, 1.0 / np.log2(r + 2), 0.0)


def oku(run):
    d = pd.read_csv(C / f"puan_{run}.csv", dtype={"user_id": str, "hedef_item_id": str}).set_index("user_id").sort_index()
    d["nd_full"] = nd(d.sira_cpu); d["nd_mask"] = nd(d.sira_maskeli)
    d["hit_full"] = (d.sira_cpu < 10).astype(float); d["hit_mask"] = (d.sira_maskeli < 10).astype(float)
    return d


def ga(x, rng):
    n = len(x); idx = rng.integers(0, n, size=(B, n))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    out = {}
    dG = {s: oku(G[s]) for s in SEEDS}; dS = {s: oku(S[s]) for s in SEEDS}
    # K1: valid hedefleri 6 run'da birebir aynı
    ref = dG[42].hedef_item_id
    out["K1_hedef_ayni"] = {r: bool((d.hedef_item_id == ref).all() and (d.index == ref.index).all())
                            for r, d in list(zip([G[s] for s in SEEDS], dG.values())) + list(zip([S[s] for s in SEEDS], dS.values()))}
    # eski K3.5 maskeli CSV'leriyle (SASRec L50) tutarlılık
    tut = {}
    for s in SEEDS:
        p = WS / f"sonuclar/hata-analizi-betik/cikti/maskeli_{S[s]}.csv"
        if p.exists():
            e = pd.read_csv(p, dtype={"user_id": str}).set_index("user_id").sort_index()
            tut[S[s]] = {"sira_maskeli_ayni": bool((e.sira_maskeli == dS[s].sira_maskeli).all()),
                         "gecmis_top10_ayni": bool((e.gecmis_top10 == dS[s].gecmis_top10).all())}
    out["eski_maskeli_csv_tutarlilik"] = tut
    # seed tablosu
    tab = []
    for ad, dd in (("GRU4Rec", dG), ("SASRec_L50", dS)):
        for s in SEEDS:
            d = dd[s]
            tab.append({"model": ad, "seed": s, "full": d.nd_full.mean(), "maskeli": d.nd_mask.mean(),
                        "oran_mask_full": d.nd_mask.mean() / d.nd_full.mean(), "hit_full": d.hit_full.mean(),
                        "hit_mask": d.hit_mask.mean(), "h10": d.gecmis_top10.mean(), "gecmis_ustte_ort": d.gecmis_ustte.mean(),
                        "gecmis_ustte_medyan": d.gecmis_ustte.median(),
                        "top10_gecmis_ve_hedef_disi_oran": d.gecmis_top10.mean() / 10})
    T = pd.DataFrame(tab)
    out["seed_tablosu"] = T.round(6).to_dict(orient="records")
    agg = T.groupby("model")[["full", "maskeli", "oran_mask_full", "hit_full", "hit_mask", "h10", "gecmis_ustte_ort"]].agg(["mean", "std"])
    out["model_ozet"] = {m: {c: [round(float(agg.loc[m, (c, "mean")]), 6), round(float(agg.loc[m, (c, "std")]), 6)]
                             for c in ["full", "maskeli", "oran_mask_full", "hit_full", "hit_mask", "h10", "gecmis_ustte_ort"]}
                         for m in agg.index}
    # kullanıcı düzeyi (3 seed ortalaması) G − S, eşli yüzdelik bootstrap (betimsel, seed varyansı hariç)
    rng = np.random.default_rng(RNG)
    uG = {k: np.mean([dG[s][k].values for s in SEEDS], 0) for k in ("nd_full", "nd_mask", "hit_full", "hit_mask", "gecmis_top10")}
    uS = {k: np.mean([dS[s][k].values for s in SEEDS], 0) for k in ("nd_full", "nd_mask", "hit_full", "hit_mask", "gecmis_top10")}
    fark = {}
    for k in ("nd_full", "nd_mask", "hit_full", "hit_mask", "gecmis_top10"):
        x = uG[k] - uS[k]
        fark[k] = {"G_eksi_S": round(float(x.mean()), 6), "GA95": [round(v, 6) for v in ga(x, rng)]}
    # maske kazancı farkı: (G_mask − G_full) − (S_mask − S_full)
    x = (uG["nd_mask"] - uG["nd_full"]) - (uS["nd_mask"] - uS["nd_full"])
    fark["maske_kazanci_G_eksi_S"] = {"deger": round(float(x.mean()), 6), "GA95": [round(v, 6) for v in ga(x, rng)]}
    # seed çapraz çiftler
    fark["capraz_full"] = sorted(round(float(dG[i].nd_full.mean() - dS[j].nd_full.mean()), 4) for i in SEEDS for j in SEEDS)
    fark["capraz_mask"] = sorted(round(float(dG[i].nd_mask.mean() - dS[j].nd_mask.mean()), 4) for i in SEEDS for j in SEEDS)
    out["G_eksi_S"] = fark
    # geçmiş uzunluğu kovaları
    gl = dG[42].gecmis_uzunlugu.values
    kova = np.where(gl <= 50, "le50", np.where(gl <= 200, "51_200", "gt200"))
    kv = {}
    for k in ("le50", "51_200", "gt200"):
        m = kova == k
        kv[k] = {"n": int(m.sum()),
                 "G_full": round(float(uG["nd_full"][m].mean()), 4), "S_full": round(float(uS["nd_full"][m].mean()), 4),
                 "G_eksi_S_full": round(float((uG["nd_full"] - uS["nd_full"])[m].mean()), 4),
                 "G_mask": round(float(uG["nd_mask"][m].mean()), 4), "S_mask": round(float(uS["nd_mask"][m].mean()), 4),
                 "G_eksi_S_mask": round(float((uG["nd_mask"] - uS["nd_mask"])[m].mean()), 4),
                 "h10_G": round(float(uG["gecmis_top10"][m].mean()), 3), "h10_S": round(float(uS["gecmis_top10"][m].mean()), 3)}
    out["kovalar"] = kv
    # öğrenme eğrileri
    eg = {}
    for ad, runs, dosya in (("GRU4Rec", G, "metrics.json"), ("SASRec_L50", S, "h03_ayrinti.json")):
        for s in SEEDS:
            ek = json.loads((WS / f"runs/{runs[s]}/{dosya}").read_text(encoding="utf-8"))["epoch_kaydi"]
            v = np.array([e["valid_ndcg@10"] for e in ek]); kay = np.array([e["kayip"] for e in ek])
            rm = np.maximum.accumulate(v)
            best = int(v.argmax())
            son10 = v[-10:]
            eg[runs[s]] = {
                "toplam_epoch": len(v), "en_iyi_epoch": best, "en_iyi": round(float(v.max()), 4),
                "son10_ort": round(float(son10.mean()), 4), "en_iyi_eksi_son10_ort": round(float(v.max() - son10.mean()), 4),
                "ardisik_fark_sd": round(float(np.diff(v[-30:]).std(ddof=1)), 4),
                "kosan_maks@": {str(e): (round(float(rm[e]), 4) if e < len(v) else None) for e in (10, 20, 30, 33, 40, 50, 60)},
                "deger@": {str(e): (round(float(v[e]), 4) if e < len(v) else None) for e in (10, 20, 30, 33, 40, 50, 60)},
                "kayip_ilk_son": [float(kay[0]), float(kay[-1])],
                "son20_egim_ndcg_per_10ep": round(float(np.polyfit(np.arange(min(20, len(v))), v[-20:], 1)[0] * 10), 4),
            }
    out["ogrenme_egrisi"] = eg
    (C / "teshis_ozet.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
