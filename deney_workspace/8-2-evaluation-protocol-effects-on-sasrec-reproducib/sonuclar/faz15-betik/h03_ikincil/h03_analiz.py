"""H03 içe aktarım analizi (yalnız okuma; WS/runs ve WS/runs_kesik). Çıktı: JSON (argv[2])."""
import json, sys, math, glob, os
from pathlib import Path
from statistics import mean, stdev
from datetime import datetime
import numpy as np
import pandas as pd

WS = Path(sys.argv[1]); OUT = Path(sys.argv[2])
R = WS / "runs"
SEEDS = ["42", "1234", "2020"]
KOL = {"ithal": "baseline_ithal_s{}", "L50": "baseline_L50_tam_s{}", "L200": "H03_len200_tam_s{}"}
KOVA = ["gecmis_le50", "gecmis_51_200", "gecmis_gt200"]


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sd(v):
    return stdev(v) if len(v) > 1 else 0.0


res = {"kaynak": "WS/runs/{baseline_ithal,baseline_L50_tam,H03_len200_tam}_s*/{metrics.json,preds_valid.csv,h03_ayrinti.json}"}

# 1) Ana tablo (metrics.json = .done metrics; RecBole 4 ondalık)
ana = {}
for k, pat in KOL.items():
    for s in SEEDS:
        m = jl(R / pat.format(s) / "metrics.json")
        d = jl(R / pat.format(s) / ".done")
        assert d["rc"] == 0 and d["metrics"]["val_ndcg@10"] == m["val_ndcg@10"]
        assert not [x for x in m if x.startswith("test")]
        ana.setdefault(k, {})[s] = {x: m.get(x) for x in ["val_ndcg@10", "val_hit@10", "val_mrr@10", "en_iyi_epoch",
                                                          "toplam_epoch", "devam_sayisi", "param_sayisi", "tepe_bellek_mb",
                                                          "cihaz"]}
        ana[k][s]["alt_grup"] = m.get("alt_grup")
res["ana"] = {}
for k in KOL:
    blok = {"seed": {s: {x: ana[k][s][x] for x in ["val_ndcg@10", "val_hit@10", "val_mrr@10", "en_iyi_epoch",
                                                   "toplam_epoch", "devam_sayisi", "param_sayisi", "tepe_bellek_mb", "cihaz"]}
                     for s in SEEDS}}
    for x in ["val_ndcg@10", "val_hit@10", "val_mrr@10"]:
        v = [ana[k][s][x] for s in SEEDS]
        blok[x] = {"ort": round(mean(v), 6), "std_ddof1": round(sd(v), 6)}
    res["ana"][k] = blok
res["delta"] = {}
for a_, b_ in [("L200", "ithal"), ("L200", "L50"), ("L50", "ithal")]:
    blok = {}
    for x in ["val_ndcg@10", "val_hit@10", "val_mrr@10"]:
        per = {s: round(ana[a_][s][x] - ana[b_][s][x], 6) for s in SEEDS}
        blok[x] = {"seed": per, "ort": round(mean(per.values()), 6), "std_ddof1": round(sd(list(per.values())), 6)}
    res["delta"][f"{a_}_eksi_{b_}"] = blok

# 2) Alt grup (metrics.json alt_grup) seed ortalamaları ve farklar
alt = {}
for k in KOL:
    alt[k] = {}
    for b in KOVA:
        v = [ana[k][s]["alt_grup"][f"val_ndcg@10_{b}"] for s in SEEDS]
        alt[k][b] = {"seed": dict(zip(SEEDS, v)), "ort": round(mean(v), 6), "std_ddof1": round(sd(v), 6),
                     "n": ana[k]["42"]["alt_grup"][f"n_{b}"]}
for k in KOL:
    for s in SEEDS:
        for b in KOVA:
            assert ana[k][s]["alt_grup"][f"n_{b}"] == alt[k][b]["n"]
altfark = {}
for a_, b_ in [("L200", "L50"), ("L200", "ithal"), ("L50", "ithal")]:
    altfark[f"{a_}_eksi_{b_}"] = {b: {"seed": {s: round(alt[a_][b]["seed"][s] - alt[b_][b]["seed"][s], 6) for s in SEEDS},
                                      "ort": round(alt[a_][b]["ort"] - alt[b_][b]["ort"], 6)} for b in KOVA}
res["alt_grup"] = {"kova_tanimi": "gecmis_uzunlugu = kullanıcının tüm etkileşimi − 2 (valid hedefinden önceki geçmiş)",
                   "kollar": alt, "farklar": altfark}

# 3) Kullanıcı düzeyi (preds_valid.csv), eşli
P = {}
for k, pat in KOL.items():
    for s in SEEDS:
        df = pd.read_csv(R / pat.format(s) / "preds_valid.csv", dtype={"user_id": str, "hedef_item_id": str})
        df = df.set_index("user_id").sort_index()
        P[(k, s)] = df
ref = P[("ithal", "42")]
for key, df in P.items():
    assert (df.index == ref.index).all() and (df["hedef_item_id"] == ref["hedef_item_id"]).all(), key
    assert (df["gecmis_uzunlugu"] == ref["gecmis_uzunlugu"]).all(), key
L = {"L50": 50, "L200": 200, "ithal": 50}
uz = {}
for (k, s), df in P.items():
    uz[f"{k}_s{s}"] = int((df["girdi_uzunlugu"] != np.minimum(df["gecmis_uzunlugu"], L[k])).sum())
res["kullanici"] = {"n_kullanici": len(ref), "girdi_uzunlugu_tutarsiz": uz,
                    "ornek_ortalamasi_yuvarlanmamis": {f"{k}_s{s}": round(float(df["ndcg@10"].mean()), 6) for (k, s), df in P.items()}}
un = res["kullanici"]["ornek_ortalamasi_yuvarlanmamis"]
res["kullanici"]["delta_yuvarlanmamis"] = {
    f"{a_}_eksi_{b_}": round(mean(un[f"{a_}_s{s}"] for s in SEEDS) - mean(un[f"{b_}_s{s}"] for s in SEEDS), 6)
    for a_, b_ in [("L200", "ithal"), ("L200", "L50"), ("L50", "ithal")]}
gl = ref["gecmis_uzunlugu"].to_numpy()
kova_arr = np.where(gl <= 50, "gecmis_le50", np.where(gl <= 200, "gecmis_51_200", "gecmis_gt200"))
rng = np.random.default_rng(20261012)
B = 10000


def boot(d):
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    mu = d[idx].mean(1)
    return [round(float(np.quantile(mu, 0.025)), 6), round(float(np.quantile(mu, 0.975)), 6)]


ku = {"yontem": f"kullanıcı başına NDCG@10, her kolda 3 seed ortalaması; fark = kol A − kol B; %95 GA: kullanıcılar üzerinde "
               f"yüzdelik bootstrap, B={B}, rng seed 20261012 (seed varyansı bu GA'ya girmez)"}
for a_, b_ in [("L200", "L50"), ("L200", "ithal"), ("L50", "ithal")]:
    A = np.mean([P[(a_, s)]["ndcg@10"].to_numpy() for s in SEEDS], 0)
    Bm = np.mean([P[(b_, s)]["ndcg@10"].to_numpy() for s in SEEDS], 0)
    d = A - Bm
    blok = {"tum": {"n": int(len(d)), "fark_ort": round(float(d.mean()), 6), "ga95": boot(d)}}
    for b in KOVA:
        m_ = kova_arr == b
        blok[b] = {"n": int(m_.sum()), "fark_ort": round(float(d[m_].mean()), 6), "ga95": boot(d[m_])}
    # seed-eşli: aynı seed'in A ve B'si
    blok["seed_esli"] = {}
    for s in SEEDS:
        ds = P[(a_, s)]["ndcg@10"].to_numpy() - P[(b_, s)]["ndcg@10"].to_numpy()
        ha = P[(a_, s)]["hit@10"].to_numpy(); hb = P[(b_, s)]["hit@10"].to_numpy()
        blok["seed_esli"][s] = {"fark_ort": round(float(ds.mean()), 6),
                                **{f"fark_{b}": round(float(ds[kova_arr == b].mean()), 6) for b in KOVA},
                                "hit_kazanan_kullanici": int(((ha == 1) & (hb == 0)).sum()),
                                "hit_kaybeden_kullanici": int(((ha == 0) & (hb == 1)).sum())}
    ku[f"{a_}_eksi_{b_}"] = blok
# ayrıntılı geçmiş kovası (yalnız L200−L50), betimsel
ince = [(0, 50), (51, 100), (101, 200), (201, 400), (401, 10**6)]
A = np.mean([P[("L200", s)]["ndcg@10"].to_numpy() for s in SEEDS], 0)
Bm = np.mean([P[("L50", s)]["ndcg@10"].to_numpy() for s in SEEDS], 0)
ku["L200_eksi_L50_ince_kova"] = {f"{lo}-{hi if hi < 10**6 else 'ust'}": {
    "n": int(((gl >= lo) & (gl <= hi)).sum()),
    "L50_ort": round(float(Bm[(gl >= lo) & (gl <= hi)].mean()), 6),
    "L200_ort": round(float(A[(gl >= lo) & (gl <= hi)].mean()), 6),
    "fark_ort": round(float((A - Bm)[(gl >= lo) & (gl <= hi)].mean()), 6)} for lo, hi in ince}
res["kullanici"]["esli"] = ku

# 4) Süre (ön-uçuş, SIRALI, paralel=1) ve duman — tam aşama süreleri çekişmeli, yorumlanmaz
sure = {}
for rid in ["baseline_L50_duman_s2020", "H03_len200_duman_s2020", "baseline_kisa_onucus_s42", "baseline_kisa_onucus_s1234",
            "H03_len200_onucus_s42", "H03_len200_onucus_s1234"]:
    m = jl(R / rid / "metrics.json"); a = jl(R / rid / "h03_ayrinti.json"); d = jl(R / rid / ".done")
    sure[rid] = {"epoch_egitim_sn": [e["egitim_sn"] for e in a["epoch_kaydi"]], "epoch_sure_sn": m["epoch_sure_sn"],
                 "epoch_egitim_sn_ort": m["epoch_egitim_sn"], "tepe_bellek_mb": m["tepe_bellek_mb"],
                 "paralel": m["paralel_kosum"], "done_sure_sn": d["sure_sn"], "veri_kurulum_sn": a["veri_kurulum_sn"],
                 "val_ndcg@10": m["val_ndcg@10"]}
o2 = mean([sure[f"H03_len200_onucus_s{s}"]["epoch_egitim_sn_ort"] for s in ["42", "1234"]]) / \
     mean([sure[f"baseline_kisa_onucus_s{s}"]["epoch_egitim_sn_ort"] for s in ["42", "1234"]])
o1 = sure["H03_len200_duman_s2020"]["epoch_egitim_sn_ort"] / sure["baseline_L50_duman_s2020"]["epoch_egitim_sn_ort"]
t4 = jl(WS / "sonuclar/duman-h03-t4.json")["olcumler"]
res["sure"] = {"not": "Yalnız sıralı (paralel=1) duman ve ön-uçuş koşumları; tam aşamada 6 koşum aynı A100'de eşzamanlıydı.",
               "kosumlar": sure,
               "oran_L200_L50_epoch_egitim_onucus_A100": round(o2, 3),
               "oran_L200_L50_epoch_egitim_duman_A100": round(o1, 3),
               "oran_L200_L50_epoch_train_T4_duman": round(t4["200"]["epoch_train_s"] / t4["50"]["epoch_train_s"], 3),
               "kart_FLOP_modeli_oran": 5.4, "kart_Kang_T5_oran": 3.4}

# 5) Tam aşama: epoch kaydı bütünlüğü, config farkı, devam/kesik
tam = {}
for k in ["L50", "L200"]:
    for s in SEEDS:
        rid = KOL[k].format(s)
        a = jl(R / rid / "h03_ayrinti.json"); m = jl(R / rid / "metrics.json")
        ep = [e["epoch"] for e in a["epoch_kaydi"]]
        vs = [e["valid_ndcg@10"] for e in a["epoch_kaydi"]]
        best = int(np.argmax(vs))  # ilk maksimum (RecBole: yalnız kesin iyileşmede kaydeder)
        kes = sorted(glob.glob(str(WS / "runs_kesik" / f"{rid}_kesik*")))
        oturum = []
        for kd in kes:
            c = jl(Path(kd) / "config.json"); hb = jl(Path(kd) / ".heartbeat")
            n_ep = sum(1 for ln in open(Path(kd) / "stdout.log", encoding="utf-8") if ln.startswith("[h03] epoch"))
            oturum.append({"dizin": os.path.basename(kd), "baslangic": c["baslangic"], "son_heartbeat": hb["zaman"],
                           "kaydedilen_epoch": n_ep, "makine": c["makine"]})
        c = jl(R / rid / "config.json"); d = jl(R / rid / ".done")
        oturum.append({"dizin": f"runs/{rid}", "baslangic": c["baslangic"], "bitis": d["bitis"],
                       "kaydedilen_epoch": sum(1 for ln in open(R / rid / "stdout.log", encoding="utf-8") if ln.startswith("[h03] epoch")),
                       "makine": c["makine"]})
        tam[rid] = {"epoch_bitisik": ep == list(range(len(ep))), "toplam_epoch": len(ep),
                    "en_iyi_epoch_metrics": m["en_iyi_epoch"], "en_iyi_epoch_kayittan": best,
                    "en_iyi_valid_kayittan": vs[best], "val_ndcg@10": m["val_ndcg@10"],
                    "devam_sayisi": m["devam_sayisi"], "kesik_oturum_sayisi": len(kes),
                    "oturumlar": oturum, "cihazlar": a["cihazlar"], "tf32": a["tf32"],
                    "config_dict_yol_haric": {x: v for x, v in a["config_dict"].items() if x not in ("data_path", "checkpoint_dir")}}
cfg_fark = {}
for s in SEEDS:
    c50 = tam[KOL["L50"].format(s)]["config_dict_yol_haric"]; c200 = tam[KOL["L200"].format(s)]["config_dict_yol_haric"]
    cfg_fark[s] = sorted(x for x in set(c50) | set(c200) if c50.get(x) != c200.get(x))
res["tam_denetim"] = {"kosumlar": tam, "config_farki_L50_L200_seed_basina": cfg_fark}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: res[k] for k in ["ana", "delta"]}, ensure_ascii=False, indent=1))
print(json.dumps(res["alt_grup"]["farklar"], ensure_ascii=False))
print(json.dumps(res["kullanici"], ensure_ascii=False, indent=1)[:6000])
print(json.dumps(res["sure"], ensure_ascii=False)[:3000])
for rid, t in tam.items():
    print(rid, {x: t[x] for x in ["epoch_bitisik", "toplam_epoch", "en_iyi_epoch_metrics", "en_iyi_epoch_kayittan",
                                  "en_iyi_valid_kayittan", "val_ndcg@10", "devam_sayisi", "kesik_oturum_sayisi", "cihazlar", "tf32"]})
    for o in t["oturumlar"]:
        print("    ", o)
print("config farkı:", cfg_fark)
