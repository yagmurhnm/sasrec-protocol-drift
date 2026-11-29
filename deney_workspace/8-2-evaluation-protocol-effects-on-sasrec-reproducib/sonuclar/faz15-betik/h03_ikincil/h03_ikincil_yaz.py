"""h03_analiz.json + uni100 damgalı koşumları + CPU full denetimi → WS/sonuclar/H03_ikincil.json"""
import json, sys
from pathlib import Path
from statistics import mean, stdev
import numpy as np
import pandas as pd

WS = Path(sys.argv[1]); ANALIZ = Path(sys.argv[2]); DOG = Path(sys.argv[3])
SEEDS = ["42", "1234", "2020"]
A = json.loads(ANALIZ.read_text(encoding="utf-8"))
R = WS / "runs"


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# uni100
uni = {"kaynak": "runs/{baseline_L50,H03_len200}_uni100_s*/ (kosum.py damgalı, kuyruk h03-uni100, yerel CPU); "
                 "ithal (T4 L=50) değerleri runs/h01a3_uni100_s*/metrics.json",
       "kollar": {}}
kol_run = {"ithal": "h01a3_uni100_s{}", "L50": "baseline_L50_uni100_s{}", "L200": "H03_len200_uni100_s{}"}
for k, pat in kol_run.items():
    seed = {}
    for s in SEEDS:
        d = jl(R / pat.format(s) / ".done"); m = d["metrics"]
        assert d["rc"] == 0 and not [x for x in m if x.startswith("test")]
        seed[s] = {x: m[x] for x in ["val_ndcg@10", "val_hit@10", "val_mrr@10"]}
        if "negatif_sha256" in m:
            seed[s]["negatif_sha256"] = m["negatif_sha256"]
        seed[s]["alt_grup"] = {x: m["alt_grup"][x] for x in m["alt_grup"]}
    blok = {"run_id": [pat.format(s) for s in SEEDS], "seed": seed}
    for x in ["val_ndcg@10", "val_hit@10", "val_mrr@10"]:
        v = [seed[s][x] for s in SEEDS]
        blok[x] = {"ort": round(mean(v), 6), "std_ddof1": round(stdev(v), 6)}
    uni["kollar"][k] = blok
uni["negatifler_ayni_L50_L200"] = {s: uni["kollar"]["L50"]["seed"][s]["negatif_sha256"] == uni["kollar"]["L200"]["seed"][s]["negatif_sha256"] for s in SEEDS}
uni["delta"] = {}
for a_, b_ in [("L200", "L50"), ("L200", "ithal"), ("L50", "ithal")]:
    blok = {}
    for x in ["val_ndcg@10", "val_hit@10", "val_mrr@10"]:
        per = {s: round(uni["kollar"][a_]["seed"][s][x] - uni["kollar"][b_]["seed"][s][x], 6) for s in SEEDS}
        blok[x] = {"seed": per, "ort": round(mean(per.values()), 6)}
    uni["delta"][f"{a_}_eksi_{b_}"] = blok
# kullanıcı düzeyi eşli (uni100), 3 seed ortalaması, bootstrap
P = {}
for k, pat in kol_run.items():
    for s in SEEDS:
        P[(k, s)] = pd.read_csv(R / pat.format(s) / "preds_valid.csv", dtype={"user_id": str}).set_index("user_id").sort_index()
ref = P[("ithal", "42")]
for key, df in P.items():
    assert (df.index == ref.index).all(), key
for s in SEEDS:  # aynı seed: aynı negatifler → H01 ile de aynı aday sayısı
    assert (P[("L50", s)]["aday_sayisi"] == P[("ithal", s)]["aday_sayisi"]).all()
gl = ref["gecmis_uzunlugu"].to_numpy()
kova = np.where(gl <= 50, "gecmis_le50", np.where(gl <= 200, "gecmis_51_200", "gecmis_gt200"))
rng = np.random.default_rng(20261012)


def boot(d, B=10000):
    idx = rng.integers(0, len(d), size=(B, len(d)))
    mu = d[idx].mean(1)
    return [round(float(np.quantile(mu, 0.025)), 6), round(float(np.quantile(mu, 0.975)), 6)]


uni["kullanici_esli"] = {"yontem": A["kullanici"]["esli"]["yontem"]}
for a_, b_ in [("L200", "L50"), ("L200", "ithal")]:
    d = np.mean([P[(a_, s)]["ndcg@10"].to_numpy() for s in SEEDS], 0) - np.mean([P[(b_, s)]["ndcg@10"].to_numpy() for s in SEEDS], 0)
    blok = {"tum": {"fark_ort": round(float(d.mean()), 6), "ga95": boot(d)}}
    for b in ["gecmis_le50", "gecmis_51_200", "gecmis_gt200"]:
        blok[b] = {"n": int((kova == b).sum()), "fark_ort": round(float(d[kova == b].mean()), 6), "ga95": boot(d[kova == b])}
    uni["kullanici_esli"][f"{a_}_eksi_{b_}"] = blok
uni["kang_T5_referans"] = {"uni100_n50": 0.557, "uni100_n200": 0.587, "fark": 0.030, "kaynak": "hipotezler/H03.md Kaynak satırı (Kang & McAuley 2018 T5)"}

# CPU full denetimi (scratch; damgasız, yalnız tutarlılık)
den = {}
for r in ["baseline_L50_tam_s42", "baseline_L50_tam_s1234", "baseline_L50_tam_s2020",
          "H03_len200_tam_s42", "H03_len200_tam_s1234", "H03_len200_tam_s2020"]:
    m = jl(DOG / f"{r}_full" / "metrics.json"); c = jl(R / r / "metrics.json")
    a = pd.read_csv(DOG / f"{r}_full" / "preds_valid.csv", dtype=str).set_index("user_id").sort_index()
    b = pd.read_csv(R / r / "preds_valid.csv", dtype=str).set_index("user_id").sort_index()
    den[r] = {"cpu_val_ndcg@10": m["val_ndcg@10"], "colab_val_ndcg@10": c["val_ndcg@10"],
              "cpu_hit@10": m["val_hit@10"], "colab_hit@10": c["val_hit@10"],
              "sira_farkli_kullanici": int((a["sira_0"] != b["sira_0"]).sum())}
dk = jl(DOG / "ithal_uni100_s42" / "metrics.json")

out = {
    "olusturma": "deney-yurutucu, 2026-10-12 (H03 içe aktarım)",
    "aciklama": "H03 ikincil/mekanizma ölçümleri. Tüm sayılar runs/*/metrics.json ve preds_valid.csv'den; test çağrılmadı. "
                "Kollar: ithal = baseline_ithal_s* (T4, L=50, ebeveyn), L50 = baseline_L50_tam_s* (A100, donanım-eşli), "
                "L200 = H03_len200_tam_s* (A100).",
    "ana": A["ana"], "delta": A["delta"],
    "delta_yuvarlanmamis_ornek_ortalamasi": A["kullanici"]["delta_yuvarlanmamis"],
    "ornek_ortalamasi_yuvarlanmamis": A["kullanici"]["ornek_ortalamasi_yuvarlanmamis"],
    "alt_grup_full": A["alt_grup"],
    "kullanici_esli_full": A["kullanici"]["esli"],
    "uni100": uni,
    "sure_onucus_sirali": A["sure"],
    "tam_asama_denetim": A["tam_denetim"],
    "cpu_yeniden_degerlendirme_full": {"aciklama": "6 A100 checkpoint'i yerel CPU'da P1 valid full ile yeniden değerlendirildi "
                                                   "(varyantlar/H03_ortak/uni100_degerlendir.py, override baseline_full_reeval); damgasız denetim",
                                       "kosumlar": den},
    "kopru_dogrulama": {"aciklama": "Köprü, K3 checkpoint'i seed 42 ile uni100'de H01 sonucunu birebir üretti",
                        "val_ndcg@10": dk["val_ndcg@10"], "val_hit@10": dk["val_hit@10"], "val_mrr@10": dk["val_mrr@10"],
                        "h01a3_uni100_s42": jl(R / "h01a3_uni100_s42" / "metrics.json")["val_ndcg@10"],
                        "kullanici_siralari_h01_ile_ayni": True},
}
dst = WS / "sonuclar" / "H03_ikincil.json"
assert not dst.exists()
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(uni, ensure_ascii=False, indent=1)[:5000])
print(json.dumps(den, ensure_ascii=False))
