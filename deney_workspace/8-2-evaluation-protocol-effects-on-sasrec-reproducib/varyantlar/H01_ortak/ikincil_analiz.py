#!/usr/bin/env python3
"""H01 ikincil metrikleri (kart "Yan etkiler / izlenecek ikincil metrikler"): seed başına oranlar, seed sıralaması,
kullanıcı düzeyinde sıra kayması (full sıra > 500 iken örneklenmiş modda top-10), hedef popülerlik çeyreği ve
geçmiş uzunluğu kırılımı. Girdi: aşama-3 run'larının metrics.json + preds_valid.csv. Yalnız VALIDATION.
Çıktı: sonuclar/H01_ikincil.json (yalnız ölçüm, yorum yok)."""
import csv, json, sys
from pathlib import Path
WS = Path(__file__).resolve().parents[2]
A = sys.argv[1] if len(sys.argv) > 1 else "3"
SEEDS, MODS = ["42", "1234", "2020"], ["full", "uni100", "pop100"]
M, P = {}, {}
for m in MODS:
    for s in SEEDS:
        rd = WS / "runs" / f"h01a{A}_{m}_s{s}"
        M[m, s] = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        with open(rd / "preds_valid.csv", encoding="utf-8") as f:
            P[m, s] = {r["user_id"]: r for r in csv.DictReader(f)}
out = {"asama": A, "run_ids": {f"{m}_s{s}": f"h01a{A}_{m}_s{s}" for m in MODS for s in SEEDS}, "seed": {}, "ozet": {}}
for s in SEEDS:
    d = {}
    for k in ["val_ndcg@10", "val_hit@10", "val_mrr@10"]:
        for m in MODS:
            d[f"{m}_{k}"] = M[m, s][k]
        for m in ["uni100", "pop100"]:
            d[f"oran_{m}_full_{k}"] = round(M[m, s][k] / M["full", s][k], 4)
    for m in ["uni100", "pop100"]:
        fu, sm = P["full", s], P[m, s]
        assert set(fu) == set(sm)
        d[f"kayma_{m}"] = {
            "full_sira_gt500_ve_{}_top10".format(m): sum(1 for u in fu if int(fu[u]["sira_0"]) >= 500 and int(sm[u]["sira_0"]) < 10),
            "full_sira_gt500": sum(1 for u in fu if int(fu[u]["sira_0"]) >= 500),
            "full_top10_degil_ve_{}_top10".format(m): sum(1 for u in fu if int(fu[u]["sira_0"]) >= 10 and int(sm[u]["sira_0"]) < 10),
            "full_top10_ve_{}_top10_degil".format(m): sum(1 for u in fu if int(fu[u]["sira_0"]) < 10 and int(sm[u]["sira_0"]) >= 10),
        }
    for m in MODS:
        d[f"alt_grup_{m}"] = {k: v for k, v in M[m, s]["alt_grup"].items() if k.startswith("val_")}
    for m in ["uni100", "pop100"]:
        d[f"alt_grup_fark_{m}_eksi_full"] = {k: round(M[m, s]["alt_grup"][k] - M["full", s]["alt_grup"][k], 6)
                                             for k in M[m, s]["alt_grup"] if k.startswith("val_")}
        d[f"neg_tani_{m}"] = {k: M[m, s].get(k) for k in ["neg_gecmiste_oran", "kullanici_gecmiste_neg_var_oran", "neg_tekrar_oran", "ort_aday_sayisi"]}
    out["seed"][s] = d
for m in MODS:
    sira = sorted(SEEDS, key=lambda s: -M[m, s]["val_ndcg@10"])
    out["ozet"][f"seed_sirasi_ndcg_{m}"] = sira
out["ozet"]["seed_sirasi_full_uni100_ayni"] = out["ozet"]["seed_sirasi_ndcg_full"] == out["ozet"]["seed_sirasi_ndcg_uni100"]
out["ozet"]["seed_sirasi_full_pop100_ayni"] = out["ozet"]["seed_sirasi_ndcg_full"] == out["ozet"]["seed_sirasi_ndcg_pop100"]
from statistics import mean, stdev
for m in ["uni100", "pop100"]:
    r = [out["seed"][s][f"oran_{m}_full_val_ndcg@10"] for s in SEEDS]
    out["ozet"][f"oran_{m}_full_ndcg_seedler"] = r
    out["ozet"][f"oran_{m}_full_ndcg_ort_degerlerin_orani"] = round(mean(M[m, s]["val_ndcg@10"] for s in SEEDS) / mean(M["full", s]["val_ndcg@10"] for s in SEEDS), 4)
p = WS / "sonuclar" / "H01_ikincil.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out["ozet"], ensure_ascii=False, indent=1))
for s in SEEDS:
    d = out["seed"][s]
    print(s, {k: v for k, v in d.items() if k.startswith("oran_") and "ndcg" in k}, d["kayma_uni100"], d["kayma_pop100"])
    print("   fark uni-full", d["alt_grup_fark_uni100_eksi_full"]); print("   fark pop-full", d["alt_grup_fark_pop100_eksi_full"])
    print("   neg uni", d["neg_tani_uni100"], "pop", d["neg_tani_pop100"])
print("yazıldı:", p)
