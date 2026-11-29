#!/usr/bin/env python3
"""sonuclar/HAKEM_R1{1,2,4}.json → tablo CSV'leri (yalnız biçim dönüşümü; yeni hesap yok).
revizyon_kontrol.py (Colab paketindeki sürüm) değiştirilmesin diye ayrı tutuldu.
Kullanım: python -I varyantlar/HAKEM_ortak/yerel/kova_csv.py   (DWS kökünden)"""
import json
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parents[3]
S = WS / "sonuclar"

r14 = json.loads((S / "HAKEM_R14.json").read_text(encoding="utf-8"))
rows = []
for kv, d in r14["kova"].items():
    for kol, v in d.items():
        if kol == "n":
            continue
        rows.append({"kova": kv, "n": d["n"], "kol": kol, "ndcg@10": v["ndcg@10"], "hit@10": v["hit@10"],
                     "ndcg_seed": json.dumps(v["ndcg_seed"])})
pd.DataFrame(rows).to_csv(S / "HAKEM_R14_kova.csv", index=False, float_format="%.6f")
rows = []
for grup in ("karsilastirma", "ek_karsilastirma"):
    for ad, c in r14[grup].items():
        rows.append({"grup": grup, "ad": ad, "x": c["x"], "y": c["y"], "kova": c["kova"], "n": c["n"], "fark": c["fark"],
                     "ga95_alt": c["ga95"][0], "ga95_ust": c["ga95"][1], "sinif": c["sinif"],
                     "seed": json.dumps(c["seed"]), "fark_hr": c["fark_hr"]})
pd.DataFrame(rows).to_csv(S / "HAKEM_R14_karsilastirma.csv", index=False, float_format="%.6f")

r12 = json.loads((S / "HAKEM_R12.json").read_text(encoding="utf-8"))
rows = []
for s, v in r12["seed"].items():
    r = {"seed": s, **{f"merdiven_{k}": x for k, x in v["merdiven"].items()},
         "kang_ndcg@10_sd5": v["kang_ndcg@10_sd5"], "kang_hit@10_ort5": v["kang_hit@10_ort5"],
         "kang_ndcg@10_kotumser_ort5": v["kang_ndcg@10_kotumser_ort5"], "analitik_E_ndcg@10": v["analitik"]["E_ndcg@10"],
         "analitik_z": v["analitik"]["z_5cekilis_ort"], "kang_gt_uni100": v["kang_gt_uni100"],
         "bagli_kullanici_ort": v["bagli_kullanici_ort"], "hedef_kopyali_kullanici_ort": v["hedef_kopyali_kullanici_ort"]}
    rows.append(r)
pd.DataFrame(rows).to_csv(S / "HAKEM_R12_seed.csv", index=False, float_format="%.6f")

r11 = json.loads((S / "HAKEM_R11.json").read_text(encoding="utf-8"))
rows = []
for prot, p in r11["protokol"].items():
    for met in ("ndcg@10", "hit@10"):
        for ms, h in p[met]["hucre"].items():
            for ns, v in h.items():
                rows.append({"protokol": prot, "metrik": met, "model_seed": ms, "neg_seed": ns, "ana": ms == ns, "deger": v})
pd.DataFrame(rows).to_csv(S / "HAKEM_R11_hucre.csv", index=False, float_format="%.6f")
print("yazıldı:", [p.name for p in sorted(S.glob("HAKEM_R1[124]_*.csv"))])
