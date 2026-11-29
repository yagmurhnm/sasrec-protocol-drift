#!/usr/bin/env python3
"""Faz 1.5 G1 analizi: L50/L200 (A100) ve ebeveyn (T4) için valid pop100 tablosu ve L200−L50 kullanıcı düzeyinde
eşli bootstrap. Yalnız mevcut damgalı run dosyalarını okur. Eğitim, değerlendirme ve test çağrısı yapmaz.

Makale için sonradan eklendi (deney-gelistirici, 2026-10-12). Onaylı kalem: G1.
Yöntem, koşumdan önce `sonuclar/faz15-betik/G1_G2_beklenti.md` dosyasına yazıldı. `H03_ikincil.json` içindeki
`kullanici_esli_full` yöntemiyle aynıdır: her kolda kullanıcı başına metriğin 3 seed ortalaması alınır, fark kol A − kol B
olarak hesaplanır ve kullanıcılar üzerinde yüzdelik bootstrap yapılır (B=10000, np.random.default_rng(20261012)). RNG
çağrı sırası sabittir: karşılaştırmalar [L200−L50, L200−ithal, L50−ithal] × metrikler [ndcg@10, hit@10, rr@10] × [tüm,
gecmis_le50, gecmis_51_200, gecmis_gt200].

Kullanım (workspace kökünden):  <venv>/bin/python sonuclar/faz15-betik/g1_pop100_analiz.py
Çıktı: sonuclar/G1_pop100.json, sonuclar/G1_pop100.md
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
R = WS / "runs"
SEEDS = ["42", "1234", "2020"]
KOL = {"ithal": "h01a3_pop100_s{}", "L50": "baseline_L50_pop100_s{}", "L200": "H03_len200_pop100_s{}"}
KOL_ACIKLAMA = {"ithal": "ebeveyn baseline_ithal (T4, L=50); H01 run'ları h01a3_pop100_s* (varyantlar/H01_ortak/degerlendir.py)",
                "L50": "baseline_L50_tam (A100, L=50, donanım-eşli kontrol); bu çalışma, Faz 1.5 G1",
                "L200": "H03_len200_tam (A100, L=200); bu çalışma, Faz 1.5 G1"}
MET = ["val_ndcg@10", "val_hit@10", "val_mrr@10"]
KUL_MET = {"val_ndcg@10": "ndcg@10", "val_hit@10": "hit@10", "val_mrr@10": "rr@10"}
KOVA = ["gecmis_le50", "gecmis_51_200", "gecmis_gt200"]
SINAMA = WS / "sonuclar/faz15-betik/sinama_ithal_pop100_s42"


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    rng = np.random.default_rng(20261012)
    out = {"olusturma_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "olusturan": "deney-gelistirici, Faz 1.5 G1 (makale için sonradan eklendi)",
           "aciklama": ("Valid pop100 (RecBole 1.2.1 RepeatableSampler; popülerlik tüm veriden sayılır, yalnız hedef dışlanır, "
                        "örnekleme yerine koyarak yapılır; varyantlar/H01_pop100/NOT.md). Yeniden eğitim yok. Mühürlü "
                        "checkpoint'ler yerel CPU'da yalnız valid ile değerlendirildi. Test çağrılmadı."),
           "beklenti_dosyasi": {"yol": "sonuclar/faz15-betik/G1_G2_beklenti.md",
                                "sha256": sha256(WS / "sonuclar/faz15-betik/G1_G2_beklenti.md")},
           "kollar": {}, "denetim": {}, "delta": {}, "kullanici_esli": {}}

    # ---- Kollar ----------------------------------------------------------------------------------
    met, preds = {}, {}
    for k, pat in KOL.items():
        seed = {}
        for s in SEEDS:
            rd = R / pat.format(s)
            d, m = jl(rd / ".done"), jl(rd / "metrics.json")
            assert d["rc"] == 0 and d["metrics_var"] and d["metrics"]["val_ndcg@10"] == m["val_ndcg@10"], rd
            assert not [x for x in m if x.startswith("test")], rd
            assert m["degerlendirme_mod"] == "pop100", rd
            met[(k, s)] = m
            seed[s] = {x: m[x] for x in MET}
            seed[s].update({"ort_aday_sayisi": m["ort_aday_sayisi"], "negatif_sha256": m.get("negatif_sha256"),
                            "sure_sn": d["sure_sn"], "run_id": pat.format(s)})
            preds[(k, s)] = pd.read_csv(rd / "preds_valid.csv", dtype={"user_id": str}).set_index("user_id").sort_index()
        blok = {"aciklama": KOL_ACIKLAMA[k], "run_id": [pat.format(s) for s in SEEDS], "seed": seed}
        for x in MET:
            v = [seed[s][x] for s in SEEDS]
            blok[x] = {"ort": round(mean(v), 6), "std_ddof1": round(stdev(v), 6)}
        out["kollar"][k] = blok

    # ---- Denetimler (P) ---------------------------------------------------------------------------
    ref = preds[("ithal", "42")]
    for key, df in preds.items():
        assert (df.index == ref.index).all() and len(df) == 6040, key
    den = {"n_kullanici": int(len(ref))}
    den["negatif_sha256_L50_eq_L200"] = {s: met[("L50", s)]["negatif_sha256"] == met[("L200", s)]["negatif_sha256"] for s in SEEDS}
    den["negatif_sha256_seedler_farkli"] = len({met[("L50", s)]["negatif_sha256"] for s in SEEDS}) == 3
    # ithal (H01 köprüsü) negatif özeti yazmıyor → kullanıcı başına aday sayısı eşitliği ile denetlenir
    den["aday_sayisi_kullanici_bazinda_ithal_eq_L50_eq_L200"] = {
        s: bool((preds[("L50", s)]["aday_sayisi"] == preds[("ithal", s)]["aday_sayisi"]).all()
                and (preds[("L200", s)]["aday_sayisi"] == preds[("ithal", s)]["aday_sayisi"]).all()) for s in SEEDS}
    den["uzunluk_tutarsiz"] = {f"{k}_s{s}": met[(k, s)].get("uzunluk_tutarsiz") for k in ("L50", "L200") for s in SEEDS}
    den["kullanici_bazli_fark_max"] = max(abs(met[(k, s)]["val_ndcg@10_kullanici_bazli"] - met[(k, s)]["val_ndcg@10"])
                                          for k in KOL for s in SEEDS)
    # Sınama: aynı köprü (uni100_degerlendir.py) + pop100 override ile ebeveyn s42 → h01a3_pop100_s42
    sm = jl(SINAMA / "metrics.json")
    sp = pd.read_csv(SINAMA / "preds_valid.csv", dtype={"user_id": str}).set_index("user_id").sort_index()
    den["sinama_ebeveyn_s42"] = {
        "aciklama": ("varyantlar/H03_ortak/uni100_degerlendir.py --ckpt rakip/checkpoints/seed_42/SASRec-best.pth "
                     "--cfg rakip/checkpoints/seed_42/SASRec-last.pth --override varyantlar/H01_pop100/override.yaml "
                     "--muhur sonuclar/muhurlu/MUHUR.json --seed 42 (scratch çıktısı; kopya: sonuclar/faz15-betik/"
                     "sinama_ithal_pop100_s42/)"),
        "sinama": {x: sm[x] for x in MET}, "h01a3_pop100_s42": {x: met[("ithal", "42")][x] for x in MET},
        "metrikler_esit": all(sm[x] == met[("ithal", "42")][x] for x in MET),
        "sira_0_esit_kullanici": int((sp["sira_0"] == ref["sira_0"]).sum()),
        "aday_sayisi_esit_kullanici": int((sp["aday_sayisi"] == ref["aday_sayisi"]).sum()),
        "ort_aday_sayisi": [sm["ort_aday_sayisi"], met[("ithal", "42")]["ort_aday_sayisi"]],
        "negatif_sha256": sm["negatif_sha256"],
        "negatif_sha256_eq_L50_s42": sm["negatif_sha256"] == met[("L50", "42")]["negatif_sha256"],
    }
    out["denetim"] = den

    # ---- Seed bazında farklar ------------------------------------------------------------------------
    for a_, b_ in [("L200", "L50"), ("L200", "ithal"), ("L50", "ithal")]:
        blok = {}
        for x in MET:
            per = {s: round(met[(a_, s)][x] - met[(b_, s)][x], 6) for s in SEEDS}
            blok[x] = {"seed": per, "ort": round(mean(per.values()), 6), "std_ddof1": round(stdev(per.values()), 6)}
        out["delta"][f"{a_}_eksi_{b_}"] = blok

    # ---- Kullanıcı düzeyi eşli bootstrap ---------------------------------------------------------------
    gl = ref["gecmis_uzunlugu"].to_numpy()
    kova = np.where(gl <= 50, "gecmis_le50", np.where(gl <= 200, "gecmis_51_200", "gecmis_gt200"))

    def boot(d, B=10000):
        idx = rng.integers(0, len(d), size=(B, len(d)))
        mu = d[idx].mean(1)
        return [round(float(np.quantile(mu, 0.025)), 6), round(float(np.quantile(mu, 0.975)), 6)]

    out["kullanici_esli"]["yontem"] = ("kullanıcı başına metrik, her kolda 3 seed ortalaması; fark = kol A − kol B; %95 GA: "
                                       "kullanıcılar üzerinde yüzdelik bootstrap, B=10000, rng seed 20261012 (seed varyansı "
                                       "bu GA'ya girmez). H03_ikincil.json kullanici_esli_full ile aynı yöntem.")
    for a_, b_ in [("L200", "L50"), ("L200", "ithal"), ("L50", "ithal")]:
        kb = {}
        for x in MET:
            c = KUL_MET[x]
            d = (np.mean([preds[(a_, s)][c].to_numpy() for s in SEEDS], 0)
                 - np.mean([preds[(b_, s)][c].to_numpy() for s in SEEDS], 0))
            mb = {"tum": {"n": int(len(d)), "fark_ort": round(float(d.mean()), 6), "ga95": boot(d)}}
            for b in KOVA:
                mb[b] = {"n": int((kova == b).sum()), "fark_ort": round(float(d[kova == b].mean()), 6), "ga95": boot(d[kova == b])}
            kb[x] = mb
        # hit kazanan/kaybeden (seed bazında)
        kb["seed_esli_hit"] = {s: {"kazanan": int(((preds[(a_, s)]["hit@10"] == 1) & (preds[(b_, s)]["hit@10"] == 0)).sum()),
                                   "kaybeden": int(((preds[(a_, s)]["hit@10"] == 0) & (preds[(b_, s)]["hit@10"] == 1)).sum())}
                               for s in SEEDS}
        out["kullanici_esli"][f"{a_}_eksi_{b_}"] = kb

    # ---- Bağlam: aynı checkpoint çiftinde diğer protokoller (H03_ikincil.json) ----------------------------
    h3 = jl(WS / "sonuclar/H03_ikincil.json")
    out["baglam_diger_protokoller_L200_eksi_L50"] = {
        "kaynak": "sonuclar/H03_ikincil.json",
        "full": {"seed_ort_val_ndcg@10": h3["delta"]["L200_eksi_L50"]["val_ndcg@10"]["ort"],
                 "kullanici_esli": h3["kullanici_esli_full"]["L200_eksi_L50"]["tum"]},
        "uni100": {"seed_ort_val_ndcg@10": h3["uni100"]["delta"]["L200_eksi_L50"]["val_ndcg@10"]["ort"],
                   "kullanici_esli": h3["uni100"]["kullanici_esli"]["L200_eksi_L50"]["tum"]},
        "pop100": {"seed_ort_val_ndcg@10": out["delta"]["L200_eksi_L50"]["val_ndcg@10"]["ort"],
                   "kullanici_esli": out["kullanici_esli"]["L200_eksi_L50"]["val_ndcg@10"]["tum"]},
    }

    # ---- Ön-kayıtlı beklenti denetimi (E) -----------------------------------------------------------------
    full = {("L50", s): jl(R / f"baseline_L50_tam_s{s}/metrics.json")["val_ndcg@10"] for s in SEEDS}
    full.update({("L200", s): jl(R / f"H03_len200_tam_s{s}/metrics.json")["val_ndcg@10"] for s in SEEDS})
    full.update({("ithal", s): jl(R / f"h01a3_full_s{s}/metrics.json")["val_ndcg@10"] for s in SEEDS})
    uni = {("L50", s): jl(R / f"baseline_L50_uni100_s{s}/metrics.json")["val_ndcg@10"] for s in SEEDS}
    uni.update({("L200", s): jl(R / f"H03_len200_uni100_s{s}/metrics.json")["val_ndcg@10"] for s in SEEDS})
    uni.update({("ithal", s): jl(R / f"h01a3_uni100_s{s}/metrics.json")["val_ndcg@10"] for s in SEEDS})
    l50 = out["kollar"]["L50"]["val_ndcg@10"]["ort"]
    dl = out["delta"]["L200_eksi_L50"]["val_ndcg@10"]["ort"]
    out["beklenti_denetimi"] = {
        "E1_L50_pop100_ort_[0.465,0.500]": {"deger": l50, "tuttu": 0.465 <= l50 <= 0.500},
        "E2_L200-L50_pop100_ort_[-0.010,+0.005]": {"deger": dl, "tuttu": -0.010 <= dl <= 0.005},
        "E3_full<pop100<uni100_her_kol_seed": {"tuttu": all(full[(k, s)] < met[(k, s)]["val_ndcg@10"] < uni[(k, s)]
                                                            for k in KOL for s in SEEDS)},
        "E4_HR>=NDCG>=MRR": {"tuttu": all(met[(k, s)]["val_hit@10"] >= met[(k, s)]["val_ndcg@10"] >= met[(k, s)]["val_mrr@10"]
                                           for k in KOL for s in SEEDS)},
    }
    (WS / "sonuclar/G1_pop100.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- MD -------------------------------------------------------------------------------------------------
    K = out["kollar"]
    L = ["# G1: valid pop100 (ebeveyn T4 L50, A100 L50, A100 L200)\n",
         f"*Üretim {out['olusturma_utc']} · `sonuclar/faz15-betik/g1_pop100_analiz.py` · makale için sonradan eklendi "
         "(deney-gelistirici, Faz 1.5 G1). Yalnız valid. Yeniden eğitim yok, test yok. Ayrıntı: `sonuclar/G1_pop100.json`.*\n",
         "Protokol: RecBole 1.2.1 `pop100` (popülerlik tüm veriden sayılır, yalnız hedef dışlanır, yerine koyarak örnekleme; "
         "`varyantlar/H01_pop100/NOT.md`). Köprü: `varyantlar/H03_ortak/uni100_degerlendir.py` + "
         "`varyantlar/H01_pop100/override.yaml` (ikisi de değiştirilmedi).\n",
         "## Tablo (seed başına ve ortalama ± std, ddof=1)\n",
         "| kol | run'lar | NDCG@10 s42 / s1234 / s2020 | NDCG@10 | HR@10 | MRR@10 |", "|---|---|---|---|---|---|"]
    for k in KOL:
        b = K[k]
        L.append(f"| {k} | `{KOL[k].format('*')}` | " + " / ".join(f"{b['seed'][s]['val_ndcg@10']:.4f}" for s in SEEDS) + " | "
                 + " | ".join(f"{b[x]['ort']:.4f} ± {b[x]['std_ddof1']:.4f}" for x in MET) + " |")
    L.append("\nKollar: ithal = ebeveyn `baseline_ithal_s*` (T4, L=50; değerler H01 run'larından). L50 = `baseline_L50_tam_s*` "
             "(A100, L=50, donanım-eşli kontrol). L200 = `H03_len200_tam_s*` (A100, L=200).\n")
    L.append("## L200 − L50 (ve ebeveyne göre) farklar\n")
    L.append("| karşılaştırma | metrik | seed farkları (42/1234/2020) | seed ort. | kullanıcı-eşli fark | %95 GA (bootstrap, B=10k) |")
    L.append("|---|---|---|---|---|---|")
    for c in ["L200_eksi_L50", "L200_eksi_ithal", "L50_eksi_ithal"]:
        for x in MET:
            dd, ke = out["delta"][c][x], out["kullanici_esli"][c][x]["tum"]
            L.append(f"| {c.replace('_eksi_', ' − ')} | {x[4:]} | " + " / ".join(f"{dd['seed'][s]:+.4f}" for s in SEEDS)
                     + f" | {dd['ort']:+.4f} | {ke['fark_ort']:+.4f} | [{ke['ga95'][0]:+.4f}, {ke['ga95'][1]:+.4f}] |")
    L.append("\n**L200 − L50, NDCG@10, geçmiş kovalarına göre (kullanıcı-eşli):**\n")
    L.append("| kova | n | fark | %95 GA |")
    L.append("|---|---|---|---|")
    for b in KOVA:
        v = out["kullanici_esli"]["L200_eksi_L50"]["val_ndcg@10"][b]
        L.append(f"| {b} | {v['n']} | {v['fark_ort']:+.4f} | [{v['ga95'][0]:+.4f}, {v['ga95'][1]:+.4f}] |")
    bg = out["baglam_diger_protokoller_L200_eksi_L50"]
    L.append("\n**Aynı checkpoint çiftinde L200 − L50 NDCG@10, protokole göre (kullanıcı-eşli fark [%95 GA]):**\n")
    L.append("| protokol | seed ort. | kullanıcı-eşli | %95 GA |")
    L.append("|---|---|---|---|")
    for p in ["full", "pop100", "uni100"]:
        v = bg[p]
        L.append(f"| {p} | {v['seed_ort_val_ndcg@10']:+.4f} | {v['kullanici_esli']['fark_ort']:+.4f} | "
                 f"[{v['kullanici_esli']['ga95'][0]:+.4f}, {v['kullanici_esli']['ga95'][1]:+.4f}] |")
    L.append("\nfull ve uni100 satırları `sonuclar/H03_ikincil.json`'dan alındı (aynı yöntem, aynı bootstrap tohumu; "
             "her dosyada RNG sırası kendine aittir).\n")
    s_ = den["sinama_ebeveyn_s42"]
    L.append("## Sınama ve mekanik denetimler\n")
    L.append(f"- **Sınama (G1 kapısı):** aynı köprü ve pop100 override'ı ile ebeveyn s42 değerlendirildi: NDCG@10 "
             f"{s_['sinama']['val_ndcg@10']}, HR@10 {s_['sinama']['val_hit@10']}, MRR@10 {s_['sinama']['val_mrr@10']}. "
             f"`h01a3_pop100_s42` değerleri {s_['h01a3_pop100_s42']['val_ndcg@10']} / {s_['h01a3_pop100_s42']['val_hit@10']} / "
             f"{s_['h01a3_pop100_s42']['val_mrr@10']}. Metrikler eşit: {s_['metrikler_esit']}. Kullanıcı başına `sira_0` "
             f"{s_['sira_0_esit_kullanici']}/6040 ve `aday_sayisi` {s_['aday_sayisi_esit_kullanici']}/6040 eşit. "
             f"Negatif özeti L50 s42 ile aynı: {s_['negatif_sha256_eq_L50_s42']}.")
    L.append(f"- Negatifler aynı seed'de L50 ve L200 arasında aynı (sha256): {den['negatif_sha256_L50_eq_L200']}. Seed'ler arasında "
             f"farklı: {den['negatif_sha256_seedler_farkli']}. Kullanıcı başına aday sayısı ithal = L50 = L200: "
             f"{den['aday_sayisi_kullanici_bazinda_ithal_eq_L50_eq_L200']}. Üç kol, seed başına aynı negatif kümesini görüyor.")
    L.append(f"- `uzunluk_tutarsiz`: {den['uzunluk_tutarsiz']}. Kullanıcı bazında yeniden hesap ile RecBole arasındaki en büyük fark: "
             f"{den['kullanici_bazli_fark_max']:.1e} (köprü eşiği 1e-4).")
    L.append("\n## Ön-kayıtlı beklentiler (G1_G2_beklenti.md)\n")
    for k, v in out["beklenti_denetimi"].items():
        L.append(f"- {k}: {'TUTTU' if v['tuttu'] else 'TUTMADI'}" + (f" (değer {v['deger']:+.4f})" if "deger" in v else ""))
    L.append("\n## Koşumlar\n")
    L.append("| run | rc | süre (s) | ort. aday | negatif sha256 (ilk 16) |")
    L.append("|---|---|---|---|---|")
    for k in KOL:
        for s in SEEDS:
            v = K[k]["seed"][s]
            L.append(f"| {v['run_id']} | 0 | {v['sure_sn']} | {v['ort_aday_sayisi']} | {v['negatif_sha256'][:16] if v['negatif_sha256'] else '— (H01 köprüsü yazmıyor)'} |")
    L.append("\nSüre notu: `H03_len200_pop100_s42` (1552.7 s), paralel K5 test değerlendirmesiyle aynı CPU'yu paylaştı. "
             "İki torch süreci vardı, her biri 27 iş parçacıklıydı ve makinede 11 çekirdek var. Aynı iş tek başına "
             "koşunca s1234 ve s2020'de 214–218 s sürdü. Süreler zamanlama iddiası için kullanılmaz. Metrik değerleri "
             "deterministiktir ve CPU paylaşımından etkilenmez.")
    (WS / "sonuclar/G1_pop100.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({"kollar": {k: {x: K[k][x] for x in MET} for k in KOL}, "delta_L200_L50": out["delta"]["L200_eksi_L50"],
                      "esli_L200_L50_ndcg": out["kullanici_esli"]["L200_eksi_L50"]["val_ndcg@10"]["tum"],
                      "beklenti": out["beklenti_denetimi"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
