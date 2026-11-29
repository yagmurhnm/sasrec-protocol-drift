#!/usr/bin/env python3
"""K5 ikinci test açılışı (H02_P2) analizi. kos.sh bittikten SONRA koşulur; yeni değerlendirme yapmaz, yalnız damgalı
koşumları ve preds dosyalarını okur.

  python varyantlar/K5_test_H02/analiz.py              # WS kökünden; çıktılar sonuclar/ altına
  python varyantlar/K5_test_H02/analiz.py --ws <kök> --cikti <dizin>   # (sınama için)

Üretir (sonuclar/leaderboard-test.{md,csv} ve test-acilis.{md,json}'a DOKUNMAZ):
  sonuclar/leaderboard-test-h02.csv : koşum başına satır (yalnız rc=0 + metrics_var damgalı)
  sonuclar/leaderboard-test-h02.md  : ana tablo (örnek-ort resmî + kullanıcı-ort), P1 ebeveyn test ile betimsel fark
                                      (bağımsız kullanıcı bootstrap), işaret dönüşü ve ayrıştırma (test + valid, her
                                      protokol), valid↔test, merdiven, negatif sha, RecBole birleşik vs örnek başına,
                                      kimlik kapısı, geçmiş kovaları
  sonuclar/test-acilis-h02.json     : tüm sayılar
  sonuclar/test-acilis-h02.md       : ikinci açılış beyanı + özet
Bootstrap: H02_ikincil (faz15-betik/h02_ikincil/analiz3.py) ile aynı yöntem: B=10,000, rng 20261012 (her protokol ve faz
için yeniden başlatılır), birim kullanıcı (P2 kullanıcı kümelemeli, örnek-ort = Σ/Σ); P2 − P1 GA'sı bağımsız (farklı
değerlendirme kümeleri), sabit-popülasyon bileşeni eşli. Örnek/kullanıcı metriği önce 3 seed üzerinden ortalanır.
GA seed varyansını içermez.
"""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd

SEEDLER = (42, 1234, 2020)
PROT = ("full", "maskeli", "pop100", "uni100")
METR = ("ndcg@10", "hit@10", "mrr@10")
B, RNG = 10000, 20261012
KOLON = {"ndcg@10": "ndcg@10", "hit@10": "hit@10", "mrr@10": "rr@10"}


def nd(r):
    return (1.0 / math.log2(r + 2)) if r < 10 else 0.0


def sira_metr(r):
    r = np.asarray(r)
    return {"ndcg@10": np.where(r < 10, 1.0 / np.log2(r + 2.0), 0.0), "hit@10": (r < 10).astype(float),
            "mrr@10": np.where(r < 10, 1.0 / (r + 1.0), 0.0)}


def ozet(xs):
    xs = list(xs)
    return [float(mean(xs)), float(stdev(xs)) if len(xs) > 1 else float("nan"), len(xs)]


def f4(x):
    return f"{x:.4f}"


def pm(o):
    return f"{o[0]:.4f} ± {o[1]:.4f}"


def ga(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def gas(g):
    return f"[{g[0]:+.4f}, {g[1]:+.4f}]"


def kapsar(g):
    return "evet" if g[0] <= 0 <= g[1] else "hayır"


class Analiz:
    def __init__(self, ws: Path):
        self.ws = ws

    # ---------------- okuma ----------------
    def p2_oku(self):
        sat, eksik = {}, []
        for p in PROT:
            for s in SEEDLER:
                rid = f"H02_P2-test_{p}_s{s}"
                d = self.ws / "runs" / rid
                if not (d / ".done").exists():
                    eksik.append([rid, "damga yok"]); continue
                j = json.loads((d / ".done").read_text(encoding="utf-8"))
                if j.get("rc") != 0 or not j.get("metrics_var"):
                    eksik.append([rid, f"rc={j.get('rc')}"]); continue
                sat[(p, s)] = {"run_id": rid, "m": j["metrics"], "sure": j.get("sure_sn"), "bitis": j.get("bitis"),
                               "tani": json.loads((d / "test_tani.json").read_text(encoding="utf-8")),
                               "cfg": json.loads((d / "config.json").read_text(encoding="utf-8"))}
        return sat, eksik

    def p2_ornek(self, p, faz):
        """(user, item) indeksli örnek metrikleri, 3 seed ortalaması; kullanıcı vektörü."""
        dfs = []
        for s in SEEDLER:
            df = pd.read_csv(self.ws / "runs" / f"H02_P2-test_{p}_s{s}" / f"preds_{faz}.csv",
                             dtype={"user_id": str, "hedef_item_id": str})
            df = df.set_index(["user_id", "hedef_item_id"])[[KOLON[m] for m in METR] + ["ornek_oncesi_gecmis_uzunlugu"]]
            dfs.append(df)
        idx = dfs[0].index
        for d in dfs[1:]:
            assert set(d.index) == set(idx), f"{p} {faz}: seed'ler arası örnek kümesi farklı"
        out = {m: np.mean([d.loc[idx, KOLON[m]].to_numpy() for d in dfs], axis=0) for m in METR}
        out["user"] = np.array([u for u, _ in idx])
        out["gecmis"] = dfs[0].loc[idx, "ornek_oncesi_gecmis_uzunlugu"].to_numpy()
        out["seed"] = {s: {m: d.loc[idx, KOLON[m]].to_numpy() for m in METR} for s, d in zip(SEEDLER, dfs)}
        return out

    def p1_kullanici(self, p, faz):
        """P1 ebeveyn (baseline_ithal) kullanıcı başına metrik, 3 seed ortalaması (user_id → değer)."""
        cols = {m: [] for m in METR}
        for s in SEEDLER:
            if faz == "test":
                df = pd.read_csv(self.ws / "runs" / f"baseline_ithal-test_{p}_s{s}" / "preds_test.csv", dtype={"user_id": str})
                r = df["sira_0"].to_numpy()
            elif p == "full":
                df = pd.read_csv(self.ws / "runs" / f"baseline_ithal_s{s}" / "preds_valid.csv", dtype={"user_id": str})
                r = df["sira_0"].to_numpy()
            elif p == "maskeli":
                df = pd.read_csv(self.ws / f"sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s{s}.csv", dtype={"user_id": str})
                r = df["sira_maskeli"].to_numpy()
            else:
                df = pd.read_csv(self.ws / "runs" / f"h01a3_{p}_s{s}" / "preds_valid.csv", dtype={"user_id": str})
                r = df["sira_0"].to_numpy()
            mm = sira_metr(r)
            for m in METR:
                cols[m].append(pd.Series(mm[m], index=df["user_id"].to_numpy(), name=s))
        return {m: pd.concat(cols[m], axis=1).mean(1) for m in METR}

    # ---------------- karşılaştırma ----------------
    def karsilastir(self, p, faz, m):
        o = self.p2_ornek(p, faz)
        p1 = self.p1_kullanici(p, faz)[m]
        x, users = o[m], o["user"]
        uid = sorted(set(users), key=int)
        uix = {u: k for k, u in enumerate(uid)}
        ui = np.array([uix[u] for u in users])
        U = len(uid)
        u_sum = np.bincount(ui, weights=x, minlength=U)
        u_cnt = np.bincount(ui, minlength=U).astype(float)
        u_mean = u_sum / u_cnt
        p1_users = sorted(p1.index, key=int)
        p1v = p1.loc[p1_users].to_numpy()
        p1_ix = {u: k for k, u in enumerate(p1_users)}
        ortak = np.array([p1_ix[u] for u in uid])
        N1 = len(p1v)
        rng = np.random.default_rng(RNG)
        bs_o, bs_k, bs_p1, bs_e = np.empty(B), np.empty(B), np.empty(B), np.empty(B)
        for a in range(0, B, 1000):
            idx = rng.integers(0, U, (1000, U))
            bs_o[a:a + 1000] = u_sum[idx].sum(1) / u_cnt[idx].sum(1)
            bs_k[a:a + 1000] = u_mean[idx].mean(1)
        for a in range(0, B, 1000):
            bs_p1[a:a + 1000] = p1v[rng.integers(0, N1, (1000, N1))].mean(1)
        for a in range(0, B, 1000):
            idx = rng.integers(0, U, (1000, U))
            bs_e[a:a + 1000] = u_mean[idx].mean(1) - p1v[ortak[idx]].mean(1)
        p2o, p2k, p1m = float(u_sum.sum() / u_cnt.sum()), float(u_mean.mean()), float(p1v.mean())
        p1alt = float(p1v[ortak].mean())
        # seed başına (aynı seed P2 − P1), örnek ve kullanıcı ortalaması
        seed = {}
        for s in SEEDLER:
            xs = o["seed"][s][m]
            us = np.bincount(ui, weights=xs, minlength=U) / u_cnt
            seed[str(s)] = {"ornek": float(xs.mean()), "kullanici": float(us.mean())}
        g = o["gecmis"]
        kova = {ad: {"n_ornek": int(mk.sum()), "ornek_ort": float(x[mk].mean())}
                for ad, mk in (("le50", g <= 50), ("51_200", (g > 50) & (g <= 200)), ("gt200", g > 200)) if mk.sum()}
        cnt = u_cnt.astype(int)
        srt = np.sort(cnt)[::-1]
        return {
            "n_ornek": int(len(x)), "n_kullanici": U, "P1_n_kullanici": N1,
            "P2_ornek_ort": p2o, "P2_ornek_ort_GA95": ga(bs_o), "P2_kullanici_ort": p2k, "P2_kullanici_ort_GA95": ga(bs_k),
            "P1_kullanici_ort": p1m, "P1_GA95": ga(bs_p1),
            "delta_ornek": p2o - p1m, "delta_ornek_GA95_bagimsiz": ga(bs_o - bs_p1),
            "delta_kullanici": p2k - p1m, "delta_kullanici_GA95_bagimsiz": ga(bs_k - bs_p1),
            "isaret_donuyor": bool(np.sign(p2o - p1m) != np.sign(p2k - p1m)),
            "ayristirma": {"toplam": p2o - p1m, "agirlik": p2o - p2k, "sabit_populasyon": p2k - p1alt,
                           "sabit_populasyon_GA95_esli": ga(bs_e), "populasyon": p1alt - p1m,
                           "P1_ayni_kullanicilar": p1alt, "P1_diger_kullanicilar": float(np.delete(p1v, ortak).mean())},
            "seed": seed,
            "ornek_dagilimi": {"min_q25_medyan_ort_q75_maks": [int(cnt.min()), float(np.percentile(cnt, 25)), float(np.median(cnt)),
                                                               round(float(cnt.mean()), 2), float(np.percentile(cnt, 75)), int(cnt.max())],
                               "en_aktif_%10_payi": round(float(srt[:math.ceil(U * 0.1)].sum() / cnt.sum()), 4),
                               "tek_ornekli_kullanici": int((cnt == 1).sum())},
            "gecmis_kovasi": kova,
        }

    # ---------------- ana ----------------
    def calis(self, cikti: Path):
        sat, eksik = self.p2_oku()
        if eksik:
            print(f"EKSİK/BAŞARISIZ koşum var, analiz yapılmadı: {eksik}")
            return 2
        ws = self.ws
        t1 = json.loads((ws / "sonuclar/test-acilis.json").read_text(encoding="utf-8"))
        p1m = {p: {m: ozet(json.loads((ws / "runs" / f"baseline_ithal-test_{p}_s{s}/metrics.json").read_text(encoding="utf-8"))[f"test_{m}"]
                           for s in SEEDLER) for m in METR} for p in PROT}
        out = {"olusturma": datetime.now().isoformat(timespec="seconds"), "eksik": eksik,
               "ana": {}, "p1_ebeveyn_test": p1m, "karsilastirma": {"test": {}, "valid": {}}, "valid_test": {},
               "merdiven": {}, "negatif": {}, "recbole_birlesik": {}, "kimlik_kapisi": {}, "checkpoint": {},
               "_bootstrap": {"B": B, "rng_seed": RNG, "birim": "kullanıcı (P2 kullanıcı kümelemeli, örnek-ort = Σ/Σ); P2−P1 bağımsız; sabit popülasyon eşli"}}

        # leaderboard-test-h02.csv
        cikti.mkdir(parents=True, exist_ok=True)
        with open(cikti / "leaderboard-test-h02.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run_id", "kol", "bolme", "protokol", "seed", "test_ndcg@10", "test_hit@10", "test_mrr@10",
                        "test_ndcg@10_kullanici_ort", "test_hit@10_kullanici_ort", "test_mrr@10_kullanici_ort",
                        "test_n_ornek", "test_n_kullanici", "test_ndcg@10_recbole_birlesik",
                        "valid_ndcg@10_ayni_protokol", "valid_ndcg@10_kullanici_ort_ayni_protokol", "kimlik_kapisi",
                        "ebeveyn", "checkpoint_sha256", "negatif_sha256", "sure_sn"])
            for p in PROT:
                for s in SEEDLER:
                    r = sat[(p, s)]; m = r["m"]
                    w.writerow([r["run_id"], "H02_P2", "P2_TO_RS811", p, s, m["test_ndcg@10"], m["test_hit@10"], m["test_mrr@10"],
                                m["test_ndcg@10_kullanici_ort"], m["test_hit@10_kullanici_ort"], m["test_mrr@10_kullanici_ort"],
                                m["test_n_ornek"], m["test_n_kullanici"], m.get("test_ndcg@10_recbole_birlesik", ""),
                                round(m["kontrol_valid_ndcg@10"], 6), m["kontrol_valid_ndcg@10_kullanici_ort"], m["kimlik_kapisi"],
                                r["cfg"]["ebeveyn"], r["tani"]["checkpoint"]["sha256"], m.get("negatif_sha256", ""), r["sure"]])

        # ana tablo
        for p in PROT:
            v = [sat[(p, s)]["m"] for s in SEEDLER]
            a = {}
            for mt in METR:
                a[mt] = {"test_ornek": ozet(x[f"test_{mt}"] for x in v),
                         "test_kullanici": ozet(x[f"test_{mt}_kullanici_ort"] for x in v),
                         "valid_ornek": ozet(x[f"kontrol_valid_{mt}"] for x in v),
                         "valid_kullanici": ozet(x[f"kontrol_valid_{mt}_kullanici_ort"] for x in v),
                         "seed_test_ornek": {str(s): x[f"test_{mt}"] for s, x in zip(SEEDLER, v)}}
                if p in ("pop100", "uni100"):
                    a[mt]["test_recbole_birlesik"] = ozet(x[f"test_{mt}_recbole_birlesik"] for x in v)
                    a[mt]["valid_recbole_birlesik"] = ozet(x[f"kontrol_valid_{mt}_recbole_birlesik"] for x in v)
            a["n_ornek"], a["n_kullanici"] = v[0]["test_n_ornek"], v[0]["test_n_kullanici"]
            a["alt_grup_seed"] = {str(s): x["alt_grup"] for s, x in zip(SEEDLER, v)}
            if p in ("full", "maskeli"):
                a["hedef_gecmiste_n"] = [x.get("hedef_gecmiste_n") for x in v]
            else:
                a["ort_negatif_gecmiste"] = [x.get("ort_negatif_gecmiste") for x in v]
            out["ana"][p] = a

        # karşılaştırmalar (test + valid, her protokol, her metrik)
        for faz in ("test", "valid"):
            for p in PROT:
                out["karsilastirma"][faz][p] = {mt: self.karsilastir(p, faz, mt) for mt in METR}
                print(f"[analiz] {faz} {p} tamam", flush=True)
        h02i = json.loads((ws / "sonuclar/H02_ikincil.json").read_text(encoding="utf-8"))
        vk = out["karsilastirma"]["valid"]["full"]["ndcg@10"]
        out["valid_full_H02_ikincil_ile"] = {
            "P2_ornek_ort": [round(vk["P2_ornek_ort"], 6), h02i["ana"]["P2_ornek_ort_3seed_yuvarlanmamis"]],
            "P2_kullanici_ort": [round(vk["P2_kullanici_ort"], 6), h02i["ana"]["P2_kullanici_ort_3seed"]],
            "ayristirma_agirlik": [round(vk["ayristirma"]["agirlik"], 6), h02i["ayristirma_betimsel"]["agirlik_ornek_vs_kullanici"]],
            "ayristirma_sabit": [round(vk["ayristirma"]["sabit_populasyon"], 6), h02i["ayristirma_betimsel"]["bolme_sabit_populasyon"]],
            "ayristirma_populasyon": [round(vk["ayristirma"]["populasyon"], 6), h02i["ayristirma_betimsel"]["populasyon"]]}

        # valid ↔ test
        for p in PROT:
            vt = {}
            for mt in METR:
                ct, cv = out["karsilastirma"]["test"][p][mt], out["karsilastirma"]["valid"][p][mt]
                vt[mt] = {"P2_test_bolu_valid_ornek": ct["P2_ornek_ort"] / cv["P2_ornek_ort"],
                          "P2_test_bolu_valid_kullanici": ct["P2_kullanici_ort"] / cv["P2_kullanici_ort"],
                          "P1_test_bolu_valid": ct["P1_kullanici_ort"] / cv["P1_kullanici_ort"],
                          "delta_ornek_valid_test": [cv["delta_ornek"], ct["delta_ornek"]],
                          "delta_kullanici_valid_test": [cv["delta_kullanici"], ct["delta_kullanici"]],
                          "isaret_ornek_korunuyor": bool(np.sign(cv["delta_ornek"]) == np.sign(ct["delta_ornek"])),
                          "isaret_kullanici_korunuyor": bool(np.sign(cv["delta_kullanici"]) == np.sign(ct["delta_kullanici"])),
                          "isaret_donusu_valid_test": [cv["isaret_donuyor"], ct["isaret_donuyor"]]}
            out["valid_test"][p] = vt

        # merdiven (seed başına protokol/full)
        for p in ("maskeli", "pop100", "uni100"):
            for mt in METR:
                for birim, anah in (("ornek", f"test_{mt}"), ("kullanici", f"test_{mt}_kullanici_ort")):
                    out["merdiven"][f"{mt}|{p}/full|test|{birim}"] = ozet(sat[(p, s)]["m"][anah] / sat[("full", s)]["m"][anah] for s in SEEDLER)
                vanah = (f"kontrol_valid_{mt}", f"kontrol_valid_{mt}_kullanici_ort")
                for birim, anah in zip(("ornek", "kullanici"), vanah):
                    out["merdiven"][f"{mt}|{p}/full|valid|{birim}"] = ozet(sat[(p, s)]["m"][anah] / sat[("full", s)]["m"][anah] for s in SEEDLER)
            for k in ("test", "valid"):
                out["merdiven"][f"P1|ndcg@10|{p}/full|{k}"] = t1["merdiven"].get(f"baseline_ithal|{p}/full|{k}")

        # negatif sha
        for p in ("pop100", "uni100"):
            for s in SEEDLER:
                tn = sat[(p, s)]["tani"]["negatif_sha256"]
                out["negatif"][f"{p}|{s}"] = tn
            out["negatif"][f"{p}|seedler_farkli_test"] = len({out["negatif"][f"{p}|{s}"]["test"] for s in SEEDLER}) == 3
        # RecBole birleşik vs örnek başına
        for p in ("pop100", "uni100"):
            out["recbole_birlesik"][p] = {mt: {f: {"ornek": out["ana"][p][mt][f"{f}_ornek"], "recbole_birlesik": out["ana"][p][mt][f"{f}_recbole_birlesik"]}
                                               for f in ("test", "valid")} for mt in METR}
        # kimlik kapısı + checkpoint
        for s in SEEDLER:
            k = json.loads((ws / f"varyantlar/K5_test_H02/kapi/kimlik_kapisi_s{s}.json").read_text(encoding="utf-8"))["kapi"]
            out["kimlik_kapisi"][str(s)] = {"gecti": k["gecti"], "tolerans_olcum": k.get("tolerans_olcum"),
                                            "kosum_ici": {p: sat[(p, s)]["m"]["kimlik_kapisi"] for p in PROT}}
            c = sat[("full", s)]["tani"]["checkpoint"]
            out["checkpoint"][str(s)] = {"best": c["yol"], "sha256": c["sha256"], "cfg": c["cfg_kaynagi"], "cfg_sha256": c["cfg_sha256"],
                                         "en_iyi_epoch": c["en_iyi_epoch"],
                                         "ayni_sha_4_protokol": len({sat[(p, s)]["tani"]["checkpoint"]["sha256"] for p in PROT}) == 1}
        bas = min(r["cfg"]["baslangic"] for r in sat.values())
        bit = max(r["bitis"] for r in sat.values())
        out["acilis_zamani"] = {"ilk_baslangic": bas, "son_bitis": bit,
                                "toplam_kosum_sn": round(sum(r["sure"] for r in sat.values()), 1)}
        out["config_farki"] = {f"{p}|{s}": list(sat[(p, s)]["tani"]["config_farki_yol_cihaz_haric"]) for p in PROT for s in SEEDLER}

        (cikti / "test-acilis-h02.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        self.md_leaderboard(out, cikti)
        self.md_beyan(out, cikti, sat)
        return 0

    # ---------------- md: leaderboard-test-h02 ----------------
    def md_leaderboard(self, o, cikti):
        md = ["# Leaderboard — TEST, H02_P2 (K5 ikinci test açılışı, ayrı beyan)\n",
              f"*Üretim: {o['olusturma']} · `varyantlar/K5_test_H02/analiz.py` · kaynak: `runs/H02_P2-test_*_s*/` (yalnız rc=0 damgalı). "
              "İlk açılışın `leaderboard-test.md`'si ayrıdır ve değişmedi. P2 ayrı bölme protokolüdür; P1 ebeveyn olamaz, "
              "P1 sütunları yalnız betimsel.*\n",
              "## 1. Ana tablo — test, ort ± std (ddof=1), n=3 seed\n",
              "Örnek-ort (resmî) = test örnekleri üzerinden ortalama. Kullanıcı-ort = önce kullanıcı içinde, sonra kullanıcılar arası. "
              "pop100/uni100'de örnek başına değer ana değerdir (her hedef kendi girdi dizisiyle kendi 100 negatifine karşı; "
              "kullanıcı onayı 2026-10-13). RecBole 1.2.1'in kullanıcı-birleşik satır çıktısı §6'da.\n",
              "| Protokol | NDCG@10 örnek | HR@10 örnek | MRR@10 örnek | NDCG@10 kullanıcı | HR@10 kullanıcı | MRR@10 kullanıcı | n örnek / kullanıcı | valid NDCG@10 örnek / kullanıcı (aynı protokol) | P1 ebeveyn test NDCG@10 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p in PROT:
            a = o["ana"][p]
            md.append(f"| {p} | {pm(a['ndcg@10']['test_ornek'])} | {pm(a['hit@10']['test_ornek'])} | {pm(a['mrr@10']['test_ornek'])} | "
                      f"{pm(a['ndcg@10']['test_kullanici'])} | {pm(a['hit@10']['test_kullanici'])} | {pm(a['mrr@10']['test_kullanici'])} | "
                      f"{a['n_ornek']:,} / {a['n_kullanici']:,} | {f4(a['ndcg@10']['valid_ornek'][0])} / {f4(a['ndcg@10']['valid_kullanici'][0])} | "
                      f"{pm(o['p1_ebeveyn_test'][p]['ndcg@10'])} |")
        md.append("\nSeed değerleri (test NDCG@10 örnek-ort, s42/s1234/s2020): " + "; ".join(
            f"{p} " + " / ".join(f4(v) for v in o["ana"][p]["ndcg@10"]["seed_test_ornek"].values()) for p in PROT) + "\n")

        md.append("## 2. P2 − P1 ebeveyn (test, betimsel) ve işaret dönüşü\n")
        md.append("Δ_örnek = P2 örnek-ort − P1. Δ_kullanıcı = P2 kullanıcı-ort − P1. P1 kullanıcı başına tek hedef olduğundan "
                  "örnek-ort ile kullanıcı-ort P1'de aynıdır. GA: bağımsız kullanıcı bootstrap, iki farklı değerlendirme kümesi. "
                  f"B={B}, rng {RNG}. Seed varyansı dahil değil. Değerler kullanıcı/örnek düzeyi dosyalardan 3 seed ortalamasıyla yeniden hesaplandı.\n")
        md.append("| Faz | Protokol | Metrik | P2 örnek-ort | P2 kullanıcı-ort | P1 | Δ_örnek [%95 GA] | Δ_kullanıcı [%95 GA] | İşaret dönüyor |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for faz in ("test", "valid"):
            for p in PROT:
                for mt in METR:
                    c = o["karsilastirma"][faz][p][mt]
                    md.append(f"| {faz} | {p} | {mt} | {f4(c['P2_ornek_ort'])} | {f4(c['P2_kullanici_ort'])} | {f4(c['P1_kullanici_ort'])} | "
                              f"{c['delta_ornek']:+.4f} {gas(c['delta_ornek_GA95_bagimsiz'])} | {c['delta_kullanici']:+.4f} {gas(c['delta_kullanici_GA95_bagimsiz'])} | "
                              f"{'EVET' if c['isaret_donuyor'] else 'hayır'} |")
        md.append("\nSeed başına (aynı seed P2 − P1 resmî), NDCG@10 örnek / kullanıcı:\n")
        for faz in ("test", "valid"):
            for p in PROT:
                c = o["karsilastirma"][faz][p]["ndcg@10"]
                md.append(f"- {faz} {p}: " + "; ".join(f"s{s} {v['ornek']:.4f} / {v['kullanici']:.4f}" for s, v in c["seed"].items()))
        md.append("\n## 3. Betimsel ayrıştırma (NDCG@10; post-hoc, toplamsal özdeşlik; valid'deki H02_ikincil yöntemi)\n")
        md.append("Δ_örnek = ağırlık [P2 örnek-ort − P2 kullanıcı-ort] + sabit popülasyon [P2 kullanıcı-ort − aynı kullanıcılar P1] "
                  "+ popülasyon [aynı kullanıcılar P1 − tüm P1]. Sabit popülasyon GA'sı eşli kullanıcı bootstrap.\n")
        md.append("| Faz | Protokol | toplam | ağırlık | sabit popülasyon [%95 GA eşli] | popülasyon | P1 aynı kullanıcılar / diğer |")
        md.append("|---|---|---|---|---|---|---|")
        for faz in ("test", "valid"):
            for p in PROT:
                d = o["karsilastirma"][faz][p]["ndcg@10"]["ayristirma"]
                md.append(f"| {faz} | {p} | {d['toplam']:+.4f} | {d['agirlik']:+.4f} | {d['sabit_populasyon']:+.4f} {gas(d['sabit_populasyon_GA95_esli'])} | "
                          f"{d['populasyon']:+.4f} | {f4(d['P1_ayni_kullanicilar'])} / {f4(d['P1_diger_kullanicilar'])} |")
        h = o["valid_full_H02_ikincil_ile"]
        md.append("\nValid full satırı H02_ikincil ile denetim ([bu betik, H02_ikincil]): " + "; ".join(f"{k} {v}" for k, v in h.items()) + "\n")
        md.append("Kullanıcı / örnek dağılımı (test): " + "; ".join(
            f"{p}: {o['karsilastirma']['test'][p]['ndcg@10']['ornek_dagilimi']}" for p in ("full",)) + "\n")

        md.append("## 4. Valid ↔ test tutarlılığı (NDCG@10)\n")
        md.append("| Protokol | P2 test/valid örnek | P2 test/valid kullanıcı | P1 test/valid | Δ_örnek valid → test | Δ_kullanıcı valid → test | işaret korunuyor (örnek/kullanıcı) | işaret dönüşü valid / test |")
        md.append("|---|---|---|---|---|---|---|---|")
        for p in PROT:
            v = o["valid_test"][p]["ndcg@10"]
            md.append(f"| {p} | {v['P2_test_bolu_valid_ornek']:.3f} | {v['P2_test_bolu_valid_kullanici']:.3f} | {v['P1_test_bolu_valid']:.3f} | "
                      f"{v['delta_ornek_valid_test'][0]:+.4f} → {v['delta_ornek_valid_test'][1]:+.4f} | "
                      f"{v['delta_kullanici_valid_test'][0]:+.4f} → {v['delta_kullanici_valid_test'][1]:+.4f} | "
                      f"{'evet' if v['isaret_ornek_korunuyor'] else 'HAYIR'}/{'evet' if v['isaret_kullanici_korunuyor'] else 'HAYIR'} | "
                      f"{'evet' if v['isaret_donusu_valid_test'][0] else 'hayır'} / {'evet' if v['isaret_donusu_valid_test'][1] else 'hayır'} |")

        md.append("\n## 5. Protokol merdiveni (NDCG@10, seed başına protokol/full, ort ± std)\n")
        md.append("| Oran | P2 test örnek | P2 test kullanıcı | P2 valid örnek | P2 valid kullanıcı | P1 test (ilk açılış) | P1 valid |")
        md.append("|---|---|---|---|---|---|---|")
        for p in ("maskeli", "pop100", "uni100"):
            g = lambda k: o["merdiven"][k]
            p1t, p1v = g(f"P1|ndcg@10|{p}/full|test"), g(f"P1|ndcg@10|{p}/full|valid")
            md.append(f"| {p}/full | ×{g(f'ndcg@10|{p}/full|test|ornek')[0]:.3f} ± {g(f'ndcg@10|{p}/full|test|ornek')[1]:.3f} | "
                      f"×{g(f'ndcg@10|{p}/full|test|kullanici')[0]:.3f} ± {g(f'ndcg@10|{p}/full|test|kullanici')[1]:.3f} | "
                      f"×{g(f'ndcg@10|{p}/full|valid|ornek')[0]:.3f} | ×{g(f'ndcg@10|{p}/full|valid|kullanici')[0]:.3f} | "
                      f"×{p1t[0]:.3f} ± {p1t[1]:.3f} | ×{p1v[0]:.3f} |")
        md.append("\nHR@10 ve MRR@10 merdivenleri `test-acilis-h02.json` → `merdiven`.\n")

        md.append("## 6. Örneklenmiş protokoller: örnek başına (ana) vs RecBole 1.2.1 kullanıcı-birleşik satır\n")
        md.append("RecBole `NegSampleEvalDataLoader` P2'de bir kullanıcının bütün örneklerini tek satıra yazar: çok pozitifli, farklı girdi "
                  "dizilerinden gelen skorlar, en çok m×100 negatif. P1'de kullanıcı başına tek örnek olduğu için iki değer aynıdır.\n")
        md.append("| Protokol | Faz | NDCG@10 örnek | NDCG@10 RecBole birleşik | HR@10 örnek | HR@10 RecBole birleşik | MRR@10 örnek | MRR@10 RecBole birleşik |")
        md.append("|---|---|---|---|---|---|---|---|")
        for p in ("pop100", "uni100"):
            for f in ("test", "valid"):
                r = o["recbole_birlesik"][p]
                md.append(f"| {p} | {f} | " + " | ".join(f"{pm(r[mt][f]['ornek'])} | {pm(r[mt][f]['recbole_birlesik'])}" for mt in METR) + " |")
        md.append("\n## 7. Negatifler, kimlik kapısı, checkpoint\n")
        for p in ("pop100", "uni100"):
            md.append(f"- {p} test negatif sha256 (ilk 16): " + ", ".join(f"s{s} {o['negatif'][f'{p}|{s}']['test'][:16]}…" for s in SEEDLER)
                      + f"; seed'ler arası farklı: {o['negatif'][f'{p}|seedler_farkli_test']}")
        for s, k in o["kimlik_kapisi"].items():
            md.append(f"- s{s} kimlik kapısı: önceden {k['gecti']} {k['tolerans_olcum']}; koşum içi (1 = geçti, −1 = örneklenmiş, kapı ayrı) {k['kosum_ici']}")
        for s, c in o["checkpoint"].items():
            md.append(f"- s{s} `{c['best']}` sha256 `{c['sha256']}` (en iyi epoch {c['en_iyi_epoch']}; 4 protokolde aynı sha: {c['ayni_sha_4_protokol']})")
        md.append("\n## 8. Geçmiş kovaları (test, NDCG@10 örnek-ort; örnek anındaki geçmiş = RecBole sırasında örnekten önceki etkileşim sayısı)\n")
        md.append("| Protokol | ≤50 | 51–200 | >200 |")
        md.append("|---|---|---|---|")
        for p in PROT:
            k = o["karsilastirma"]["test"][p]["ndcg@10"]["gecmis_kovasi"]
            md.append(f"| {p} | " + " | ".join(f"{k[a]['ornek_ort']:.4f} (n={k[a]['n_ornek']:,})" if a in k else "—" for a in ("le50", "51_200", "gt200")) + " |")
        (cikti / "leaderboard-test-h02.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------------- md: test-acilis-h02 ----------------
    def md_beyan(self, o, cikti, sat):
        az = o["acilis_zamani"]
        md = ["# K5 ikinci test açılışı: H02_P2 (ayrı beyan)\n",
              f"*deney-yurutucu (K5 modu) · ilk koşum başlangıcı {az['ilk_baslangic']}, son damga {az['son_bitis']} (yerel saat) · "
              "yerel CPU, yeniden eğitim yok · üretim `varyantlar/K5_test_H02/analiz.py`*\n",
              "## 1. İkinci açılış beyanı\n",
              "- **Bu, test kilidinin ikinci açılışıdır.** İlk açılış (2026-10-12T22:53:04 → 2026-10-13T00:23:13, `sonuclar/test-acilis.md`) "
              "36 koşumdu: baseline_ithal, baseline_L50, H03_len200. H02_P2 o açılışta yoktu. Tam aşama checkpoint'leri yerelde değildi ve "
              "talimat anında kart n=2'ydi (`test-acilis.md` §2). Checkpoint'ler 2026-10-13'te kullanıcıdan geldi. Bu açılış yalnız H02_P2'yi kapsar. "
              "Makalede iki ayrı açılış olarak beyan edilmelidir.",
              "- **İlk açılıştan sonra arama ya da seçim yapılmadı.** Hiçbir hiperparametre, checkpoint, protokol, seed ya da kol değişmedi. "
              "Checkpoint'ler eğitimde P2 valid'e göre seçilmiş en iyi epoch'lardır ve Colab'dan geldikleri gibi kullanıldı. Seed'ler (42, 1234, 2020) "
              "ve dört protokol (full, maskeli, pop100, uni100) ilk açılışla aynıdır. Her koşum bir kez koştu, test sonucuna bakılarak hiçbir şey yeniden koşulmadı.",
              "- **Test'e bakmadan önce verilen iki karar (kullanıcı onayı, 2026-10-13):**",
              "  - (a) Kimlik kapısı toleransı. Katı örnek düzeyi ölçüt üç seed'de 5/4/9 örnekte tutmadı. Farkların hepsi |Δsıra|=1, "
              "top-10 sınırını geçen yok, göreli skor farkı ≤1e-6 (Colab GPU ↔ yerel CPU float32). Karşıt örnek olarak `last.pth` "
              "örneklerin %88'inde farklı sıra veriyor (`varyantlar/K5_test_H02/kapi/`).",
              "  - (b) pop100/uni100'de ana değer örnek başınadır. RecBole 1.2.1'in kullanıcı-birleşik satırı ikincil raporlanır.",
              "  - O sırada test çağrılmamıştı. Katı kapı kayıtları `kapi/kimlik_kapisi_s*.kati_olcut_GECMEDI.json`'da saklı.",
              f"- Koşumlar: {len(sat)} (4 protokol × 3 seed), `kosum.py` damgalı, hepsi rc=0. Toplam koşum süresi {az['toplam_kosum_sn']:,} sn. "
              "Run adı `H02_P2-test_<protokol>_s<seed>`, ebeveyn `H02_P2_tam_s<seed>`. P1 ebeveyn değildir, ayrı protokoldür. "
              "Sonuçlar ne olursa olsun bu dosyaya ve `leaderboard-test-h02.{md,csv}`'ye yazıldı.\n",
              "## 2. Checkpoint'ler (mühür `sonuclar/muhurlu/H02_MUHUR.json` → `ckpt`)\n",
              "| Seed | Checkpoint | sha256 | config kaynağı (`SASRec-last.pth`) sha256 | en iyi epoch | kimlik kapısı (tolerans ölçümü) |",
              "|---|---|---|---|---|---|"]
        for s, c in o["checkpoint"].items():
            k = o["kimlik_kapisi"][s]
            md.append(f"| {s} | `{c['best']}` | `{c['sha256']}` | `{c['cfg_sha256']}` | {c['en_iyi_epoch']} | {k['gecti']} ({k['tolerans_olcum']}) |")
        md += ["\nYükleme izin listeli unpickler ile yapıldı (H03 ve K5 ile aynı liste). Config farkı full ve maskeli'de `[]`, pop100 ve uni100'de yalnız "
               "`eval_args` ve neg_sample_args (`test-acilis-h02.json` → `config_farki`). PYTHONHASHSEED = seed (eğitimdeki gibi).\n",
               "## 3. Protokol tanımları (P2)\n",
               "- **full:** RecBole 1.2.1 sıralı full ranking, maskesiz. Her test örneği ayrı bir satırdır.",
               "- **maskeli:** skorlar full ile aynıdır. Her örnek için kullanıcının RecBole sırasında o örnekten önceki tüm etkileşimleri "
               "(`g[:k]`) aday kümesinden çıkarılır. RecBole sırası: float32 zaman damgası, kararlı sıralama, eşitlikte dosya sırası. "
               "Bu küme train öğelerini, valid öğelerini ve **aynı kullanıcının daha önceki test örneklerini** kapsar. "
               "P2'de bir kullanıcının birden çok test örneği vardır; her örneğin maskesi kendi konumuna göre kurulur. "
               "L'ye kırpılmaz, hedef maskelenmez (`hedef_gecmiste_n` " + str(o["ana"]["maskeli"]["hedef_gecmiste_n"]) + "). "
               "Valid'de de tanım aynıdır. Her örnekte RecBole girdi dizisinin `g[k-min(k,L):k]`'ye eşit olduğu denetlendi.",
               "- **pop100 / uni100:** RecBole'un o örnek için çektiği 100 negatif kullanılır (RepeatableSampler, yalnız hedef dışlanır, "
               "pop tüm veriden). **Ana değer örnek başınadır:** hedef kendi girdi dizisiyle kendi 100 negatifine karşı sıralanır. "
               "RecBole 1.2.1'in kendi çıktısı bir kullanıcının bütün örneklerini tek satırda birleştirir. Bu değer `test_*_recbole_birlesik` "
               "olarak ikincil yazıldı (`leaderboard-test-h02.md` §6). Test negatifleri seed başına sabittir ve sha256'ları kaydedildi. "
               "P1 ile negatif özdeşliği tanım gereği yoktur (farklı örnekler).\n",
               "## 4. Ana sonuç (test, ort ± std, n=3)\n",
               "| Protokol | NDCG@10 örnek (resmî) | NDCG@10 kullanıcı | HR@10 örnek | MRR@10 örnek | P1 ebeveyn test NDCG@10 (ilk açılış, betimsel) |",
               "|---|---|---|---|---|---|"]
        for p in PROT:
            a = o["ana"][p]
            md.append(f"| {p} | {pm(a['ndcg@10']['test_ornek'])} | {pm(a['ndcg@10']['test_kullanici'])} | {pm(a['hit@10']['test_ornek'])} | "
                      f"{pm(a['mrr@10']['test_ornek'])} | {pm(o['p1_ebeveyn_test'][p]['ndcg@10'])} |")
        md.append("\nAyrıntı (HR/MRR kullanıcı-ort, GA'lar, ayrıştırma, merdiven, valid↔test, RecBole birleşik): `sonuclar/leaderboard-test-h02.md`. "
                  "Makine okunur hali: `sonuclar/test-acilis-h02.json`.\n")
        md.append("## 5. Ölçüm gözlemleri (otomatik, yorum yok; karar deney-tahlilci'nin)\n")
        for p in PROT:
            ct, cv = o["karsilastirma"]["test"][p]["ndcg@10"], o["karsilastirma"]["valid"][p]["ndcg@10"]
            md.append(f"- **{p}** NDCG@10: test Δ_örnek {ct['delta_ornek']:+.4f} {gas(ct['delta_ornek_GA95_bagimsiz'])}, "
                      f"Δ_kullanıcı {ct['delta_kullanici']:+.4f} {gas(ct['delta_kullanici_GA95_bagimsiz'])}. "
                      f"İşaret dönüşü testte {'VAR' if ct['isaret_donuyor'] else 'YOK'} (valid'de {'var' if cv['isaret_donuyor'] else 'yok'}; "
                      f"valid Δ_örnek {cv['delta_ornek']:+.4f}, Δ_kullanıcı {cv['delta_kullanici']:+.4f}). "
                      f"Ayrıştırma test: ağırlık {ct['ayristirma']['agirlik']:+.4f}, sabit popülasyon {ct['ayristirma']['sabit_populasyon']:+.4f} "
                      f"{gas(ct['ayristirma']['sabit_populasyon_GA95_esli'])}, popülasyon {ct['ayristirma']['populasyon']:+.4f}.")
        md.append("")
        for p in ("maskeli", "pop100", "uni100"):
            g = o["merdiven"]
            md.append(f"- Merdiven {p}/full (NDCG@10 örnek): P2 test ×{g[f'ndcg@10|{p}/full|test|ornek'][0]:.3f}, "
                      f"P2 valid ×{g[f'ndcg@10|{p}/full|valid|ornek'][0]:.3f}, P1 test ×{g[f'P1|ndcg@10|{p}/full|test'][0]:.3f}.")
        md.append("\n## 6. Ek beyanlar\n")
        md.append("- Köprü: `varyantlar/K5_test_H02/test_degerlendir_p2.py`, ilk açılış köprüsünün P2 uyarlamasıdır. Farkların nedeni "
                  "P2'nin yapısıdır: kullanıcı başına çok örnek, config kaynağı `last.pth` config_dict, kimlik kapısının test'ten önce "
                  "değerlendirilmesi, örneklenmiş protokolde örnek başına sıra. Valid dumanı (uni100 s42, test çağrılmadı) örneklenmiş yolu sınadı.")
        md.append("- P1 değerleri ilk açılıştan alındı (`runs/baseline_ithal-test_*`). Bu açılışta P1 yeniden koşulmadı.")
        (cikti / "test-acilis-h02.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--cikti", default=None, help="varsayılan <ws>/sonuclar")
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    return Analiz(ws).calis(Path(a.cikti) if a.cikti else ws / "sonuclar")


if __name__ == "__main__":
    raise SystemExit(main())
