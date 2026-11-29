#!/usr/bin/env python3
"""K5 test analizi: runs/*-test_*_s*/ damgalarından ve preds_test.csv'lerden üretir:
  sonuclar/leaderboard-test.csv  : koşum başına satır (yalnız rc=0 damgalı)
  sonuclar/leaderboard-test.md   : kol × protokol ort ± std (ddof=1, n=3), kol farkları + kullanıcı düzeyi eşli
                                   bootstrap %95 GA, protokol merdiveni oranları, valid↔test tutarlılığı,
                                   negatif özdeşliği, önceki çalışma ile tutarlılık
  sonuclar/test-acilis.json      : tüm sayılar (makine okunur)
Bootstrap: kullanıcı metriği önce 3 seed üzerinden ortalanır, fark kullanıcı başına alınır, kullanıcılar üzerinde
yüzdelik bootstrap (B=5,000, rng 20261012). K3.5/H03 ile aynı yöntem. GA seed varyansını içermez.
Seed-eşli t testi (n=3, iki kuyruklu, scipy ttest_rel) ayrıca verilir.
"""
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]
SEEDLER = (42, 1234, 2020)
PROT = ("full", "maskeli", "pop100", "uni100")
KOLLAR = ("baseline_ithal", "baseline_L50", "H03_len200")
KISA = {"baseline_ithal": "ebeveyn (T4, L50)", "baseline_L50": "L50 (A100)", "H03_len200": "L200 (A100)"}
METR = ("ndcg@10", "hit@10", "mrr@10")
CIFT = (("H03_len200", "baseline_L50", "L200 − L50"), ("H03_len200", "baseline_ithal", "L200 − ebeveyn"),
        ("baseline_L50", "baseline_ithal", "L50 − ebeveyn"))
B, RNG = 5000, 20261012


def oku():
    sat, eksik = {}, []
    for kol in KOLLAR:
        for p in PROT:
            for s in SEEDLER:
                rid = f"{kol}-test_{p}_s{s}"
                d = WS / "runs" / rid
                done = d / ".done"
                if not done.exists():
                    eksik.append((rid, "damga yok")); continue
                j = json.loads(done.read_text(encoding="utf-8"))
                if j.get("rc") != 0 or not j.get("metrics_var"):
                    eksik.append((rid, f"rc={j.get('rc')}")); continue
                m = j["metrics"]
                tani = json.loads((d / "test_tani.json").read_text(encoding="utf-8"))
                kbv = tani["kullanici_bazli"]["valid"]
                if p == "maskeli":
                    val = {"ndcg@10": kbv["ndcg@10_maskeli"], "hit@10": kbv["hit@10_maskeli"], "mrr@10": kbv["mrr@10_maskeli"]}
                else:
                    val = {k: tani["recbole_valid"][k] for k in METR}
                sat[(kol, p, s)] = {"run_id": rid, "m": m, "tani": tani, "val": val, "sure": j.get("sure_sn")}
    return sat, eksik


def ozet(xs):
    return (mean(xs), stdev(xs) if len(xs) > 1 else float("nan"), len(xs))


def f4(x):
    return f"{x:.4f}"


def kullanici(kol, p, metr):
    """Kullanıcı başına metrik, 3 seed ortalaması (user_id indeksli)."""
    cols = []
    for s in SEEDLER:
        df = pd.read_csv(WS / "runs" / f"{kol}-test_{p}_s{s}" / "preds_test.csv", dtype={"user_id": str})
        col = {"ndcg@10": "ndcg@10", "hit@10": "hit@10", "mrr@10": "rr@10"}[metr]
        cols.append(df.set_index("user_id")[col].rename(s))
    return pd.concat(cols, axis=1)


def boot(fark: np.ndarray):
    rng = np.random.default_rng(RNG)
    n = len(fark)
    idx = rng.integers(0, n, size=(B, n))
    bm = fark[idx].mean(1)
    return [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]


def main():
    sat, eksik = oku()
    out = {"olusturma": datetime.now().isoformat(timespec="seconds"), "eksik": eksik, "ana": {}, "farklar": {},
           "merdiven": {}, "valid_test": {}, "negatif": {}, "onceki_calisma": {}, "kontrol": {}}
    tam = all((k, p, s) in sat for k in KOLLAR for p in PROT for s in SEEDLER)

    # --- leaderboard-test.csv (koşum başına) ---
    with open(WS / "sonuclar/leaderboard-test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "kol", "protokol", "seed", "test_ndcg@10", "test_hit@10", "test_mrr@10",
                    "valid_ndcg@10_ayni_protokol", "kontrol_valid_esit", "ebeveyn", "checkpoint_sha256", "sure_sn"])
        for (kol, p, s), r in sorted(sat.items(), key=lambda x: (KOLLAR.index(x[0][0]), PROT.index(x[0][1]), x[0][2])):
            m = r["m"]
            w.writerow([r["run_id"], kol, p, s, m["test_ndcg@10"], m["test_hit@10"], m["test_mrr@10"],
                        round(r["val"]["ndcg@10"], 6), m["kontrol_valid_esit"],
                        json.loads((WS / "runs" / r["run_id"] / "config.json").read_text())["ebeveyn"],
                        r["tani"]["checkpoint"]["sha256"], r["sure"]])

    # --- ana tablo ---
    for kol in KOLLAR:
        for p in PROT:
            v = [sat[(kol, p, s)] for s in SEEDLER if (kol, p, s) in sat]
            out["ana"][f"{kol}|{p}"] = {
                mt: {"test": ozet([r["m"][f"test_{mt}"] for r in v]), "valid": ozet([r["val"][mt] for r in v]),
                     "seed": {str(s): sat[(kol, p, s)]["m"][f"test_{mt}"] for s in SEEDLER if (kol, p, s) in sat}}
                for mt in METR}
            out["kontrol"][f"{kol}|{p}"] = [sat[(kol, p, s)]["m"]["kontrol_valid_esit"] for s in SEEDLER if (kol, p, s) in sat]

    md = []
    md.append("# Leaderboard — TEST (K5 test kilidi, tek açılış)\n")
    md.append(f"*Üretim: {out['olusturma']} · `varyantlar/K5_test/analiz.py` · kaynak: `runs/*-test_*_s*/` (yalnız rc=0 damgalı). "
              "Valid leaderboard'ı (`leaderboard.md`) ayrıdır; bu dosya valid satırlarıyla karışmaz.*\n")
    md.append(f"Eksik/başarısız koşum: {len(eksik)}" + (f" — {eksik}" if eksik else "") + "\n")
    md.append("## 1. Ana tablo — test, ort ± std (ddof=1), n = seed sayısı\n")
    md.append("| Kol | Protokol | NDCG@10 | HR@10 | MRR@10 | n | valid NDCG@10 (aynı protokol) |")
    md.append("|---|---|---|---|---|---|---|")
    for kol in KOLLAR:
        for p in PROT:
            a = out["ana"][f"{kol}|{p}"]
            c = lambda mt, k="test": f"{f4(a[mt][k][0])} ± {f4(a[mt][k][1])}"
            md.append(f"| {KISA[kol]} | {p} | {c('ndcg@10')} | {c('hit@10')} | {c('mrr@10')} | {a['ndcg@10']['test'][2]} | {c('ndcg@10', 'valid')} |")
    md.append("\nProtokoller: full = RecBole 1.2.1 sıralı full ranking, maskesiz. maskeli = aynı skorlar, kullanıcının test "
              "hedefinden önceki tüm öğeleri (train ve valid, L'ye kırpılmadan) adaylardan çıkarılır, hedef maskelenmez. "
              "pop100/uni100 = RecBole örneklenmiş 100 negatif, yalnız hedef dışlanır, geçmiş dışlanmaz. Bu satırların valid "
              "sütunu aynı süreçte yeniden ölçüldü. Maskeli valid'de maske train öğeleridir.\n")

    # --- farklar + GA ---
    md.append("## 2. Kol farkları — test, kullanıcı düzeyi eşli bootstrap %95 GA\n")
    md.append("Δ = 3 seed ortalamalarının farkı (= kullanıcı-seed ortalaması farkı). GA: kullanıcılar üzerinde yüzdelik bootstrap "
              f"(B={B}, rng {RNG}). GA seed varyansını içermez. p: seed-eşli t (n=3). Seed farkları: s42/s1234/s2020.\n")
    md.append("| Protokol | Fark | Metrik | Δ | %95 GA | GA sıfırı kapsıyor | seed farkları | p (seed-eşli t, n=3) |")
    md.append("|---|---|---|---|---|---|---|---|")
    if tam:
        for p in PROT:
            for a_, b_, ad in CIFT:
                for mt in METR:
                    ua, ub = kullanici(a_, p, mt), kullanici(b_, p, mt)
                    assert list(ua.index) == list(ub.index) or set(ua.index) == set(ub.index)
                    ub = ub.loc[ua.index]
                    fark = (ua.mean(1) - ub.mean(1)).to_numpy()
                    ga = boot(fark)
                    sa = [sat[(a_, p, s)]["m"][f"test_{mt}"] for s in SEEDLER]
                    sb = [sat[(b_, p, s)]["m"][f"test_{mt}"] for s in SEEDLER]
                    sf = [x - y for x, y in zip(sa, sb)]
                    pt = float(stats.ttest_rel(sa, sb).pvalue)
                    # valid aynı fark (aynı protokol), seed ortalaması
                    va = mean(sat[(a_, p, s)]["val"][mt] for s in SEEDLER); vb = mean(sat[(b_, p, s)]["val"][mt] for s in SEEDLER)
                    out["farklar"][f"{p}|{ad}|{mt}"] = {"delta": float(fark.mean()), "ga95": ga, "n_kullanici": len(fark),
                                                       "seed_farklari": sf, "p_seed_esli_t": pt,
                                                       "valid_delta": va - vb}
                    kap = "evet" if ga[0] <= 0 <= ga[1] else "hayır"
                    md.append(f"| {p} | {ad} | {mt} | {fark.mean():+.4f} | [{ga[0]:+.4f}, {ga[1]:+.4f}] | {kap} | "
                              f"{' / '.join(f'{x:+.4f}' for x in sf)} | {pt:.3f} |")

    # --- merdiven ---
    md.append("\n## 3. Protokol merdiveni — oranlar (NDCG@10)\n")
    md.append("Oran = seed başına (protokol / full), ardından 3 seed ort ± std. Aynı oran valid için de verildi (aynı checkpoint, aynı süreç).\n")
    md.append("| Kol | maskeli/full test | maskeli/full valid | pop100/full test | pop100/full valid | uni100/full test | uni100/full valid |")
    md.append("|---|---|---|---|---|---|---|")
    for kol in KOLLAR:
        h = []
        for p in ("maskeli", "pop100", "uni100"):
            for k in ("test", "valid"):
                if all((kol, q, s) in sat for q in (p, "full") for s in SEEDLER):
                    g = lambda q, s: sat[(kol, q, s)]["m"]["test_ndcg@10"] if k == "test" else sat[(kol, q, s)]["val"]["ndcg@10"]
                    o = [g(p, s) / g("full", s) for s in SEEDLER]
                    out["merdiven"][f"{kol}|{p}/full|{k}"] = ozet(o)
                    h.append(f"×{mean(o):.3f} ± {stdev(o):.3f}")
                else:
                    h.append("—")
        md.append(f"| {KISA[kol]} | " + " | ".join(h) + " |")
    md.append("\nHR@10 ve MRR@10 merdivenleri `sonuclar/test-acilis.json` → `merdiven_ek` içinde.\n")
    out["merdiven_ek"] = {}
    for kol in KOLLAR:
        for mt in ("hit@10", "mrr@10"):
            for p in ("maskeli", "pop100", "uni100"):
                for k in ("test", "valid"):
                    g = lambda q, s: sat[(kol, q, s)]["m"][f"test_{mt}"] if k == "test" else sat[(kol, q, s)]["val"][mt]
                    out["merdiven_ek"][f"{kol}|{mt}|{p}/full|{k}"] = ozet([g(p, s) / g("full", s) for s in SEEDLER])

    # --- valid ↔ test ---
    md.append("## 4. Valid ↔ test tutarlılığı (NDCG@10, seed ortalaması)\n")
    md.append("| Protokol | Kol sırası valid (yüksekten) | Kol sırası test | Sıra korunuyor | L200−L50 valid → test | L200−ebeveyn valid → test | L50−ebeveyn valid → test | İşaret korunuyor |")
    md.append("|---|---|---|---|---|---|---|---|")
    for p in PROT:
        vm = {k: mean(sat[(k, p, s)]["val"]["ndcg@10"] for s in SEEDLER) for k in KOLLAR}
        tm = {k: mean(sat[(k, p, s)]["m"]["test_ndcg@10"] for s in SEEDLER) for k in KOLLAR}
        sv = sorted(KOLLAR, key=lambda k: -vm[k]); st = sorted(KOLLAR, key=lambda k: -tm[k])
        fv = [vm[a_] - vm[b_] for a_, b_, _ in CIFT]; ft = [tm[a_] - tm[b_] for a_, b_, _ in CIFT]
        isaret = [np.sign(x) == np.sign(y) for x, y in zip(fv, ft)]
        out["valid_test"][p] = {"valid": vm, "test": tm, "sira_valid": sv, "sira_test": st, "sira_korunuyor": sv == st,
                                "fark_valid": fv, "fark_test": ft, "isaret_korunuyor": [bool(x) for x in isaret],
                                "test_bolu_valid": {k: tm[k] / vm[k] for k in KOLLAR}}
        md.append(f"| {p} | {' > '.join(KISA[k] for k in sv)} | {' > '.join(KISA[k] for k in st)} | {'evet' if sv == st else 'HAYIR'} | "
                  + " | ".join(f"{x:+.4f} → {y:+.4f}" for x, y in zip(fv, ft))
                  + f" | {'/'.join('evet' if x else 'HAYIR' for x in isaret)} |")
    md.append("\nTest/valid oranı (NDCG@10, seed ortalaması):\n")
    md.append("| Kol | " + " | ".join(PROT) + " |")
    md.append("|---|" + "---|" * len(PROT))
    for kol in KOLLAR:
        md.append(f"| {KISA[kol]} | " + " | ".join(f"{out['valid_test'][p]['test_bolu_valid'][kol]:.3f}" for p in PROT) + " |")

    # --- negatif özdeşliği ---
    md.append("\n## 5. Örneklenmiş protokollerde negatif özdeşliği (sha256)\n")
    md.append("| Protokol | Seed | test negatif sha256 (ilk 16) | 3 kolda aynı | valid negatif 3 kolda aynı |")
    md.append("|---|---|---|---|---|")
    for p in ("pop100", "uni100"):
        for s in SEEDLER:
            tsh = {k: sat[(k, p, s)]["m"]["negatif_sha256"] for k in KOLLAR}
            vsh = {k: sat[(k, p, s)]["tani"]["negatif_sha256"]["valid"] for k in KOLLAR}
            ayni_t, ayni_v = len(set(tsh.values())) == 1, len(set(vsh.values())) == 1
            out["negatif"][f"{p}|{s}"] = {"test": tsh, "valid": vsh, "test_ayni": ayni_t, "valid_ayni": ayni_v}
            md.append(f"| {p} | {s} | {tsh['baseline_ithal'][:16]}… | {'evet' if ayni_t else 'HAYIR'} | {'evet' if ayni_v else 'HAYIR'} |")
    farkli_seed = {p: len({sat[('baseline_ithal', p, s)]['m']['negatif_sha256'] for s in SEEDLER}) == 3 for p in ("pop100", "uni100")}
    md.append(f"\nSeed'ler arası negatifler farklı: {farkli_seed}. Test negatifleri valid negatiflerinden farklı (aynı RNG akışının devamı).\n")
    out["negatif"]["seedler_farkli"] = farkli_seed

    # --- önceki çalışma ---
    md.append("## 6. Önceki çalışma ile tutarlılık (yalnız ebeveyn kolu; bu değerler K3 öncesinden biliniyordu)\n")
    md.append("| Seed | test full NDCG@10 (şimdi / `test_kilitli.json`) | test uni100 NDCG@10 (şimdi / `onceki_sampled100_3seed.json`) |")
    md.append("|---|---|---|")
    onc = json.loads((WS / "sonuclar/muhurlu/kaynak/onceki_sampled100_3seed.json").read_text(encoding="utf-8"))["seedler"]
    for s in SEEDLER:
        tk = json.loads((WS / f"runs/baseline_ithal_s{s}/test_kilitli.json").read_text(encoding="utf-8"))["test_full"]
        a1, b1 = sat[("baseline_ithal", "full", s)]["m"]["test_ndcg@10"], tk["ndcg@10"]
        a2, b2 = sat[("baseline_ithal", "uni100", s)]["m"]["test_ndcg@10"], onc[str(s)]["sampled_test"]["ndcg@10"]
        out["onceki_calisma"][str(s)] = {"full": [a1, b1], "uni100": [a2, b2]}
        md.append(f"| {s} | {a1:.4f} / {b1:.4f} | {a2:.4f} / {b2:.4f} |")

    md.append("\n## 7. Valid kontrolü (her koşum önce valid'i yeniden üretti)\n")
    md.append("`kontrol_valid_esit` (1 = önceki valid koşumuyla 4 ondalıkta aynı ya da referans yok): "
              + ", ".join(f"{k}: {v}" for k, v in out["kontrol"].items()) + "\n")
    md.append("Referans olmayan tek durum pop100'ün L50 ve L200 kolları. Bu kollarda pop100 valid değeri daha önce ölçülmemişti, "
              "burada yalnız ölçüldü. Negatifleri ebeveynin pop100 valid negatifleriyle sha düzeyinde aynı (§5).\n")
    (WS / "sonuclar/leaderboard-test.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (WS / "sonuclar/test-acilis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
