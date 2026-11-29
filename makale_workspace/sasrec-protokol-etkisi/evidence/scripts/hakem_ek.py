# -*- coding: utf-8 -*-
"""
hakem_ek.py — hakem sonrası, test sonrası ek kontroller (R9, R11, R12, R13, R14) kanıt kayıtları. Önek: HKM-.
build_evidence.py içinden, hakem_tur1.uygula'dan SONRA çağrılır (yeni kayıtlar önek sonuna eklenir; mevcut id'ler kaymaz).

Kaynaklar (DWS yalnız okunur):
  sonuclar/HAKEM_R9.json  + HAKEM_R9_kova.csv          runs/HAKEM_R9_s*/.done, r9_kullanici.csv
  sonuclar/HAKEM_R11.json + HAKEM_R11_hucre.csv        runs/HAKEM_R11_s*/.done, r11_hucre.csv
  sonuclar/HAKEM_R12.json + HAKEM_R12_seed.csv         runs/HAKEM_R12_s*/.done
  sonuclar/HAKEM_R13.json + HAKEM_R13_kova.csv         (DAMGASIZ analiz; girdi + betik sha256 yeniden doğrulanır)
  sonuclar/HAKEM_R14.json + HAKEM_R14_kova.csv + HAKEM_R14_karsilastirma.csv   runs/HAKEM_R14_s*/.done, r14_kullanici.csv
  varyantlar/HAKEM_R*/BEKLENTI.md + varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt (ön-kayıt sha256)

Çapraz denetimler (başarısızsa build_evidence rc=3):
  .done rc=0 ve .done.metrics == run metrics.json; .done ↔ birleşik JSON (seed düzeyi); JSON ↔ sonuclar CSV (satır satır);
  run CSV ↔ sonuclar CSV (R11 hücre); kullanıcı CSV'sinden yeniden hesap ↔ JSON (R9 toplam, R14 kova × kol × seed ve farklar);
  BEKLENTI sha == mühür == birleşik JSON onkayit sha == yerel koşum başlangıç kaydı; R13 girdi/betik sha == güncel dosyalar;
  mühür zamanı < ilk koşum zamanı.

R14 seed-eşli p (renk kuralı için): r14_kullanici.csv'den YUVARLANMAMIŞ seed ortalamaları, scipy.stats.ttest_rel, n=3
(hakem R15 ile aynı yöntem; DWS çıktısında p yok → kanit-cikarici türetmesi, notes/derivations.md §8).
"""
import csv
import gzip
import hashlib
import json
import math
import os
import re
import statistics as st

import numpy as np
from scipy import stats

DEGH = "2026-10-14 kanit-cikarici (hakem ek kontrolleri)"
ACK = "hakem sonrası, test sonrası ek kontrol; yalnız valid"
YEREL = "yerel CPU (M3 Pro), Colab yerine kullanıcı kararıyla (2026-10-14)"
ONK = {"R9": "varyantlar/HAKEM_R9/BEKLENTI.md", "R11": "varyantlar/HAKEM_R11/BEKLENTI.md", "R12": "varyantlar/HAKEM_R12/BEKLENTI.md",
       "R13": "varyantlar/HAKEM_R13/BEKLENTI.md", "R14": "varyantlar/HAKEM_R14/BEKLENTI.md"}
MUHUR = "varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt"
YEREL_BAS = "varyantlar/HAKEM_ortak/yerel/kosum_kaydi_baslangic.json"
VERI = "MovieLens-1M (filtresiz, 6,040 kullanıcı / 3,706 öğe; P1 TO+LOO)"
SON = {}   # özet (build_tables / derivations için kayıt id'leri)


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _nd(r):
    return 1.0 / math.log2(r + 2) if r < 10 else 0.0


def _satirlar(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt", encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            yield i, row


def _fl(x):
    return None if x in ("", None) else float(x)


def _yakin(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


# ================================================================== ön-kayıt mührü
def onkayit(B):
    D = B.DWS
    muhur_metin = open(os.path.join(D, MUHUR), encoding="utf-8").read().splitlines()
    m_sha, m_satir = {}, {}
    for i, ln in enumerate(muhur_metin, start=1):
        mm = re.match(r"^([0-9a-f]{64})\s+(\S+)$", ln.strip())
        if mm:
            m_sha.setdefault(mm.group(2), []).append(mm.group(1))   # R11 iki kez (ilk + Ek 1)
            m_satir.setdefault(mm.group(2), []).append(i)
    mz = [ln for ln in muhur_metin if "Mühür zamanı" in ln]
    muhur_zamani = mz[0].split(":", 1)[1].strip() if mz else None
    B.denetle(muhur_zamani == "2026-10-13T21:13:38Z", "ONKAYIT_MUHUR mühür zamanı okunamadı: %s" % muhur_zamani)
    yb = B.jload(os.path.join(D, YEREL_BAS))
    out = {}
    for k, yol in ONK.items():
        guncel = _sha(os.path.join(D, yol))
        lst = m_sha.get(yol, [])
        B.denetle(len(lst) >= 1 and lst[-1] == guncel, "%s güncel sha mühürdeki son sha ile eşleşmiyor" % yol)
        js = B.jload(os.path.join(D, "sonuclar", "HAKEM_%s.json" % k))
        jo = js.get("onkayit")
        js_sha = jo.get("sha256") if isinstance(jo, dict) else None
        if js_sha is not None:
            B.denetle(js_sha == guncel, "HAKEM_%s.json onkayit sha != güncel BEKLENTI.md" % k)
        if yol in yb["sha256"]:
            B.denetle(yb["sha256"][yol] == guncel, "yerel koşum başlangıç kaydı sha != güncel %s" % yol)
        bm = open(os.path.join(D, yol), encoding="utf-8").read()
        yz = re.search(r"Yazılma zamanı:\*\*\s*([0-9T:\-]+Z)", bm)
        ek = dict(bolum="valid", kontrol=k, muhur_zamani_utc=muhur_zamani, muhur_satiri=m_satir.get(yol),
                  yazilma_zamani_utc=(yz.group(1) if yz else None), birlesik_json_sha_eslesir=(js_sha == guncel if js_sha else None),
                  aciklama=ACK + "; ön-kayıt koşumdan önce yazıldı ve mühürlendi (DWS %s)" % MUHUR,
                  degisiklik=DEGH + ": yeni kayıt")
        if k == "R11":
            ek["ilk_muhur_sha256"] = lst[0]
            ek["ek1_muhur_zamani_utc"] = "2026-10-14T07:35:49Z"
            ek["uyari"] = ("Ek 1 (2026-10-14T07:35:49Z) R11 koşumundan ÖNCE (ilk R11 koşumu 07:40:15Z) ama R9 sonucu görüldükten SONRA eklendi "
                           "(R9 analitik sd'sinden N1 öngörüsü); eşik ve okuma kuralı değişmedi. Güncel sha Ek 1 sonrasıdır, ilk mühür "
                           "sha'sı ilk_muhur_sha256 alanında")
        if k == "R9":
            ek["uyari"] = "HAKEM_R9.json onkayit alanı yalnız yolu taşır (sha yok); eşleme mühür dosyasıyla yapıldı"
        if k == "R13":
            ek["not_"] = "R13 damgasız analizdir (kosum.py run'ı değil); çıktı JSON'u betik ve girdi sha256'larını taşır"
        out[k] = B.kayit("HKM", "onkayit_sha256", "HAKEM_%s ön-kayıt (BEKLENTI.md)" % k, guncel,
                         ["DWS/" + yol, "DWS/" + MUHUR] + (["DWS/" + YEREL_BAS] if yol in yb["sha256"] else []),
                         "%s sha256; mühür satırı %s" % (yol, ",".join(str(x) for x in m_satir.get(yol, []))), **ek)
    SON["onkayit"] = {k: r["id"] for k, r in out.items()}
    return muhur_zamani


# ================================================================== damgalı koşumlar (.done)
def kosumlar(B, kontrol):
    res = {}
    for s in B.SEEDS:
        run = "HAKEM_%s_s%s" % (kontrol, s)
        p, d = B.done(run)
        mj = B.jload(os.path.join(B.DWS, "runs", run, "metrics.json"))
        B.denetle(d["metrics"] == mj, ".done metrics != metrics.json %s" % run)
        cf = B.jload(os.path.join(B.DWS, "runs", run, "config.json"))
        B.denetle(cf.get("varyant") == "HAKEM_%s" % kontrol and cf.get("hipotez") == "HAKEM", "config varyant/hipotez beklenmedik %s" % run)
        B.denetle(not any(k.startswith(("val_", "test_")) for k in mj), "%s metrics.json val_/test_ anahtarı taşıyor (leaderboard'a karışır)" % run)
        res[s] = (run, d, cf)
    return res


# ================================================================== R9
def r9(B, muhur_zamani):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "HAKEM_R9.json")
    cp = os.path.join(D, "sonuclar", "HAKEM_R9_kova.csv")
    j = B.jload(jp)
    ks = kosumlar(B, "R9")
    for s, (run, d, cf) in ks.items():
        B.denetle(cf["baslangic"] > "2026-10-14T00:13:38", "R9 koşumu mühürden önce başlamış görünüyor %s" % run)   # yerel = UTC+3
        m = d["metrics"]
        ts = j["toplam_seed"][s]
        for a, b in [("uni_ndcg", "uni_ndcg"), ("uni_hr", "uni_hr"), ("pop_ndcg", "pop_ndcg"), ("pop_hr", "pop_hr")]:
            for f in ["gozlenen", "beklenen", "se", "z", "mekanik_pay", "binom"]:
                B.denetle(_yakin(m["hakem_r9_%s_%s" % (a, f)], ts[b][f], 1e-12), "R9 .done != json %s %s %s" % (run, a, f))
        B.denetle(_yakin(m["hakem_r9_full_ndcg@10"], j["kimlik"][s]["ndcg@10"], 1e-12), "R9 full .done != json kimlik %s" % run)
        # kullanıcı CSV'sinden yeniden hesap
        n = 0
        t = dict(obs=0.0, E=0.0, full=0.0, pobs=0.0, pE=0.0)
        for _, row in _satirlar(os.path.join(D, "runs", run, "r9_kullanici.csv")):
            n += 1
            t["obs"] += float(row["obs_uni_ndcg"])
            t["E"] += float(row["uni_E_ndcg"])
            t["full"] += float(row["full_ndcg"])
            t["pobs"] += float(row["obs_pop_ndcg"])
            t["pE"] += float(row["pop_E_ndcg"])
        B.denetle(n == 6040, "r9_kullanici.csv satır sayısı %s" % run)
        B.denetle(_yakin(t["obs"] / n, ts["uni_ndcg"]["gozlenen"], 1e-7) and _yakin(t["E"] / n, ts["uni_ndcg"]["beklenen"], 1e-7)
                  and _yakin(t["full"] / n, ts["uni_ndcg"]["full"], 1e-7) and _yakin(t["pobs"] / n, ts["pop_ndcg"]["gozlenen"], 1e-7)
                  and _yakin(t["pE"] / n, ts["pop_ndcg"]["beklenen"], 1e-7), "R9 kullanıcı CSV yeniden hesabı != json %s" % run)
        B.denetle(j["kimlik"][s]["gecti"] is True and j["kimlik"][s]["sira"]["sira_farkli"] == 0, "R9 kimlik geçmedi s%s" % s)
    # kimlik kaydı
    kim = j["kimlik"]
    SON["r9_kimlik"] = B.kayit(
        "HKM", "kimlik_gecen_seed", "HAKEM_R9 kimlik denetimi (yeniden hesaplanan full skorlar ↔ baseline_ithal)", sum(1 for s in B.SEEDS if kim[s]["gecti"]),
        [B.rel(jp)] + ["DWS/runs/%s/.done" % ks[s][0] for s in B.SEEDS], "kimlik[s].gecti; kimlik[s].sira",
        bolum="valid", protokol="full", n=3, seed_ndcg=dict((s, kim[s]["ndcg@10"]) for s in B.SEEDS),
        sira_farkli=dict((s, kim[s]["sira"]["sira_farkli"]) for s in B.SEEDS), esit_skorlu_kullanici=dict((s, kim[s]["esit_skorlu_kullanici"]) for s in B.SEEDS),
        kosum_yeri="yerel CPU (M3 Pro; ön-kayıtta da yerel)", aciklama=ACK + "; full NDCG/HR 4 hanede ve kullanıcı sırası 6,040/6,040 birebir",
        degisiklik=DEGH + ": yeni kayıt")["id"]
    # kova CSV ↔ json birincil
    bir = {}
    for prot in ["uni100", "pop100"]:
        for x in j["okuma"][prot]["birincil"]:
            bir[(prot, x["eksen"], x["kova"])] = x
    satir = {}
    bmax = {"uni100": 0.0, "pop100": 0.0}
    for i, row in _satirlar(cp):
        prot, eksen, kova, met = row["protokol"], row["eksen"], row["kova"], row["metrik"]
        mt = "ndcg@10" if met == "ndcg@10" else "hit@10"
        bmax[prot] = max(bmax[prot], abs(float(row["binom_eksi_kesin"])))
        x = bir.get((prot, eksen, kova))
        if x is not None and met == "ndcg@10":
            for f in ["full", "gozlenen", "beklenen", "z", "mekanik_pay", "oran_gozlenen", "oran_beklenen"]:
                B.denetle(_yakin(float(row[f]), x[f], 1.5e-6), "R9 kova CSV != json birincil %s %s %s %s" % (prot, eksen, kova, f))
            B.denetle(int(row["n"]) == x["n"], "R9 kova n uyuşmuyor %s %s" % (eksen, kova))
        if eksen == "k_tum" and met == "ndcg@10":
            tp = j["okuma"][prot]["toplam"]
            B.denetle(_yakin(float(row["gozlenen"]), tp["gozlenen"], 1.5e-6) and _yakin(float(row["beklenen"]), tp["beklenen"], 1.5e-6)
                      and _yakin(float(row["z"]), tp["z"], 1.5e-3), "R9 toplam CSV != json %s" % prot)
        r = B.kayit(
            "HKM", "r9_%s_beklenen_vs_gozlenen" % mt, "HAKEM_R9 %s analitik beklenti vs gözlenen tek çekiliş (ebeveyn)" % prot, _fl(row["gozlenen"]),
            B.rel(cp), "satır %d (eksen=%s, kova=%s, protokol=%s, metrik=%s)" % (i, eksen, kova, prot, met),
            bolum="valid", protokol=prot, eksen=eksen, kova=kova, n_kullanici=int(row["n"]), full=_fl(row["full"]),
            beklenen=_fl(row["beklenen"]), binom=_fl(row["binom"]), gozlenen_eksi_beklenen=_fl(row["gozlenen_eksi_beklenen"]),
            se=_fl(row["se"]), z=_fl(row["z"]), mutlak_sisme_gozlenen=_fl(row["mutlak_sisme_gozlenen"]),
            mutlak_sisme_beklenen=_fl(row["mutlak_sisme_beklenen"]), oran_gozlenen=_fl(row["oran_gozlenen"]),
            oran_beklenen=_fl(row["oran_beklenen"]), mekanik_pay=_fl(row["mekanik_pay"]), binom_eksi_kesin=_fl(row["binom_eksi_kesin"]),
            birincil=((prot, eksen, kova) in bir), yontem_beklenen=("uni100: kesin Markov zinciri; pop100: Monte Carlo R=1000 (RecBole kuralı)"),
            kosum_yeri="yerel CPU (M3 Pro)",
            aciklama=ACK + "; deger = gözlenen (H01 ana tek çekiliş, 3 seed ort.); mekanik pay = (beklenen − full)/(gözlenen − full); "
                     "z = (gözlenen − beklenen)/SE, SE yalnız negatif çekiliş varyansı (analitik)",
            degisiklik=DEGH + ": yeni kayıt")
        satir[(prot, eksen, kova, mt)] = r
    B.denetle(len(satir) == 92, "R9 kova CSV 92 satır değil (%d)" % len(satir))
    for prot in ["uni100", "pop100"]:
        B.denetle(abs(bmax[prot] - j["okuma"][prot]["binom_eksi_kesin_max_abs"]) < 1.5e-6, "R9 binom maks != json %s" % prot)
    # okuma + özet
    SON["r9"] = {}
    for prot in ["uni100", "pop100"]:
        ok = j["okuma"][prot]
        b = ok["birincil"]
        mp = [x["mekanik_pay"] for x in b]
        zz = [abs(x["z"]) for x in b]
        ids = [satir[(prot, x["eksen"], x["kova"], "ndcg@10")]["id"] for x in b]
        oku = B.kayit(
            "HKM", "onkayitli_okuma", "HAKEM_R9 %s (6 birincil kova, NDCG@10)" % prot, "M1", B.rel(jp), "okuma.%s.okuma" % prot,
            bolum="valid", protokol=prot, okuma_metni=ok["okuma"], birincil_z_hepsi_le3=ok["birincil_z_hepsi_le3"],
            birincil_mekanik_pay_aralikta=ok["birincil_mekanik_pay_aralikta"], mekanik_pay_min=min(mp), mekanik_pay_max=max(mp),
            maks_abs_z=max(zz), birincil_kayitlar=ids, onkayit=SON["onkayit"]["R9"],
            kural="M1: 6 birincil kovanın hepsinde seed-ort. |z| ≤ 3 ve mekanik pay aralıkta (n ≥ 500: [0.90, 1.10]; n < 500: [0.80, 1.20]); BEKLENTI.md §5",
            aciklama=ACK + "; makale dili (ön-kayıt §5): 'alt gruplar arası şişme farkı tam sıra dağılımından öngörülür'; kırılım ayrı bir katkı değil, raporlama sonucu",
            degisiklik=DEGH + ": yeni kayıt")
        B.denetle(ok["birincil_z_hepsi_le3"] and ok["birincil_mekanik_pay_aralikta"] and ok["okuma"].startswith("M1"), "R9 okuma M1 değil %s" % prot)
        B.denetle(all(z <= 3 for z in zz) and all(0.9 <= v <= 1.1 for v in mp), "R9 M1 eşikleri yeniden üretilemedi %s" % prot)
        tp = ok["toplam"]
        top = B.kayit(
            "HKM", "r9_toplam_gozlenen_eksi_beklenen", "HAKEM_R9 %s toplam (k_tum, NDCG@10)" % prot, tp["fark"], B.rel(jp), "okuma.%s.toplam" % prot,
            bolum="valid", protokol=prot, gozlenen=tp["gozlenen"], beklenen=tp["beklenen"], z=tp["z"], esik_le_0_005=tp["toplam_fark_le_0.005"],
            seed_z=dict((s, j["toplam_seed"][s]["uni_ndcg" if prot == "uni100" else "pop_ndcg"]["z"]) for s in B.SEEDS),
            aday_ort=dict((s, j["toplam_seed"][s]["aday"]) for s in B.SEEDS),
            markov_eksi_mc=(dict((s, j["toplam_seed"][s]["uni_ndcg"]["markov_eksi_mc"]) for s in B.SEEDS) if prot == "uni100" else None),
            aciklama=ACK + "; ön-kayıt: |gözlenen − beklenen| ≤ 0.005 ve |z| ≤ 3", degisiklik=DEGH + ": yeni kayıt")
        bm = B.kayit(
            "HKM", "r9_binom_eksi_kesin_maks_abs", "HAKEM_R9 %s: hakemin binom yaklaşımı − kesin beklenti, kova başına maks |Δ|" % prot,
            ok["binom_eksi_kesin_max_abs"], [B.rel(jp), B.rel(cp)], "okuma.%s.binom_eksi_kesin_max_abs (= maks |binom_eksi_kesin| CSV, NDCG + HR)" % prot,
            bolum="valid", protokol=prot, esik=0.01,
            uyari=(None if ok["binom_eksi_kesin_max_abs"] <= 0.01 else
                   "Ön-kayıtlı akıl sağlığı aralığı (|Δ| ≤ 0.01, BEKLENTI.md §4) pop100'de AŞILDI: binom yaklaşımı tekrarları yok saydığından "
                   "pop100'de (tekrar oranı uni'den yüksek) beklentiyi daha çok saptırır. M1 okumasını etkilemez (okuma kesin beklentiyle yapılır); "
                   "metinde Krichene–Rendle binom ifadesi 'yaklaşık' kalır, pop100 için binom sayısı kullanılmaz"),
            aciklama=ACK + "; binom yalnız karşılaştırma için (BEKLENTI.md §2.4)", degisiklik=DEGH + ": yeni kayıt")
        SON["r9"][prot] = dict(okuma=oku["id"], toplam=top["id"], binom=bm["id"], birincil=ids)
    return satir


# ================================================================== R11
def r11(B):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "HAKEM_R11.json")
    cp = os.path.join(D, "sonuclar", "HAKEM_R11_hucre.csv")
    txt = open(jp, encoding="utf-8").read()
    j = json.loads(txt)   # NaN içerir (boş hücre); json.loads NaN'ı kabul eder
    ks = kosumlar(B, "R11")
    B.denetle(j["eksik_seed"] == [] and j["duman"] is False, "R11 eksik seed / duman")
    # hücreler: sonuclar CSV ↔ JSON ↔ run r11_hucre.csv
    hucre = {}
    for i, row in _satirlar(cp):
        v = _fl(row["deger"])
        if v is None:
            continue
        hucre[(row["protokol"], row["metrik"], row["model_seed"], row["neg_seed"])] = (v, i, row["ana"] == "True")
        jv = j["protokol"][row["protokol"]][row["metrik"]]["hucre"][row["model_seed"]][row["neg_seed"]]
        B.denetle(_yakin(v, jv, 1e-12), "R11 hücre CSV != json %s" % (row,))
    B.denetle(len(hucre) == 60, "R11 dolu hücre sayısı 60 değil (%d)" % len(hucre))
    for s, (run, d, cf) in ks.items():
        rc = {(r_["protokol"], r_["neg_seed"]): r_ for _, r_ in _satirlar(os.path.join(D, "runs", run, "r11_hucre.csv"))}
        B.denetle(len(rc) == 10, "run r11_hucre.csv 10 hücre değil %s" % run)
        for (prot, ns), r_ in rc.items():
            for met in ["ndcg@10", "hit@10"]:
                B.denetle(_yakin(float(r_[met]), hucre[(prot, met, s, ns)][0], 6e-7), "run hücre != sonuclar CSV %s %s %s %s" % (run, prot, ns, met))
        # neg sha ortak seed'lerde modeller arası aynı (json bayrağı) — run CSV'lerinden de doğrula
        m = d["metrics"]
        for prot in ["pop100", "uni100"]:
            vals = [hucre[(prot, "ndcg@10", s, ns)][0] for ns in [s, "101", "202", "303", "404"]]
            B.denetle(_yakin(m["hakem_r11_%s_ndcg@10_ort5" % prot], st.mean(vals), 6e-7), "R11 .done ort5 != hücre ort %s %s" % (run, prot))
            B.denetle(_yakin(m["hakem_r11_%s_ndcg@10_sd5" % prot], st.stdev(vals), 6e-7), "R11 .done sd5 != hücre sd %s %s" % (run, prot))
            B.denetle(_yakin(m["hakem_r11_%s_ndcg@10_ana" % prot], hucre[(prot, "ndcg@10", s, s)][0], 6e-7), "R11 .done ana != hücre %s %s" % (run, prot))
        kim = j["kosum"][s]["kimlik"]
        for prot in ["pop100", "uni100"]:
            k = kim[prot]
            B.denetle(k["gecti"] and k["sira"]["sira_farkli"] == 0 and k["neg_gecmiste_birebir"] and k["neg_benzersiz_birebir"] and k["aday_birebir"],
                      "R11 kimlik birebir değil s%s %s" % (s, prot))
        B.denetle(all(v["esit"] for v in j["kosum"][s]["muhur"].values()), "R11 checkpoint mühür eşit değil s%s" % s)
    shaneg = {}
    for s in B.SEEDS:
        for _, r_ in _satirlar(os.path.join(D, "runs", "HAKEM_R11_s%s" % s, "r11_hucre.csv")):
            if r_["neg_seed"] in ("101", "202", "303", "404"):
                shaneg.setdefault((r_["protokol"], r_["neg_seed"]), set()).add(r_["neg_sha256"])
    B.denetle(all(len(v) == 1 for v in shaneg.values()) and len(shaneg) == 8, "R11 ortak negatif sha modeller arası farklı")
    SON["r11_kimlik"] = B.kayit(
        "HKM", "kimlik_gecen_hucre", "HAKEM_R11 kimlik (ana negatif seed ↔ h01a3 pop100/uni100)", 6, [B.rel(jp)] + ["DWS/runs/%s/.done" % ks[s][0] for s in B.SEEDS],
        "kosum[s].kimlik[protokol].gecti (3 seed × 2 protokol)", bolum="valid", n=6, kosum_yeri=YEREL,
        ortak_negatif_sha_ayni=True, onkayit_kosum_yeri="Colab A100 (--gpu-zorunlu)",
        aciklama=ACK + "; neg_gecmiste, neg_benzersiz, aday ve kullanıcı sırası 6,040/6,040 BİREBİR (CPU; ön-kayıttaki A100 toleransına gerek kalmadı). "
                 "Ortak negatif seed'lerde (101/202/303/404) negatif sha256 üç modelde aynı (ortak rastgele sayılar)",
        uyari="Koşum yeri ön-kayıttan sapma: ön-kayıt Colab A100 öngörüyordu, kullanıcı kararıyla yerel CPU'da koşuldu (yalnız çıkarım; eğitim yok)",
        degisiklik=DEGH + ": yeni kayıt")["id"]
    ids_h = {}
    for (prot, met, ms, ns), (v, i, ana) in sorted(hucre.items()):
        ids_h[(prot, met, ms, ns)] = B.kayit(
            "HKM", "r11_%s_hucre" % met, "HAKEM_R11 %s, model seed %s × negatif seed %s" % (prot, ms, ns), v, B.rel(cp),
            "satır %d (protokol=%s, metrik=%s, model_seed=%s, neg_seed=%s)" % (i, prot, met, ms, ns),
            bolum="valid", protokol=prot, model_seed=ms, neg_seed=ns, ana_cekilis=ana, kosum_yeri=YEREL,
            aciklama=ACK + ("; ana çekiliş (H01'i birebir yeniden üretir)" if ana else "; ek negatif çekiliş"),
            degisiklik=DEGH + ": yeni kayıt")["id"]
    SON["r11"] = {}
    for prot in ["pop100", "uni100"]:
        P = j["protokol"][prot]
        SON["r11"][prot] = {}
        for met in ["ndcg@10", "hit@10"]:
            q = P[met]
            ortak = dict(bolum="valid", protokol=prot, kosum_yeri=YEREL, onkayit=SON["onkayit"]["R11"],
                         degisiklik=DEGH + ": yeni kayıt")
            r1 = B.kayit("HKM", "r11_sd_neg_%s" % met, "HAKEM_R11 %s: model içi negatif çekiliş sd'si (5 çekiliş, 3 modelin karesel ort.)" % prot,
                         q["sd_neg"], B.rel(jp), "protokol.%s['%s'].sd_neg" % (prot, met), sd_neg_model_basina=q["sd_neg_model_basina"],
                         ort5_model_basina=q["ort5_model_basina"], aralik5_model_basina=q["aralik5_model_basina"],
                         sd_model_ortak=q["sd_model_ortak"], sd_model_ort5=q["sd_model_ort5"], iki_yonlu=q["iki_yonlu"],
                         analitik_sd_R9=q["analitik_sd_R9"], oran_sd_neg_analitik=q["oran_sd_neg_analitik"], negatif_seed_sayisi=5,
                         negatif_seedler="{s, 101, 202, 303, 404}",
                         aciklama=ACK + "; a priori aralık [0.0005, 0.004]; analitik oran aralığı [0.5, 2.0] (BEKLENTI.md §3)", **ortak)
            B.denetle(0.0005 <= q["sd_neg"] <= 0.004 and 0.5 <= q["oran_sd_neg_analitik"] <= 2.0, "R11 sd_neg / analitik oran ön-kayıt aralığı dışında %s %s" % (prot, met))
            r2 = B.kayit("HKM", "r11_sd_model_ana_%s" % met, "HAKEM_R11 %s: ana çekilişle model-seed sd'si (makalede raporlanan yayılım)" % prot,
                         q["sd_model_ana"], B.rel(jp), "protokol.%s['%s'].sd_model_ana" % (prot, met),
                         aciklama=ACK + "; = MRD valid seed std ile aynı nicelik (ana çekiliş hücrelerinden, yuvarlanmamış)", **ortak)
            r3 = B.kayit("HKM", "r11_oran_sd_neg_sd_model_ana_%s" % met, "HAKEM_R11 %s: sd_neg / sd_model_ana" % prot,
                         q["oran_sd_neg_sd_model_ana"], B.rel(jp), "protokol.%s['%s'].oran_sd_neg_sd_model_ana" % (prot, met),
                         n1_esik=0.5, n1=(q["oran_sd_neg_sd_model_ana"] >= 0.5),
                         aciklama=ACK + "; N1 eşiği: sd_neg ≥ 0.5 × sd_model_ana (BEKLENTI.md §4)",
                         uyari=("pop100 HR@10'da sd_model_ana (%.5f) çok küçük olduğundan oran şişer; okuma metrik başına değil protokol başına verilir" % q["sd_model_ana"]
                                if q["oran_sd_neg_sd_model_ana"] > 5 else None), **ortak)
            B.denetle(abs(q["sd_neg"] / q["sd_model_ana"] - q["oran_sd_neg_sd_model_ana"]) < 1e-9, "R11 oran yeniden üretilemedi %s %s" % (prot, met))
            B.denetle(abs(math.sqrt(st.mean([x * x for x in q["sd_neg_model_basina"]])) - q["sd_neg"]) < 2e-6, "R11 sd_neg karesel ort. %s %s" % (prot, met))
            ana_v = [hucre[(prot, met, s, s)][0] for s in B.SEEDS]
            B.denetle(abs(st.stdev(ana_v) - q["sd_model_ana"]) < 2e-6, "R11 sd_model_ana != ana hücrelerin sd'si %s %s" % (prot, met))
            SON["r11"][prot][met] = dict(sd_neg=r1["id"], sd_model=r2["id"], oran=r3["id"])
        ok = B.kayit("HKM", "onkayitli_okuma", "HAKEM_R11 %s (negatif çekiliş varyansı)" % prot, "N1", B.rel(jp), "protokol.%s.okuma" % prot,
                     bolum="valid", protokol=prot, okuma_metni=P["okuma"], analitik_uyari=P.get("analitik_uyari"), onkayit=SON["onkayit"]["R11"],
                     kural="N1: sd_neg ≥ 0.5·sd_model_ana → seed yayılımı çekiliş varyansını da içerir (BEKLENTI.md §4); Ek 1 N1'i öngörmüştü (R9 analitik sd'sinden)",
                     kosum_yeri=YEREL, aciklama=ACK + "; NDCG@10 ve HR@10'un ikisinde de oran ≥ 0.5",
                     degisiklik=DEGH + ": yeni kayıt")
        B.denetle(P["okuma"].startswith("N1") and all(P[m]["oran_sd_neg_sd_model_ana"] >= 0.5 for m in ["ndcg@10", "hit@10"]), "R11 okuma N1 değil %s" % prot)
        SON["r11"][prot]["okuma"] = ok["id"]
    # kol farkı ölçeği (uni100)
    SON["r11"]["olcek"] = {}
    kfo = j["protokol"]["uni100"]["kol_farki_olcek"]
    for k, v in kfo.items():
        bol = "valid" if k.startswith("valid") else "test"
        r = B.kayit("HKM", "r11_kol_farki_olcek", "HAKEM_R11 uni100: |L200 − L50| vs 2·sd_neg (%s)" % k, v["fark"], B.rel(jp),
                    "protokol.uni100.kol_farki_olcek['%s']" % k, bolum=bol, protokol="uni100", iki_sd_neg=v["2sd_neg"],
                    ayirt_edilemez=v["ayirt_edilemez"], metrik_fark=("ndcg@10" if k.endswith("ndcg") else "hit@10"),
                    sinir=j["protokol"]["uni100"]["kol_farki_siniri"],
                    aciklama=ACK + "; betimsel ölçek karşılaştırması (BEKLENTI.md §4). 'fark' değeri DWS'de önceden bilinen kol farkıdır (FRK kayıtları), "
                             "2·sd_neg ebeveynin VALID çekiliş sd'sidir",
                    uyari=("Ölçek karşılaştırması yalnız ebeveyn DÜZEY varyansıdır: L50 ve L200 aynı seed'de aynı negatifleri paylaştığından eşli farkın "
                           "çekiliş varyansı ÖLÇÜLMEDİ (daha küçük olabilir). " + ("Test satırında test negatiflerinin sd'si ölçülmedi; valid sd_neg vekil olarak kullanıldı. " if bol == "test" else "") +
                           ("2·sd_neg < |fark| → 'tek çekilişin düzey gürültüsünden büyük' denebilir, 'çekilişten bağımsız' DENMEZ" if not v["ayirt_edilemez"]
                            else "2·sd_neg ≥ |fark| → 'tek bir çekilişin çekiliş gürültüsünden ayırt edilemez'")),
                    degisiklik=DEGH + ": yeni kayıt")
        B.denetle(v["ayirt_edilemez"] == (v["2sd_neg"] >= abs(v["fark"])), "R11 ayirt_edilemez bayrağı tutarsız %s" % k)
        B.denetle(abs(v["2sd_neg"] - 2 * j["protokol"]["uni100"]["ndcg@10" if k.endswith("ndcg") else "hit@10"]["sd_neg"]) < 1e-12, "R11 2sd_neg tutarsız %s" % k)
        SON["r11"]["olcek"][k] = r["id"]
    return ids_h


# ================================================================== R12
def r12(B):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "HAKEM_R12.json")
    cp = os.path.join(D, "sonuclar", "HAKEM_R12_seed.csv")
    j = B.jload(jp)
    ks = kosumlar(B, "R12")
    B.denetle(j["eksik_seed"] == [] and j["duman"] is False, "R12 eksik seed / duman")
    r9j = B.jload(os.path.join(D, "sonuclar", "HAKEM_R9.json"))
    csvr = {row["seed"]: (i, row) for i, row in _satirlar(cp)}
    SON["r12"] = {"seed": {}}
    kang, diff, oran, hit, diffE = {}, {}, {}, {}, {}
    for s, (run, d, cf) in ks.items():
        m = d["metrics"]
        x = j["seed"][s]
        B.denetle(_yakin(m["hakem_r12_kang_ndcg@10_ort5"], x["kang_ndcg@10_ort5"], 1e-12) and _yakin(m["hakem_r12_kang_hit@10_ort5"], x["kang_hit@10_ort5"], 1e-12)
                  and _yakin(m["hakem_r12_kang_ndcg@10_kotumser_ort5"], x["kang_ndcg@10_kotumser_ort5"], 1e-12)
                  and _yakin(m["hakem_r12_analitik_z"], x["analitik"]["z_5cekilis_ort"], 1e-12)
                  and _yakin(m["hakem_r12_full_ndcg@10"], x["merdiven"]["full"], 1e-12), "R12 .done != json %s" % run)
        i, row = csvr[s]
        B.denetle(_yakin(float(row["merdiven_kang_uni100_gecmis_dislanmis"]), x["kang_ndcg@10_ort5"], 6e-7)
                  and _yakin(float(row["kang_hit@10_ort5"]), x["kang_hit@10_ort5"], 6e-7)
                  and _yakin(float(row["merdiven_full"]), x["merdiven"]["full"], 6e-7)
                  and _yakin(float(row["analitik_z"]), x["analitik"]["z_5cekilis_ort"], 6e-7), "R12 seed CSV != json s%s" % s)
        kim = j["kosum"][s]["kimlik"]
        B.denetle(kim["gecti"] and kim["full_sira"]["sira_farkli"] == 0 and kim["maskeli_sira"]["sira_farkli"] == 0 and kim["hedef_gecmiste"] == 0,
                  "R12 kimlik birebir değil s%s" % s)
        uni = r9j["toplam_seed"][s]["uni_ndcg"]["gozlenen"]    # RecBole uni100 ana çekiliş, yuvarlanmamış (preds_valid.csv; R9)
        B.denetle(abs(uni - x["merdiven"]["uni100"]) < 5.0001e-5, "R12 merdiven uni100 (4 hane) != R9 gözlenen s%s" % s)
        kang[s] = x["kang_ndcg@10_ort5"]
        hit[s] = x["kang_hit@10_ort5"]
        diff[s] = kang[s] - uni
        diffE[s] = x["analitik"]["E_ndcg@10"] - r9j["toplam_seed"][s]["uni_ndcg"]["beklenen"]
        oran[s] = kang[s] / x["merdiven"]["full"]
        B.denetle(x["kang_gt_uni100"] is True and diff[s] > 0, "R12 Kang ≤ uni100 s%s" % s)
        ortak = dict(bolum="valid", protokol="kang_uni100", seed=s, kosum_yeri=YEREL, onkayit=SON["onkayit"]["R12"],
                     degisiklik=DEGH + ": yeni kayıt")
        a = B.kayit("HKM", "r12_kang_ndcg@10_ort5", "HAKEM_R12 Kang & McAuley evaluate_valid (ebeveyn s%s; 5 negatif çekiliş ort.)" % s, kang[s],
                    [B.rel(jp), B.rel(cp), "DWS/runs/%s/.done" % run], "seed['%s'].kang_ndcg@10_ort5; CSV satır %d" % (s, i),
                    sd5=x["kang_ndcg@10_sd5"], kang_ana=x["kang_ana"], kotumser_ort5=x["kang_ndcg@10_kotumser_ort5"],
                    hit_ort5=x["kang_hit@10_ort5"], analitik_E_ndcg=x["analitik"]["E_ndcg@10"], analitik_E_hit=x["analitik"]["E_hit@10"],
                    analitik_z=x["analitik"]["z_5cekilis_ort"], bagli_kullanici_ort=x["bagli_kullanici_ort"],
                    hedef_kopyali_kullanici_ort=x["hedef_kopyali_kullanici_ort"], tekrar_oran_ort=x["tekrar_oran_ort"],
                    full=x["merdiven"]["full"], maskeli_full=x["merdiven"]["maskeli_full"],
                    aciklama=ACK + "; protokol: 100 tekdüze negatif, geçmiş (train) dışlanır, hedef dışlanmaz, tekrar sayılır; bağ hedef lehine (birincil). "
                             "Model, girdi ve öğe sırası RecBole ebeveynidir; yalnız değerlendirme protokolü Kang'ındır (BEKLENTI.md §2)",
                    **ortak)
        b = B.kayit("HKM", "r12_kang_eksi_recbole_uni100_ndcg@10", "HAKEM_R12 Kang − RecBole uni100 (ebeveyn s%s)" % s, diff[s],
                    [B.rel(jp), "DWS/sonuclar/HAKEM_R9.json"], "seed['%s'].kang_ndcg@10_ort5 − HAKEM_R9 toplam_seed['%s'].uni_ndcg.gozlenen" % (s, s),
                    kang_kayit=a["id"], analitik_fark=diffE[s],
                    aciklama=ACK + "; RecBole uni100 = H01 ana tek çekiliş (yuvarlanmamış, preds_valid.csv; R9 ile aynı); Kang = 5 çekiliş ort. "
                             "analitik_fark = Kang analitik E − R9 uni100 kesin beklenti (iki taraf da çekiliş gürültüsüz)", **ortak)
        SON["r12"]["seed"][s] = dict(kang=a["id"], fark=b["id"])
    km = st.mean(kang.values())
    B.denetle(abs(km - j["kang_ndcg@10_ort"]) < 1e-12 and abs(st.stdev(kang.values()) - j["kang_ndcg@10_sd_model"]) < 1e-12
              and abs(st.mean(hit.values()) - j["kang_hit@10_ort"]) < 1e-12, "R12 3-seed ort/sd != json")
    ortak = dict(bolum="valid", protokol="kang_uni100", n=3, kosum_yeri=YEREL, onkayit=SON["onkayit"]["R12"],
                 degisiklik=DEGH + ": yeni kayıt")
    a = B.kayit("HKM", "r12_kang_ndcg@10", "ebeveyn (T4, L=50)", km, B.rel(jp), "kang_ndcg@10_ort; kang_ndcg@10_sd_model (ddof=1)",
                std=j["kang_ndcg@10_sd_model"], seed_degerleri=kang, a_priori_aralik=j["a_priori_aralik"]["ndcg"],
                a_priori_icinde=j["a_priori_aralik"]["ndcg_icinde"],
                aciklama=ACK + "; merdivenin Kang basamağı (uni100, geçmiş dışlanmış). std yalnız model seed'leri üzerinden (her seed 5 çekiliş ort.)",
                uyari="Yalnız doğrulama: Kang'ın 0.5905 değeri TESTtir (evaluate) ve model/girdi/L/bölüm farklıdır; değerler eşleşme beklenmeden "
                      "yan yana anılır, aynı tabloda sayısal kıyas yapılmaz", **ortak)
    h = B.kayit("HKM", "r12_kang_hit@10", "ebeveyn (T4, L=50)", st.mean(hit.values()), B.rel(jp), "kang_hit@10_ort; std: seed['*'].kang_hit@10_ort5 (ddof=1)",
                std=st.stdev(hit.values()), seed_degerleri=hit, a_priori_aralik=j["a_priori_aralik"]["hr"], a_priori_icinde=j["a_priori_aralik"]["hr_icinde"],
                aciklama=ACK + "; std kanit-cikarici tarafından seed değerlerinden (ddof=1) hesaplandı", **ortak)
    o = B.kayit("HKM", "r12_oran_kang/full_ndcg@10", "ebeveyn (T4, L=50)", st.mean(oran.values()), B.rel(jp),
                "seed['s'].kang_ndcg@10_ort5 / seed['s'].merdiven.full; seed başına oran, sonra ort ± std (ddof=1)", birim="×",
                std=st.stdev(oran.values()), seed_degerleri=oran,
                aciklama=ACK + "; ORN kayıtlarıyla aynı yöntem (seed başına oran); full burada yuvarlanmamış (R12 yeniden hesap), MRD full .done'dan 4 hane",
                **ortak)
    f = B.kayit("HKM", "r12_kang_eksi_recbole_uni100_ndcg@10", "ebeveyn (T4, L=50), 3 seed ort.", st.mean(diff.values()),
                [B.rel(jp), "DWS/sonuclar/HAKEM_R9.json"], "seed başına (Kang ort5 − RecBole uni100 ana), sonra ort ± std",
                std=st.stdev(diff.values()), seed_degerleri=diff, pozitif_seed=sum(1 for v in diff.values() if v > 0),
                analitik_fark_ort=st.mean(diffE.values()), analitik_fark_seed=diffE,
                aciklama=ACK + "; aynı ağırlıklar, iki protokol: basamak farkı (p hesaplanmaz; RecBole tarafı tek çekilişe koşullu)", **ortak)
    ok = B.kayit("HKM", "onkayitli_okuma", "HAKEM_R12 (Kang basamağı)", "K1", B.rel(jp), "okuma; analitik_denetim; a_priori_aralik",
                 bolum="valid", okuma_metni=j["okuma"], analitik_z=j["analitik_denetim"]["z"], analitik_hepsi_le3=j["analitik_denetim"]["hepsi_le3"],
                 kural="K1: Kang > RecBole uni100, 3/3 seed → merdivene eklenir (BEKLENTI.md §5)", onkayit=SON["onkayit"]["R12"], kosum_yeri=YEREL,
                 aciklama=ACK + "; analitik denetim |z| ≤ 3 (3/3); a priori NDCG [0.62, 0.72] ve HR [0.82, 0.92] içinde",
                 uyari="Koşum yeri ön-kayıttan sapma: ön-kayıt Colab A100 öngörüyordu, kullanıcı kararıyla yerel CPU (yalnız çıkarım); kimlik birebir",
                 degisiklik=DEGH + ": yeni kayıt")
    B.denetle(j["okuma"].startswith("K1") and j["analitik_denetim"]["hepsi_le3"], "R12 okuma K1 değil")
    SON["r12"].update(dict(kang=a["id"], hit=h["id"], oran=o["id"], fark=f["id"], okuma=ok["id"]))


# ================================================================== R13 (damgasız)
def r13(B, muhur_zamani):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "HAKEM_R13.json")
    cp = os.path.join(D, "sonuclar", "HAKEM_R13_kova.csv")
    j = B.jload(jp)
    B.denetle("DAMGASIZ" in j["etiket"], "R13 etiketi damgasız değil")
    B.denetle(j["zaman_utc"] > muhur_zamani.replace("Z", "+00:00"), "R13 hesabı mühürden önce")
    bet = _sha(os.path.join(D, "varyantlar", "HAKEM_R13", "r13_patlama.py"))
    B.denetle(bet == j["betik_sha256"], "R13 betik sha != güncel r13_patlama.py")
    gir_ok = 0
    for yol, sh in j["girdi_sha256"].items():
        g = _sha(os.path.join(D, yol))
        B.denetle(g == sh, "R13 girdi sha değişmiş: %s" % yol)
        gir_ok += (g == sh)
    B.denetle(j["kimlik"]["gecti"] is True, "R13 kimlik geçmedi")
    SON["r13"] = {}
    SON["r13"]["kimlik"] = B.kayit(
        "HKM", "r13_kimlik_ve_koken", "HAKEM_R13 damgasız analiz: kimlik + girdi/betik sha256", gir_ok, [B.rel(jp), "DWS/varyantlar/HAKEM_R13/r13_patlama.py"],
        "kimlik.gecti; betik_sha256; girdi_sha256 (%d dosya, güncel dosyalarla yeniden hesaplandı)" % len(j["girdi_sha256"]),
        bolum="valid", protokol="full", birim="dosya", betik_sha256=bet, kimlik_gecti=True, n_ayni_saniye=j["kimlik"]["n_ayni_saniye"],
        n_1sa_1gun=j["kimlik"]["n_1sa_1gun"], n_ters=j["kimlik"]["n_ters"], KRL353_esit=j["kimlik"]["KRL353_ayni_saniye_ndcg"]["esit"],
        KRL401_esit=j["kimlik"]["KRL401_1sa1gun_ndcg"]["esit"], hesap_zamani_utc=j["zaman_utc"], bootstrap=j["bootstrap"],
        kosum_yeri="yerel CPU, DAMGASIZ analiz (kosum.py run'ı değil; .done yok)",
        aciklama=ACK + "; model çalıştırılmadı. Kanıt kökeni .done yerine betik + 20 girdi dosyasının sha256'sıdır; hepsi güncel dosyalarla eşleşti",
        uyari="DAMGASIZ analiz: deney kaydında damgalı koşum sayımına girmez; makalede 'damgasız, girdi ve betik özetiyle izlenebilir' diye beyan edilir",
        degisiklik=DEGH + ": yeni kayıt")["id"]
    for ad in ["D_birincil", "D_gecmis_gt50", "D_G_son"]:
        x = j[ad]
        r = B.kayit("HKM", "r13_D_ndcg@10", "HAKEM_R13 D = Δ(aynı saniye) − Δ(diğer), L200 − L50 (%s)" % x["evren"], x["D"], B.rel(jp), ad,
                    bolum="valid", protokol="full", ga95=x["D_ga"], ga_kapsar_sifir=(x["D_ga"][0] <= 0 <= x["D_ga"][1]),
                    n_grup=x["n_grup"], n_diger=x["n_diger"], d_grup=x["d_grup"], d_diger=x["d_diger"],
                    grup_payi_toplam_d=x["grup_payi_toplam_d"], grup_nufus_payi=x["grup_nufus_payi"],
                    birincil=(ad == "D_birincil"), yontem_ga="iki grup bağımsız kullanıcı bootstrap'ı, B=10,000, rng 20261014; seed varyansı GA'ya girmez",
                    aciklama=ACK + "; DAMGASIZ analiz" + ("; birincil istatistik (BEKLENTI.md §3)" if ad == "D_birincil" else
                                                          ("; ayrıştırma, karar girdisi değil" if ad == "D_gecmis_gt50" else "; G' (ikincil), okuma G'den yapılmaz")),
                    degisiklik=DEGH + ": yeni kayıt")
        SON["r13"][ad] = r["id"]
    for k, v in j["toplam_d"].items():
        SON["r13"]["toplam_" + k] = B.kayit("HKM", "r13_toplam_fark_ndcg@10", "HAKEM_R13 toplam %s" % k, v, B.rel(jp), "toplam_d['%s']" % k,
                                            bolum="valid", protokol="full", aciklama=ACK + "; DAMGASIZ analiz; = H03/K3.5 toplam farkları (kimlik)",
                                            degisiklik=DEGH + ": yeni kayıt")["id"]
    B.denetle(j["okuma"].startswith("P−") and j["D_birincil"]["D_ga"][0] <= 0 <= j["D_birincil"]["D_ga"][1], "R13 okuma P− değil / GA tutarsız")
    SON["r13"]["okuma"] = B.kayit(
        "HKM", "onkayitli_okuma", "HAKEM_R13 (aynı-saniye patlama × L200−L50)", "P−", B.rel(jp), "okuma; ayristirma_gecmis_gt50",
        bolum="valid", okuma_metni=j["okuma"], ayristirma=j["ayristirma_gecmis_gt50"], onkayit=SON["onkayit"]["R13"], D_kayit=SON["r13"]["D_birincil"],
        kural="P−: GA(D) 0'ı kapsıyor → patlama adayı desteklenmiyor (BEKLENTI.md §3); D_>50 0'ı kapsıyor → 'uzunlukla karışık, ayrıştırılamadı'",
        aciklama=ACK + "; DAMGASIZ analiz. Bağ ekseni (k_bag) ve G kovaları betimseldir, karar girdisi değil. Aynı-saniye grubunun toplam Δ'daki payı "
                 "(%.3f) nüfus payından (%.3f) büyük olsa da P+ için GA üst ucu < 0 da gerekirdi; tutmadı" % (j["D_birincil"]["grup_payi_toplam_d"], j["D_birincil"]["grup_nufus_payi"]),
        uyari="Dil: 'aynı-saniye yapısı L200 kaybını açıklamıyor (P−, ön-kayıtlı)'; pay > nüfus payı tek başına 'yoğunlaşıyor' diye yazılmaz. "
              "Bağ 3–9 kovasındaki GA'sı sıfırı dışlayan fark betimseldir, çoklu karşılaştırma düzeltmesi yok",
        degisiklik=DEGH + ": yeni kayıt")["id"]
    # kova CSV ↔ json kova
    jk = {(x["eksen"], x["kova"]): x for x in j["kova"]}
    B.denetle(len(jk) == 20, "R13 json kova 20 değil")
    SON["r13"]["kova"] = {}
    n_satir = 0
    for i, row in _satirlar(cp):
        n_satir += 1
        x = jk[(row["eksen"], row["kova"])]
        for f in ["ebeveyn_ndcg", "L50_ndcg", "L200_ndcg", "d_L200-L50", "d_L200-ebeveyn", "d_L200-L50_katki", "d_L200-L50_pay"]:
            B.denetle(_yakin(float(row[f]), x[f], 6e-7), "R13 kova CSV != json %s %s %s" % (row["eksen"], row["kova"], f))
        B.denetle(int(row["n"]) == x["n"], "R13 kova n %s" % row["kova"])
        for fark, ad in [("d_L200-L50", "L200 − L50"), ("d_L200-ebeveyn", "L200 − ebeveyn")]:
            g = x[fark + "_ga"]
            r = B.kayit("HKM", "r13_fark_ndcg@10", "HAKEM_R13 %s, %s=%s" % (ad, row["eksen"], row["kova"]), x[fark], B.rel(cp),
                        "satır %d (eksen=%s, kova=%s), sütun %s" % (i, row["eksen"], row["kova"], fark), bolum="valid", protokol="full",
                        fark_turu=ad, eksen=row["eksen"], kova=row["kova"], n_kullanici=x["n"], nufus_payi=x["nufus_payi"],
                        ga95=g, ga_kapsar_sifir=(g[0] <= 0 <= g[1]), seed_farklari=x[fark + "_seed"], katki=x[fark + "_katki"], pay=x[fark + "_pay"],
                        fark_hr=x[fark + "_hr"], ebeveyn_ndcg=x["ebeveyn_ndcg"], L50_ndcg=x["L50_ndcg"], L200_ndcg=x["L200_ndcg"],
                        aciklama=ACK + "; DAMGASIZ analiz; betimsel kova (karar girdisi yalnız D_birincil)", degisiklik=DEGH + ": yeni kayıt")
            SON["r13"]["kova"][(fark, row["eksen"], row["kova"])] = r["id"]
    B.denetle(n_satir == 20, "R13 kova CSV 20 satır değil")
    SON["r13"]["capraz"] = []
    for x in j["capraz_G_x_gecmis"]:
        g = x["d_L200-L50_ga"]
        SON["r13"]["capraz"].append(B.kayit(
            "HKM", "r13_fark_ndcg@10_capraz", "HAKEM_R13 L200 − L50, G=%s × geçmiş=%s" % (x["k_G"], x["k_gecmis"]), x["d_L200-L50"], B.rel(jp),
            "capraz_G_x_gecmis[k_G=%s, k_gecmis=%s]" % (x["k_G"], x["k_gecmis"]), bolum="valid", protokol="full", k_G=x["k_G"], k_gecmis=x["k_gecmis"],
            n_kullanici=x["n"], ga95=g, ga_kapsar_sifir=(g[0] <= 0 <= g[1]), katki=x["katki"], L50_ndcg=x["L50_ndcg"], L200_ndcg=x["L200_ndcg"],
            aciklama=ACK + "; DAMGASIZ analiz; çapraz eksen betimsel", degisiklik=DEGH + ": yeni kayıt")["id"])


# ================================================================== R14
KOVA14 = {"tumu": lambda k: True, "gecmis_le50": lambda k: k <= 50, "gecmis_51_200": lambda k: 50 < k <= 200,
          "gecmis_gt200": lambda k: k > 200, "gecmis_gt50": lambda k: k > 50}
KOL14 = ["V0", "K50@49", "K50@99", "K50@199", "K100@99", "K200@199", "L50"]


def r14(B):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "HAKEM_R14.json")
    kp = os.path.join(D, "sonuclar", "HAKEM_R14_kova.csv")
    cp = os.path.join(D, "sonuclar", "HAKEM_R14_karsilastirma.csv")
    j = B.jload(jp)
    ks = kosumlar(B, "R14")
    B.denetle(j["eksik_seed"] == [] and j["duman"] is False, "R14 eksik seed / duman")
    # kullanıcı CSV'sinden seed × kova × kol yuvarlanmamış ortalamalar
    seedort = {}   # (kova, kol, s) -> (ndcg, hr)
    kullanici = {}  # s -> {uid: (k, {kol: nd})}
    for s, (run, d, cf) in ks.items():
        rows = list(_satirlar(os.path.join(D, "runs", run, "r14_kullanici.csv")))
        B.denetle(len(rows) == 6040, "r14_kullanici.csv satır sayısı %s" % run)
        ku = {}
        for _, r in rows:
            ku[r["user_id"]] = (int(r["gecmis_uzunlugu"]), {kol: int(r["sira_" + kol]) for kol in KOL14})
        kullanici[s] = ku
        for kv, f in KOVA14.items():
            us = [u for u, (k, _) in ku.items() if f(k)]
            for kol in KOL14:
                nd = st.mean([_nd(ku[u][1][kol]) for u in us])
                hr = st.mean([1.0 if ku[u][1][kol] < 10 else 0.0 for u in us])
                seedort[(kv, kol, s)] = (nd, hr, len(us))
        m = d["metrics"]
        for kol in KOL14:
            B.denetle(_yakin(m["hakem_r14_%s_ndcg@10" % kol], seedort[("tumu", kol, s)][0], 1e-9), "R14 .done != kullanıcı CSV %s %s" % (run, kol))
            B.denetle(_yakin(m["hakem_r14_%s_ndcg@10_gt50" % kol], seedort[("gecmis_gt50", kol, s)][0], 1e-9), "R14 .done >50 != kullanıcı CSV %s %s" % (run, kol))
        kim = j["kosum"][s]["kimlik"]
        B.denetle(kim["gecti"] and kim["K50@49_vs_D2_kirpik"]["sira_farkli"] == 0 and kim["K200@199_vs_V0_k>=200"]["farkli"] == 0
                  and kim["V0_sira"]["sira_farkli"] <= 10 and kim["V0_sira"]["ndcg_degisen"] == 0, "R14 kimlik s%s" % s)
        B.denetle(all(v["esit"] for v in j["kosum"][s]["muhur"].values()), "R14 checkpoint mühür s%s" % s)
    SEED = B.SEEDS
    # json kova ↔ kullanıcı CSV ↔ kova CSV
    kc = {(row["kova"], row["kol"]): (i, row) for i, row in _satirlar(kp)}
    B.denetle(len(kc) == 35, "R14 kova CSV 35 satır değil")
    SON["r14"] = {"kova": {}, "kars": {}}
    for kv in KOVA14:
        jkv = j["kova"][kv]
        for kol in KOL14:
            x = jkv[kol]
            ns = [seedort[(kv, kol, s)][0] for s in SEED]
            B.denetle(all(_yakin(a, b, 6e-7) for a, b in zip(ns, x["ndcg_seed"])), "R14 json ndcg_seed != kullanıcı CSV %s %s" % (kv, kol))
            B.denetle(_yakin(st.mean(ns), x["ndcg@10"], 1e-9) and _yakin(st.mean([seedort[(kv, kol, s)][1] for s in SEED]), x["hit@10"], 1e-9),
                      "R14 json kova ort != kullanıcı CSV %s %s" % (kv, kol))
            B.denetle(seedort[(kv, kol, SEED[0])][2] == jkv["n"], "R14 kova n %s" % kv)
            i, row = kc[(kv, kol)]
            B.denetle(_yakin(float(row["ndcg@10"]), x["ndcg@10"], 6e-7) and _yakin(float(row["hit@10"]), x["hit@10"], 6e-7) and int(row["n"]) == jkv["n"],
                      "R14 kova CSV != json %s %s" % (kv, kol))
            SON["r14"]["kova"][(kv, kol)] = B.kayit(
                "HKM", "r14_ndcg@10", "HAKEM_R14 L200 checkpoint, kol %s" % kol if kol != "L50" else "HAKEM_R14 B kolu: L50 (A100), referans",
                x["ndcg@10"], B.rel(kp), "satır %d (kova=%s, kol=%s)" % (i, kv, kol), bolum="valid", protokol="full", kova=kv, kol=kol,
                n_kullanici=jkv["n"], hit10=x["hit@10"], seed_degerleri=dict(zip(SEED, ns)), std=st.stdev(ns), kosum_yeri=YEREL,
                aciklama=ACK + "; eğitimsiz son-sorgu konumu kaydırma (BEKLENTI.md §2): Kc@p = geçmişin son min(k,c) öğesi, son öğe p konumunda; "
                         "V0 doğal girdi (= H03 L200 valid)",
                degisiklik=DEGH + ": yeni kayıt")["id"]
    # karşılaştırmalar: json ↔ CSV ↔ kullanıcı CSV; seed-eşli p (yuvarlanmamış seed ortalamalarından)
    cc = {row["ad"]: (i, row) for i, row in _satirlar(cp)}
    B.denetle(len(cc) == 40, "R14 karşılaştırma CSV 40 satır değil")
    esik = j["esikler"]
    for grup in ["karsilastirma", "ek_karsilastirma"]:
        for ad, x in j[grup].items():
            i, row = cc[ad]
            B.denetle(row["grup"] == grup and _yakin(float(row["fark"]), x["fark"], 6e-7) and _yakin(float(row["ga95_alt"]), x["ga95"][0], 6e-7)
                      and _yakin(float(row["ga95_ust"]), x["ga95"][1], 6e-7) and row["sinif"] == x["sinif"], "R14 karşılaştırma CSV != json %s" % ad)
            a = [seedort[(x["kova"], x["x"], s)][0] for s in SEED]
            b = [seedort[(x["kova"], x["y"], s)][0] for s in SEED]
            dlist = [p - q for p, q in zip(a, b)]
            B.denetle(all(_yakin(p, q, 6e-7) for p, q in zip(dlist, x["seed"])), "R14 seed farkları != kullanıcı CSV %s" % ad)
            B.denetle(_yakin(st.mean(dlist), x["fark"], 1e-9), "R14 fark != kullanıcı CSV %s" % ad)
            if max(abs(v) for v in dlist) < 1e-15:
                pv = None
            else:
                pv = float(stats.ttest_rel(a, b).pvalue)
            # sınıf yeniden üretimi (ön-kayıtlı eşikler)
            g = x["ga95"]
            sinif = "belirgin iyileşme" if (x["fark"] >= 0.003 and g[0] > 0) else ("iyileşme yok" if g[1] < 0.003 else "belirsiz")
            B.denetle(sinif == x["sinif"], "R14 sınıf yeniden üretilemedi %s: %s vs %s" % (ad, sinif, x["sinif"]))
            birincil = grup == "karsilastirma"
            kod = ad.split("_")[0] if birincil else None
            r = B.kayit(
                "HKM", "r14_fark_ndcg@10", "HAKEM_R14 %s − %s" % (x["x"], x["y"]), x["fark"], [B.rel(cp), B.rel(jp)],
                "%s satır %d (ad=%s); json %s['%s']" % (os.path.basename(cp), i, ad, grup, ad), bolum="valid", protokol="full", kova=x["kova"],
                kol_x=x["x"], kol_y=x["y"], n_kullanici=x["n"], ga95=g, ga_kapsar_sifir=(g[0] <= 0 <= g[1]), sinif=x["sinif"],
                seed_farklari=dict(zip(SEED, dlist)), p_seed_esli_t=pv, fark_hr=x["fark_hr"], karsilastirma_kodu=kod, birincil=(kod in ("C1", "C2")),
                grup=grup, esikler=esik, yontem_ga=j["bootstrap"], kosum_yeri=YEREL,
                p_kaynak=("kanit-cikarici: r14_kullanici.csv'den yuvarlanmamış seed ortalamaları, scipy.stats.ttest_rel, n=3, iki kuyruklu "
                          "(DWS çıktısında p yok; yalnız renk kuralı için; notes/derivations.md §8)"),
                aciklama=ACK + "; " + {"C1": "C1 birincil: saf konum etkisi (aynı 50 öğe, sorgu 49 → 199), kova >50",
                                       "C2": "C2 birincil: aynı içerik, sorgu 50–198 → 199, kova 51–200",
                                       "C3": "C3 O1 sınaması: kaydırılmış L200 vs L50, aynı son-50 girdi, kova >50",
                                       "C4": "C4 betimsel: >200 kovasında bağlam 200 → 50 (sorgu zaten 199)",
                                       "doz": "doz (betimsel): sorgu 49 → 99 (denetim 2,857 < 4,166), M-RB ≤ 0 öngörür"}.get(kod, "ek karşılaştırma (betimsel)"),
                uyari=("Kaydırılmış girdi eğitimde hiç görülmemiş biçimdir (dağılım dışı); R14-Ç kesin çürütme sayılmaz (BEKLENTI.md §5)"
                       if kod in ("C1", "C2") else None),
                degisiklik=DEGH + ": yeni kayıt")
            SON["r14"]["kars"][ad] = r["id"]
    okuma = j["okuma"]
    c1, c2 = j["karsilastirma"]["C1_K50@199-K50@49_gt50"], j["karsilastirma"]["C2_K200@199-V0_51_200"]
    B.denetle(okuma.startswith("R14-Ç") and c1["sinif"] == "iyileşme yok" and c2["sinif"] == "iyileşme yok", "R14 okuma R14-Ç değil")
    c3 = j["karsilastirma"]["C3_K50@199-L50_gt50"]
    B.denetle((c3["ga95"][1] < 0) == j["O1_sinamasi"].startswith("konum taşındığında da L200 < L50"), "R14 O1 sınaması tutarsız")
    SON["r14"]["okuma"] = B.kayit(
        "HKM", "onkayitli_okuma", "HAKEM_R14 (son-sorgu konumu kaydırma; M-RB sınaması)", "R14-Ç", B.rel(jp), "okuma; O1_sinamasi; karsilastirma.C1/C2",
        bolum="valid", okuma_metni=okuma, O1_sinamasi=j["O1_sinamasi"], onkayit=SON["onkayit"]["R14"], kosum_yeri=YEREL,
        kural="R14-Ç: C1 ve C2 'iyileşme yok' (GA üst < +0.003) → M-RB'nin öngörüsü tutmadı; kaydırma dağılım dışı olduğundan kesin çürütme değil (BEKLENTI.md §5)",
        birincil_kayitlar=[SON["r14"]["kars"]["C1_K50@199-K50@49_gt50"], SON["r14"]["kars"]["C2_K200@199-V0_51_200"]],
        aciklama=ACK + "; makale dili (ön-kayıt §5): 'eğitimsiz kaydırma testi varsayımı desteklemedi; kaydırma dağılım dışı olduğundan kesin çürütme "
                       "sayılmaz'; M-RB Tartışma'da 'sınandı, desteklenmedi'; mekanizma iddiası düşer. C3: O1 kayıpsız kalır",
        uyari="Koşum yeri ön-kayıttan sapma: ön-kayıt Colab A100 öngörüyordu, kullanıcı kararıyla yerel CPU (yalnız çıkarım); V0 kimliği s42/s1234'te "
              "birer kullanıcıda |Δsıra|=1 (D2 a1'de bilinen, NDCG değişmez), diğerleri birebir. H03 kartı ve kararı (ÖLDÜR) değişmez",
        degisiklik=DEGH + ": yeni kayıt")["id"]
    SON["r14"]["kimlik"] = B.kayit(
        "HKM", "kimlik_gecen_seed", "HAKEM_R14 kimlik (V0 ↔ H03 L200 valid; K50@49 ↔ D2 kırpık; K200@199 ↔ V0, k ≥ 200)", 3,
        [B.rel(jp)] + ["DWS/runs/%s/.done" % ks[s][0] for s in SEED], "kosum[s].kimlik", bolum="valid", protokol="full", n=3,
        V0_sira_farkli=dict((s, j["kosum"][s]["kimlik"]["V0_sira"]["sira_farkli"]) for s in SEED), kosum_yeri=YEREL,
        aciklama=ACK + "; tolerans ön-kayıtlı (≤10 kullanıcı, |Δ| ≤ 1, NDCG değişen 0)", degisiklik=DEGH + ": yeni kayıt")["id"]


# ================================================================== deney kaydı (KAY): hakem koşumları ayrı geçişte
def kay(B):
    D = B.DWS
    runs = sorted(x for x in os.listdir(os.path.join(D, "runs")) if os.path.isdir(os.path.join(D, "runs", x))
                  and not x.startswith(getattr(B, "SONRA_ONEK", ())))   # 2026-10-15: A1–A3 + H04 koşumları bu kesite girmez (sinir_h04.kay)
    hk = [x for x in runs if x.startswith(B.HAKEM_ONEK)]
    once = [x for x in runs if not x.startswith(B.HAKEM_ONEK)]
    B.denetle(len(hk) == 12, "HAKEM damgalı koşum sayısı 12 değil (%d)" % len(hk))
    ds = [B.done(x)[1] for x in hk]
    kg = [r for r in B.KAYITLAR if r["id"].startswith("KAY-") and r["metrik"] == "kosum_sayisi_toplam_guncel"]
    B.denetle(len(kg) == 1 and kg[0]["deger"] == len(once), "2026-10-13 kesiti (KAY) != HAKEM dışı run sayısı (%s vs %d)" % (kg[0]["deger"] if kg else None, len(once)))
    dagilim = {}
    for x in hk:
        k = x.split("_")[1]
        dagilim[k] = dagilim.get(k, 0) + 1
    g = B.kayit("KAY", "kosum_sayisi", "Hakem ek kontrolleri (test sonrası, 12 çıkarım; R9/R11/R12/R14)", len(hk), "DWS/runs/HAKEM_*/.done",
                "dizin taraması (%s…)" % ", ".join(hk[:3]), rc0=sum(1 for d in ds if d.get("rc") == 0),
                toplam_done_sure_sn=round(sum(d.get("sure_sn") or 0 for d in ds), 1), kontrol_basina=dagilim,
                kontrol_basina_sure_sn=dict((k, round(sum(d.get("sure_sn") or 0 for x, d in zip(hk, ds) if x.split("_")[1] == k), 1)) for k in dagilim),
                cihazlar=sorted(set((d["metrics"].get("cihaz") or "?").split(" —")[0] for d in ds)), bolum="valid",
                aciklama=ACK + "; R9 ön-kayıtta da yerel CPU; R11/R12/R14 " + YEREL + ". Eğitim yok, test yok",
                uyari="R13 damgasız analizdir (.done yok) → bu sayıma girmez (HKM r13_kimlik_ve_koken)",
                degisiklik=DEGH + ": yeni kayıt (HAKEM_* ana deney kaydı taramasında id kaymasın diye ayrı geçişte sayılır)")
    t = B.kayit("KAY", "kosum_sayisi_toplam_hakem_dahil", "DWS/runs (2026-10-14 taraması; hakem ek kontrolleri dahil)", len(runs), "DWS/runs/",
                "dizin taraması (BILDIRIM.log/README.md hariç)", rc0=sum(1 for x in runs if B.done(x)[1].get("rc") == 0),
                kesit_2026_10_13=len(once), hakem=len(hk), ilk_acilis_sonu=[r for r in B.KAYITLAR if r["metrik"] == "kosum_sayisi_toplam"][0]["deger"],
                kesik_dizin_guncel=len([x for x in os.listdir(os.path.join(D, "runs_kesik")) if os.path.isdir(os.path.join(D, "runs_kesik", x))]),
                kesik_dizin_hakem=len([x for x in os.listdir(os.path.join(D, "runs_kesik")) if x.startswith(B.HAKEM_ONEK)]),
                aciklama="Güncel damgalı koşum toplamı: 2026-10-13 kesiti (%s) + hakem ek kontrolleri (%s)" % (kg[0]["id"] if kg else "?", g["id"]),
                degisiklik=DEGH + ": yeni kayıt")
    for r in kg:
        r["uyari"] = "2026-10-13 kesiti (hakem ek kontrolleri hariç); güncel toplam %s" % t["id"]
        r["degisiklik"] = (r.get("degisiklik", "") + " | " if r.get("degisiklik") else "") + DEGH + ": değer değişmedi; güncel toplam ayrı kayda bağlandı"
    B.denetle(t["deger"] == t["rc0"], "hakem dahil toplamda rc != 0 koşum var")
    B.denetle(t["kesik_dizin_hakem"] == 0, "runs_kesik altında HAKEM dizini var (kesik hakem koşumu)")
    SON["kay"] = dict(grup=g["id"], toplam=t["id"])


def uygula(B):
    mz = onkayit(B)
    r9(B, mz)
    r11(B)
    r12(B)
    r13(B, mz)
    r14(B)
    kay(B)
    n = sum(1 for r in B.KAYITLAR if r["id"].startswith("HKM-"))
    print("hakem_ek: HKM %d kayıt; KAY %s, %s" % (n, SON["kay"]["grup"], SON["kay"]["toplam"]))
    return SON
