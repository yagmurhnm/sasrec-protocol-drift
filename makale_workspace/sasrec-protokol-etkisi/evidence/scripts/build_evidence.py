#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_evidence.py — kanıt defteri üreticisi (makale-uret Faz 2, kanit-cikarici).

Deney workspace'i (DWS) YALNIZ OKUNUR. Hiçbir sayı elle yazılmaz: her kayıt bir DWS dosyasından
(runs/*/.done, sonuclar/*.json|csv) okunur ve kaynak dosya + konum taşır. Literatür değerleri
`kaynak: literatur` + BibTeX anahtarıyla, DWS `notlar/literatur-cipa.md` (ya da MWS
`notes/literature.md`) satırına bağlanır.

Çıktılar:
  evidence/evidence.json   — kanıt defteri
  evidence/merdiven.csv    — protokol merdiveni (karar.md §10: ablasyon.csv yerine)

Çapraz denetimler (başarısızsa rc=3, hiçbir şey yazılmaz):
  - test seed değerleri (.done) == test-acilis.json ana[...].seed ; ort/std (ddof=1) == test-acilis.json
  - valid ort/std (run .done'larından) == test-acilis.json ana[...].valid (4 ondalık)
  - maskeli valid NDCG/HR (CSV'den yeniden hesap) == maskeli_ozet.json (1e-9)
  - G1 L200 pop100 s2020 valid == test koşumunun kontrol_valid değeri

Kullanım: python3 evidence/scripts/build_evidence.py   (MWS kökünden ya da herhangi bir yerden)
"""
import csv
import json
import math
import os
import re
import statistics as st
import sys
from datetime import datetime, timezone

MWS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.path.abspath(os.path.join(MWS, "..", ".."))
DWS = os.path.join(ROOT, "deney_workspace", "8-2-evaluation-protocol-effects-on-sasrec-reproducib")
VERI = "MovieLens-1M (filtresiz, 6,040 kullanıcı / 3,706 öğe; P1 TO+LOO)"
SEEDS = ["42", "1234", "2020"]
KOLLAR = {  # kol anahtarı -> (görünen ad, donanım, test run öneki)
    "ebeveyn": ("ebeveyn (T4, L=50)", "Colab Tesla T4 (eğitim, önceki çalışma)", "baseline_ithal"),
    "L50": ("L50 (A100)", "Colab A100-SXM4-80GB (eğitim)", "baseline_L50"),
    "L200": ("L200 (A100)", "Colab A100-SXM4-80GB (eğitim)", "H03_len200"),
}
PROTOKOLLER = ["full", "maskeli", "pop100", "uni100"]
METRIKLER = ["ndcg@10", "hit@10", "mrr@10"]

DEG = "2026-10-13 kanit-cikarici (Faz 2 ek)"
VERI_P2V = "MovieLens-1M (filtresiz; P2 TO + RS 8:1:1, group_by none; valid 99,416 örnek / 1,135 kullanıcı)"
VERI_P2T = "MovieLens-1M (filtresiz; P2 TO + RS 8:1:1, group_by none; test 99,416 örnek / 1,206 kullanıcı)"
VERI_P2E = "MovieLens-1M (filtresiz; P2 TO + RS 8:1:1 eğitim kümesi)"
VERI_P2P1 = "MovieLens-1M (filtresiz); P2 (TO + RS 8:1:1) ile P1 (TO + LOO, 6,040 kullanıcı) karşılaştırması"
VERI_P1ALT = "MovieLens-1M (filtresiz, P1 TO+LOO); P2 %s penceresindeki %s kullanıcı alt kümesi"
YENI_GRUPLAR = ("H02 test (ikinci açılış)", "D2 teşhis (test sonrası, 3 çıkarım)")
HAKEM_ONEK = ("HAKEM_",)   # 2026-10-14: hakem sonrası ek kontrol koşumları (R9/R11/R12/R14) ana deney kaydı taramasının dışında tutulur
                            # (KAY-001…043 id'leri kaymasın); hakem_ek.kay() ayrı geçişte sayar (KAY-044 grup, KAY-045 güncel toplam 118)
SONRA_ONEK = ("SINIR_", "H04_", "H04ref_")   # 2026-10-15: makale sonrası sınırlılık kontrolleri (A1–A3) ve H04 (GRU4Rec) koşumları
                                              # ana tarama + hakem kesitinin DIŞINDA (KAY-001…045 kaymasın); sinir_h04.kay() sayar

HATALAR = []
KAYITLAR = []
SAYAC = {}


def rel(p):
    return "DWS/" + os.path.relpath(p, DWS)


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def yeni_id(onek):
    SAYAC[onek] = SAYAC.get(onek, 0) + 1
    return "%s-%03d" % (onek, SAYAC[onek])


def kayit(onek, metrik, yontem, deger, kaynak_dosya, kaynak_konum, **ek):
    r = {
        "id": yeni_id(onek),
        "metrik": metrik,
        "yontem": yontem,
        "veri_seti": ek.pop("veri_seti", VERI),
        "deger": deger,
        "birim": ek.pop("birim", ""),
        "kaynak": ek.pop("kaynak", "yazilim"),
        "kaynak_dosya": kaynak_dosya,
        "kaynak_konum": kaynak_konum,
        "atif": ek.pop("atif", None),
        "durum": ek.pop("durum", "gecerli"),
    }
    r.update({k: v for k, v in ek.items() if v is not None})
    KAYITLAR.append(r)
    return r


def ort_std(vals):
    return (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)


def denetle(kosul, mesaj):
    if not kosul:
        HATALAR.append(mesaj)


def csv_satirlari(p):
    """(satir_no, dict) — başlık satırı 1."""
    with open(p, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for i, row in enumerate(rd, start=2):
            yield i, row


def done(run):
    p = os.path.join(DWS, "runs", run, ".done")
    d = jload(p)
    denetle(d.get("rc") == 0, "%s rc != 0" % run)
    return p, d


# ---------------------------------------------------------------- maskeli valid (K3.5, damgasız)
MASKELI_CSV = {
    "ebeveyn": "maskeli_baseline_ithal_s%s.csv",
    "L50": "maskeli_baseline_L50_tam_s%s.csv",
    "L200": "maskeli_H03_len200_tam_s%s.csv",
}
MASKELI_OZET_ANAHTAR = {"ebeveyn": "baseline_ithal_s%s", "L50": "baseline_L50_tam_s%s", "L200": "H03_len200_tam_s%s"}


def maskeli_valid(kol, seed):
    p = os.path.join(DWS, "sonuclar", "hata-analizi-betik", "cikti", MASKELI_CSV[kol] % seed)
    n = 0
    nd = hr = mr = 0.0
    for _, row in csv_satirlari(p):
        r = int(row["sira_maskeli"])
        n += 1
        if r < 10:
            nd += 1.0 / math.log2(r + 2)
            hr += 1.0
            mr += 1.0 / (r + 1)
    return p, {"ndcg@10": nd / n, "hit@10": hr / n, "mrr@10": mr / n, "n": n}


# ---------------------------------------------------------------- EK 2026-10-13 (H02 ikinci test açılışı, D2 teşhisi, karar eki)
def sha256_dosya(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def h02_test_capraz(ta2, merdiven, h02):
    """H02 ikinci açılış: .done ↔ test-acilis-h02.json ↔ leaderboard-test-h02.csv; P1 ↔ ilk açılış; valid full ↔ H02_ikincil."""
    lb = {row["run_id"]: row for _, row in csv_satirlari(os.path.join(DWS, "sonuclar", "leaderboard-test-h02.csv"))}
    denetle(len(lb) == 12, "leaderboard-test-h02.csv 12 satır değil (%d)" % len(lb))
    for prot in PROTOKOLLER:
        for m in METRIKLER:
            vals = []
            for s in SEEDS:
                run = "H02_P2-test_%s_s%s" % (prot, s)
                _, d = done(run)
                mt = d["metrics"]
                v = mt["test_" + m]
                vals.append(v)
                if m == "ndcg@10":
                    denetle(abs(v - ta2["ana"][prot][m]["seed_test_ornek"][s]) < 1e-12, "H02 test .done != json seed %s" % run)
                    denetle(abs(v - float(lb[run]["test_ndcg@10"])) < 1e-12, "H02 test .done != leaderboard csv %s" % run)
                    denetle(abs(mt["kontrol_valid_ndcg@10"] - float(lb[run]["valid_ndcg@10_ayni_protokol"])) < 1e-5,
                            "H02 kontrol_valid != csv valid %s" % run)
                    denetle(mt["test_n_kullanici"] == 1206 and mt["test_n_ornek"] == 99416, "H02 test n beklenmedik %s" % run)
                    denetle(lb[run]["checkpoint_sha256"] == ta2["checkpoint"][s]["sha256"], "H02 ckpt sha uyuşmuyor %s" % run)
                    denetle(int(lb[run]["kimlik_kapisi"]) == ta2["kimlik_kapisi"][s]["kosum_ici"][prot], "H02 kimlik kapısı alanı uyuşmuyor %s" % run)
                ku = mt["test_%s_kullanici_ort" % m]
                denetle(abs(ku - ta2["karsilastirma"]["test"][prot][m]["seed"][s]["kullanici"]) < 1e-6,
                        "H02 test kullanıcı-ort .done != json %s %s" % (run, m))
            o, sd = ort_std(vals)
            to = ta2["ana"][prot][m]["test_ornek"]
            denetle(abs(o - to[0]) < 1e-12 and abs(sd - to[1]) < 1e-12, "H02 test ort/std != json %s %s" % (prot, m))
            # P1 (ilk açılış) eşitliği
            p1 = ta2["p1_ebeveyn_test"][prot][m]
            mr = merdiven[("ebeveyn", prot, "test", m)]
            denetle(abs(p1[0] - mr["ort"]) < 1e-9 and abs(p1[1] - mr["std"]) < 1e-9, "H02 json P1 test != ilk açılış MRD %s %s" % (prot, m))
            denetle(abs(ta2["karsilastirma"]["test"][prot][m]["P1_kullanici_ort"] - mr["ort"]) < 1e-4,
                    "P1 kullanıcı CSV yeniden hesabı != MRD %s %s" % (prot, m))
            mv = merdiven[("ebeveyn", prot, "valid", m)]
            denetle(abs(ta2["karsilastirma"]["valid"][prot][m]["P1_kullanici_ort"] - mv["ort"]) < 1e-4,
                    "P1 valid kullanıcı CSV yeniden hesabı != MRD %s %s" % (prot, m))
    # valid full ↔ H02_ikincil.json
    for k, (a_, b_) in ta2["valid_full_H02_ikincil_ile"].items():
        denetle(abs(a_ - b_) < 1e-9, "valid_full_H02_ikincil_ile uyuşmuyor: %s" % k)
    kv = ta2["karsilastirma"]["valid"]["full"]["ndcg@10"]
    ay = h02["ayristirma_betimsel"]
    for a_, b_, ad in [(kv["P2_ornek_ort"], h02["ana"]["P2_ornek_ort_3seed_yuvarlanmamis"], "P2 örnek"),
                       (kv["ayristirma"]["agirlik"], ay["agirlik_ornek_vs_kullanici"], "ağırlık"),
                       (kv["ayristirma"]["sabit_populasyon"], ay["bolme_sabit_populasyon"], "sabit"),
                       (kv["ayristirma"]["populasyon"], ay["populasyon"], "popülasyon"),
                       (kv["ayristirma"]["P1_ayni_kullanicilar"], ay["P1_1135_kullanici"], "P1 1135"),
                       (kv["ayristirma"]["P1_diger_kullanicilar"], ay["P1_diger_4905_kullanici"], "P1 4905"),
                       (kv["delta_ornek"], h02["isaret_donusu"]["ornek_ort_delta"], "Δ örnek"),
                       (kv["delta_kullanici"], h02["isaret_donusu"]["kullanici_ort_delta"], "Δ kullanıcı")]:
        denetle(abs(a_ - b_) < 2e-5, "H02 valid full json != H02_ikincil (%s): %s vs %s" % (ad, a_, b_))
    for s in SEEDS:
        denetle(ta2["checkpoint"][s]["ayni_sha_4_protokol"] is True, "H02 ckpt 4 protokolde aynı değil s%s" % s)


def ek_2026_10_13(ta2, t2p, gruplar, kesik, oz, ozr, merdiven):
    birim_ad = {"ornek": "örnek-ort", "kullanici": "kullanıcı-ort"}
    # ---------------- H02-021+ : ikinci test açılışı ayrıntısı + valid ek protokoller
    for faz, onek, veri in [("test", "test", VERI_P2T), ("valid", "val", VERI_P2V)]:
        for prot in PROTOKOLLER:
            for m in METRIKLER:
                c = ta2["karsilastirma"][faz][prot][m]
                an = ta2["ana"][prot][m]
                eski_valid = (faz == "valid" and prot == "full" and m == "ndcg@10")   # H02-001…011 zaten var
                ortak = dict(bolum=faz, protokol=prot, aciklama=("K5 ikinci test açılışı (yalnız H02_P2), ilk açılıştan ayrı beyan"
                                                                 if faz == "test" else
                                                                 "P2 valid, ikinci açılışın analiz betiğinde aynı protokolle yeniden puanlama (test çağrılmadan önceki kontrol geçişleri)"))
                uy_t = "Karar girdisi değil (I-6); D-5" if faz == "test" else None
                if not eski_valid and not (faz == "test" and m == "ndcg@10"):
                    kayit("H02", "%s_%s_ornek_ort" % (onek, m), "P2 global zamansal RS 8:1:1", an["%s_ornek" % faz][0], t2p,
                          "ana['%s']['%s'].%s_ornek = [ort, std, n]" % (prot, m, faz), std=an["%s_ornek" % faz][1], n=an["%s_ornek" % faz][2],
                          seed_degerleri={s: c["seed"][s]["ornek"] for s in SEEDS}, ga95=c["P2_ornek_ort_GA95"],
                          ortalama_birimi="örnek (resmî ana değer)", veri_seti=veri, uyari=uy_t, **ortak)
                if not eski_valid:
                    kayit("H02", "%s_%s_kullanici_ort" % (onek, m), "P2 global zamansal RS 8:1:1", an["%s_kullanici" % faz][0], t2p,
                          "ana['%s']['%s'].%s_kullanici = [ort, std, n]" % (prot, m, faz), std=an["%s_kullanici" % faz][1], n=an["%s_kullanici" % faz][2],
                          seed_degerleri={s: c["seed"][s]["kullanici"] for s in SEEDS}, ga95=c["P2_kullanici_ort_GA95"],
                          ortalama_birimi="kullanıcı", veri_seti=veri, uyari=uy_t, **ortak)
                    mr = merdiven[("ebeveyn", prot, faz, m)]
                    kayit("H02", "%s_%s_P1_kullanici_GA" % (onek, m), "P1 LOO (ebeveyn), kullanıcı CSV'sinden yeniden hesap", c["P1_kullanici_ort"], t2p,
                          "karsilastirma['%s']['%s']['%s'].P1_kullanici_ort / P1_GA95" % (faz, prot, m), ga95=c["P1_GA95"], n_kullanici=c["P1_n_kullanici"],
                          esdeger_kayit=mr["id"], veri_seti=VERI,
                          uyari="Aynı nicelik %s (seed değerleri 4 ondalıklı .done'dan); bu kayıt yalnız GA için. Fark ≤1e-4. Sayı olarak %s kullanılır" % (mr["id"], mr["id"]),
                          **ortak)
                    for b in ("ornek", "kullanici"):
                        g = c["delta_%s_GA95_bagimsiz" % b]
                        kayit("H02", "fark_%s_%s_ort" % (m, b), "P2 − P1", c["delta_%s" % b], t2p,
                              "karsilastirma['%s']['%s']['%s'].delta_%s (+ _GA95_bagimsiz)" % (faz, prot, m, b), ga95=g,
                              ga_kapsar_sifir=(g[0] <= 0 <= g[1]), isaret_donuyor=c["isaret_donuyor"], veri_seti=VERI_P2P1,
                              yontem_ga="bağımsız kullanıcı bootstrap, B=%d, rng %d (P1 ve P2 farklı değerlendirme kümeleri; seed varyansı dahil değil)" % (
                                  ta2["_bootstrap"]["B"], ta2["_bootstrap"]["rng_seed"]),
                              uyari=("D-5: test farkı model ya da bölme kalitesi farkı olarak okunamaz; popülasyon bileşeni baskın. "
                                     "'P2 SASRec'i kötüleştirir', 'sızıntının etkisi', 'testte iddia tuttu' dili yasak"
                                     if faz == "test" else "Valid; kural 5 karar girdisi yalnız valid full örnek-ort (H02-004)"),
                              **ortak)
            # ayrıştırma (yalnız NDCG@10)
            c = ta2["karsilastirma"][faz][prot]["ndcg@10"]
            if faz == "valid" and prot == "full":
                continue
            ay = c["ayristirma"]
            nk = "{:,}".format(c["n_kullanici"])
            for k, met, ad in [("toplam", "ayristirma_toplam", "toplam (P2 örnek-ort − P1)"),
                               ("agirlik", "ayristirma_agirlik_ornek_vs_kullanici", "ağırlık (örnek-ort − kullanıcı-ort, P2)"),
                               ("sabit_populasyon", "ayristirma_bolme_sabit_populasyon", "bölme/zaman/train, sabit popülasyon (%s kullanıcı)" % nk),
                               ("populasyon", "ayristirma_populasyon", "popülasyon (P1 %s − P1 6,040)" % nk)]:
                kayit("H02", met, ad, ay[k], t2p, "karsilastirma['%s']['%s']['ndcg@10'].ayristirma.%s" % (faz, prot, k), bolum=faz, protokol=prot,
                      ga95=ay.get("sabit_populasyon_GA95_esli") if k == "sabit_populasyon" else None, veri_seti=VERI_P2P1,
                      aciklama="post-hoc betimsel ayrıştırma, kartın ablasyonu değil; sabit popülasyon bileşeni saf model etkisi değildir "
                               "(hedef kümesi, zaman penceresi, train farkı birlikte)",
                      yontem_ga="eşli kullanıcı bootstrap" if k == "sabit_populasyon" else None)
            kayit("H02", "%s_ndcg@10_P1_P2_kullanicilari" % onek, "P1 LOO (ebeveyn), P2 %s kullanıcıları" % faz, ay["P1_ayni_kullanicilar"], t2p,
                  "karsilastirma['%s']['%s']['ndcg@10'].ayristirma.P1_ayni_kullanicilar" % (faz, prot), bolum=faz, protokol=prot,
                  n_kullanici=c["n_kullanici"], veri_seti=VERI_P1ALT % (faz, nk))
            kayit("H02", "%s_ndcg@10_P1_diger_kullanicilar" % onek, "P1 LOO (ebeveyn), diğer kullanıcılar", ay["P1_diger_kullanicilar"], t2p,
                  "karsilastirma['%s']['%s']['ndcg@10'].ayristirma.P1_diger_kullanicilar" % (faz, prot), bolum=faz, protokol=prot,
                  n_kullanici=6040 - c["n_kullanici"],
                  veri_seti="MovieLens-1M (filtresiz, P1 TO+LOO); P2 %s penceresi DIŞINDAKİ %s kullanıcı" % (faz, "{:,}".format(6040 - c["n_kullanici"])))
    # merdiven oranları (P2; P1 oranları ilk açılışın ORN kayıtlarında)
    for k, v in ta2["merdiven"].items():
        if k.startswith("P1|"):
            continue
        m, oran, faz, b = k.split("|")
        prot = oran.split("/")[0]
        kayit("H02", "oran_%s_%s/full_%s" % (m, prot, b), "P2 global zamansal RS 8:1:1", v[0], t2p, "merdiven['%s'] = [ort, std, n] (seed başına oran)" % k,
              bolum=faz, protokol=prot, std=v[1], n=v[2], birim="×", ortalama_birimi=birim_ad[b], veri_seti=VERI_P2T if faz == "test" else VERI_P2V)
    # valid ↔ test oranı (NDCG@10)
    for prot in PROTOKOLLER:
        vt = ta2["valid_test"][prot]["ndcg@10"]
        for k, ad in [("P2_test_bolu_valid_ornek", "P2 örnek-ort"), ("P2_test_bolu_valid_kullanici", "P2 kullanıcı-ort"), ("P1_test_bolu_valid", "P1 LOO (ebeveyn)")]:
            kayit("H02", "test_bolu_valid_ndcg@10", ad, vt[k], t2p, "valid_test['%s']['ndcg@10'].%s" % (prot, k), protokol=prot, birim="×",
                  veri_seti=VERI_P2P1 if k.startswith("P2") else VERI,
                  isaret_korunuyor_ornek=vt["isaret_ornek_korunuyor"], isaret_korunuyor_kullanici=vt["isaret_kullanici_korunuyor"],
                  aciklama="P2'de seçilen modelin test aktarımı zayıf; kart 'Ölçemez 3' olasılığını yazmıştı, büyüklük ön-kayıtlı değildi (karar-ek §1.3(4))")
    # RecBole birleşik (ikincil)
    for prot in ("pop100", "uni100"):
        for m in METRIKLER:
            for faz in ("test", "valid"):
                rb = ta2["recbole_birlesik"][prot][m][faz]
                kayit("H02", "%s_%s_recbole_birlesik" % ("test" if faz == "test" else "val", m), "P2, RecBole 1.2.1 kullanıcı-birleşik satır (İKİNCİL)",
                      rb["recbole_birlesik"][0], t2p, "recbole_birlesik['%s']['%s']['%s'].recbole_birlesik = [ort, std, n]" % (prot, m, faz),
                      bolum=faz, protokol=prot, std=rb["recbole_birlesik"][1], n=rb["recbole_birlesik"][2], ornek_basina_ana_deger=rb["ornek"][0],
                      veri_seti=VERI_P2T if faz == "test" else VERI_P2V,
                      uyari="İkincil: RecBole NegSampleEvalDataLoader P2'de kullanıcının tüm örneklerini tek çok-pozitifli satıra yazar; ana değer örnek başına (test-acilis-h02.md §3). K4(c) olarak katkıya alınması kullanıcı kararıdır (karar-ek KK-1 iii); 'önceki çalışma bulamadık' için tarama yapılmadı")
    # kimlik kapısı (katı ölçüt GEÇMEDİ; onaylı toleransla geçti)
    kp_dir = os.path.join(DWS, "varyantlar", "K5_test_H02", "kapi")
    kati_gecen = tol_gecen = 0
    for s in SEEDS:
        kt = jload(os.path.join(kp_dir, "kimlik_kapisi_s%s.kati_olcut_GECMEDI.json" % s))
        tl = jload(os.path.join(kp_dir, "kimlik_kapisi_s%s.json" % s))
        tn = jload(os.path.join(kp_dir, "kapi_tani_s%s.json" % s))
        to = tl["kapi"]["tolerans_olcum"] if "tolerans_olcum" in tl["kapi"] else tl["tolerans_olcum"]
        denetle(to == ta2["kimlik_kapisi"][s]["tolerans_olcum"], "kimlik kapısı tolerans ölçümü json ile uyuşmuyor s%s" % s)
        denetle(to["farkli_ornek"] == tn["best"]["uyusmayan_ornek"], "kimlik kapısı farklı örnek sayısı kapi_tani ile uyuşmuyor s%s" % s)
        denetle(tn.get("test_degerlendirildi") is False, "kapi_tani test_degerlendirildi False değil s%s" % s)
        kati_gecen += 1 if kt["kapi"]["gecti"] else 0
        tol_gecen += 1 if tl["kapi"]["gecti"] else 0
        kayit("H02", "kimlik_kapisi_farkli_ornek", "P2 checkpoint (best) GPU↔CPU valid yeniden üretimi", to["farkli_ornek"],
              ["DWS/varyantlar/K5_test_H02/kapi/kimlik_kapisi_s%s.json" % s, "DWS/varyantlar/K5_test_H02/kapi/kimlik_kapisi_s%s.kati_olcut_GECMEDI.json" % s,
               "DWS/varyantlar/K5_test_H02/kapi/kapi_tani_s%s.json" % s],
              "tolerans_olcum.farkli_ornek; kati: kapi.gecti; kapi_tani: best.uyusmayan_ornek, last.oran", bolum="valid", protokol="full", seed=s,
              n_ornek=99416, kati_olcut_gecti=kt["kapi"]["gecti"], tolerans_gecti=tl["kapi"]["gecti"], max_abs_delta_sira=to["max_abs_delta_sira"],
              top10_siniri_gecen=to["top10_siniri_gecen"], ornek_ndcg_farki_toplam=to["ornek_ndcg_farki_toplam"],
              karsit_ornek_last_pth_farkli_oran=tn["last"]["oran"], tolerans_zaman_utc=tl.get("zaman_utc"),
              tolerans_onay=tl["kapi"]["tolerans"]["onay"], veri_seti=VERI_P2V,
              uyari="I-7: katı (örnek düzeyi birebir) ölçüt GEÇMEDİ; tolerans testten önce, kullanıcı onaylı (karar-ek §4). Deney kaydında iki açılış ayrı ve bu durum beyan edilir")
    kayit("H02", "kimlik_kapisi_gecen_seed", "katı ölçüt / onaylı tolerans", tol_gecen, "DWS/varyantlar/K5_test_H02/kapi/", "kimlik_kapisi_s*.json kapi.gecti; *.kati_olcut_GECMEDI.json kapi.gecti",
          n=3, kati_gecen_seed=kati_gecen, tolerans_gecen_seed=tol_gecen, bolum="valid", protokol="full", veri_seti=VERI_P2V,
          aciklama="Katı ölçüt 0/3 (farklı örnek 5/4/9), toleranslı ölçüt 3/3; zaman sırası: katı 00:45 → tolerans 01:00–01:01 → analiz.py 01:04 → ilk test koşumu 01:07 (karar-ek §1.1)")
    # P2 test kitlesi
    kf = ta2["karsilastirma"]["test"]["full"]["ndcg@10"]
    kayit("H02", "test_n_kullanici", "P2 test kümesi", kf["n_kullanici"], t2p, "karsilastirma['test']['full']['ndcg@10'].n_kullanici",
          bolum="test", n_ornek=kf["n_ornek"], valid_n_kullanici=ta2["karsilastirma"]["valid"]["full"]["ndcg@10"]["n_kullanici"], veri_seti=VERI_P2T)
    od = kf["ornek_dagilimi"]
    kayit("H02", "en_aktif_yuzde10_kullanici_ornek_payi", "P2 test", od["en_aktif_%10_payi"], t2p, "karsilastirma['test']['full']['ndcg@10'].ornek_dagilimi",
          bolum="test", protokol="full", tek_ornekli_kullanici=od["tek_ornekli_kullanici"],
          kullanici_basina_ornek_min_q25_medyan_ort_q75_maks=od["min_q25_medyan_ort_q75_maks"], veri_seti=VERI_P2T)
    for kv_, ad in [("le50", "gecmis_le50"), ("51_200", "gecmis_51_200"), ("gt200", "gecmis_gt200")]:
        g = kf["gecmis_kovasi"][kv_]
        kayit("H02", "test_ndcg@10_ornek_ort_kova", "P2 global zamansal RS 8:1:1", g["ornek_ort"], t2p,
              "karsilastirma['test']['full']['ndcg@10'].gecmis_kovasi['%s']" % kv_, bolum="test", protokol="full", kova=ad, n_ornek=g["n_ornek"],
              seed_degerleri={s: ta2["ana"]["full"]["alt_grup_seed"][s]["test_ndcg@10_%s" % ad] for s in SEEDS}, veri_seti=VERI_P2T)
    h02i = jload(os.path.join(DWS, "sonuclar", "H02_ikincil.json"))
    for kv_, ad in [("le50", "gecmis_le50"), ("51_200", "gecmis_51_200"), ("gt200", "gecmis_gt200")]:
        g = h02i["gecmis_kovasi_P2"][kv_]
        kayit("H02", "val_ndcg@10_ornek_ort_kova", "P2 global zamansal RS 8:1:1", g["ndcg_ornek_ort_3seed"], "DWS/sonuclar/H02_ikincil.json",
              "gecmis_kovasi_P2['%s']" % kv_, bolum="valid", protokol="full", kova=ad, n_ornek=g["n_ornek"], n_kullanici=g["n_kullanici"],
              seed_degerleri=g["seed"], veri_seti=VERI_P2V)
    az = ta2["acilis_zamani"]
    kayit("H02", "ikinci_test_acilisi", "K5 ikinci açılış (H02_P2; 4 protokol × 3 seed)", "%s → %s" % (az["ilk_baslangic"], az["son_bitis"]), t2p,
          "acilis_zamani", bolum="test", kosum=12, ilk_acilis="2026-10-12T22:53:04 → 2026-10-13T00:23:13 (test-acilis.md)",
          ckpt_ayni_sha_4_protokol=all(ta2["checkpoint"][s]["ayni_sha_4_protokol"] for s in SEEDS), eksik=ta2["eksik"], veri_seti=VERI_P2T,
          uyari="İkinci açılış; seçim/arama yok, test sonucuna bakılarak yeniden koşum yok. Not: pop100 s42 ilk denemesi test çıktısı üretmeden kesildi ve yeniden başlatıldı (KAY kayıtları)")

    # ---------------- D2T: D-2 teşhisi (test sonrası, yalnız valid + sentetik)
    d2p = "DWS/sonuclar/D2_teshis.json"
    d2 = jload(os.path.join(DWS, "sonuclar", "D2_teshis.json"))
    ACK = "test-sonrası teşhis (D-2): L200 checkpoint'leri, girdi son 50 öğeye kırpık valid + birim denetimleri; eğitim yok, test yok, H03 kararı değişmedi"
    DIL = "Dil: 'aynı son-50 girdide L200 < L50; kırpma farkı kapatmıyor'. 'L200 ağırlıkları kötü', 'konum gömmesi bozuk', 'uzun bağlam zararlı' denmez"
    teshis = {s: jload(os.path.join(DWS, "runs", "D2_teshis_s%s" % s, "teshis.json")) for s in SEEDS}
    dn = {s: done("D2_teshis_s%s" % s)[1]["metrics"] for s in SEEDS}
    beklenti_sha = sha256_dosya(os.path.join(DWS, "varyantlar", "D2_teshis", "BEKLENTI.md"))
    betik_sha = sha256_dosya(os.path.join(DWS, "varyantlar", "D2_teshis", "teshis.py"))
    kol_on = {"U": "kesiksiz", "T": "kirpik50", "B": "L50"}
    for i, s in enumerate(SEEDS):
        denetle(teshis[s]["onkayit"]["sha256"] == beklenti_sha, "D2 ön-kayıt sha güncel BEKLENTI.md ile uyuşmuyor s%s" % s)
        denetle(teshis[s]["betik_sha256"] == betik_sha, "D2 betik sha güncel teshis.py ile uyuşmuyor s%s" % s)
        denetle(all(v["esit"] for v in teshis[s]["muhur"].values()), "D2 mühür eşleşmedi s%s" % s)
        du = jload(os.path.join(DWS, "varyantlar", "D2_teshis", "duman", "s%s" % s, "teshis_birim_duman.json"))
        denetle(du["b9_son_konum_sayimi"]["ozet"] == teshis[s]["b9_son_konum_sayimi"]["ozet"], "D2 b9 duman != tam s%s" % s)
        for kova in ["tumu", "gecmis_le50", "gecmis_51_200", "gecmis_gt200", "gecmis_gt50"]:
            for kol, on in kol_on.items():
                v = dn[s]["teshis_%s_ndcg@10_%s" % (on, kova)]
                denetle(abs(v - d2["kova"][kova]["%s_ndcg@10_seed" % kol][i]) < 1e-6, "D2 .done != D2_teshis.json %s %s s%s" % (kol, kova, s))
        # U = H03 L200 valid, B = L50 valid (4 ondalık)
        denetle(abs(round(dn[s]["teshis_kesiksiz_ndcg@10_tumu"], 4) - round(done("H03_len200_tam_s%s" % s)[1]["metrics"]["val_ndcg@10"], 4)) < 1.1e-4,
                "D2 U != H03 L200 valid s%s" % s)
        denetle(abs(round(dn[s]["teshis_L50_ndcg@10_tumu"], 4) - round(done("baseline_L50_tam_s%s" % s)[1]["metrics"]["val_ndcg@10"], 4)) < 1.1e-4,
                "D2 B != L50 valid s%s" % s)
    KOLAD = {"U": "U: L200 kesiksiz", "T": "T: L200, girdi son 50 öğeye kırpık (genişlik 200)", "B": "B: L50 (A100)"}
    KOVAN = {"tumu": "tümü", "gecmis_le50": "≤50", "gecmis_51_200": "51–200", "gecmis_gt200": ">200", "gecmis_gt50": ">50 havuzu"}
    for kova in ["gecmis_le50", "gecmis_51_200", "gecmis_gt200", "gecmis_gt50", "tumu"]:
        kv = d2["kova"][kova]
        for kol in ["U", "T", "B"]:
            kayit("D2T", "ndcg@10", KOLAD[kol], kv["%s_ndcg@10_ort" % kol], [d2p] + ["DWS/runs/D2_teshis_s%s/.done" % s for s in SEEDS],
                  "kova['%s'].%s_ndcg@10_ort / _std / _seed; .done → metrics.teshis_%s_ndcg@10_%s" % (kova, kol, kol_on[kol], kova),
                  bolum="valid", protokol="full", kova=kova, kova_ad=KOVAN[kova], n_kullanici=kv["n"], std=kv["%s_ndcg@10_std" % kol], n=3,
                  seed_degerleri=dict(zip(SEEDS, kv["%s_ndcg@10_seed" % kol])), hit10_ort=kv["%s_hit@10_ort" % kol], aciklama=ACK)
        for k, ad in [("dTU", "T − U"), ("dTB", "T − B"), ("dUB", "U − B")]:
            g = kv["%s_GA95" % k]
            kayit("D2T", "fark_ndcg@10", ad, kv["%s_ort" % k], d2p, "kova['%s'].%s_ort / _GA95 / _seed" % (kova, k), bolum="valid", protokol="full",
                  kova=kova, kova_ad=KOVAN[kova], n_kullanici=kv["n"], std=kv["%s_std" % k], seed_farklari=dict(zip(SEEDS, kv["%s_seed" % k])),
                  ga95=g, ga_kapsar_sifir=(g[0] <= 0 <= g[1]), fark_hit10_ort=kv["%s_hit@10_ort" % k],
                  yontem_ga="kullanıcı metriği 3 seed üzerinden ortalanır, kova içinde yüzdelik bootstrap B=%d rng %d; seed varyansı dahil değil" % (
                      d2["bootstrap"]["B"], d2["bootstrap"]["rng"]),
                  aciklama=ACK, uyari=DIL if k == "dTB" else None)
    kayit("D2T", "onkayitli_okuma", ">50 havuzu (ön-kayıtlı okuma kuralı O1–O4)", d2["okuma_gecmis_gt50"].split(" ")[0], d2p, "okuma_gecmis_gt50",
          bolum="valid", protokol="full", okuma_metni=d2["okuma_gecmis_gt50"],
          kural="O1: GA(T−B) üst < 0 ve GA(T−U) alt ≤ 0 (BEKLENTI.md satır 81)", aciklama=ACK,
          uyari="O1 adı 'ağırlık kaynaklı' olsa da iki mekanizmayı ayıramaz (genel L200 ağırlık zayıflığı vs M-RB seyrek denetlenen son-sorgu konumu); M-RB yalnız 'sınanmadı' varsayımı (karar-ek §2.3, KK-3)")
    kg = d2["karar_girdisi"]
    kayit("D2T", "konum_padding_yolu_ARIZA", "ön-kayıtlı mekanik karar", kg["konum_padding_yolu_ARIZA"], d2p, "karar_girdisi.konum_padding_yolu_ARIZA",
          bolum="valid", gerekce=kg["gerekce"], b6_destekleyici_egitilmemis_imza=kg["destekleyici_b6_egitilmemis_imza_ya_da_bicim"],
          a5_ariza_sinyali=d2["a5_ariza_sinyali"], incele=d2["incele"], aciklama=ACK)
    det = d2["deterministik"]
    for anahtar, met, ad in [("a1_kimlik", "a1_kimlik_gecen_seed", "a1: kesiksiz L200 valid = H03 kayıtlı sonuç (4 ondalık + kovalar + preds_valid)"),
                             ("a3_ariza", "a3_le50_kirpma_islemsiz_seed", "a3: ≤50 kovasında kırpma işlemsiz (sıra farkı 0)"),
                             ("a4_ariza", "a4_genislik200_vs_50_ayni_seed", "a4: girdi genişliği 200 ile 50 aynı sonuç")]:
        gecen = sum(1 for s in SEEDS if (det[s][anahtar] is True if anahtar == "a1_kimlik" else det[s][anahtar] is False))
        kayit("D2T", met, ad, gecen, [d2p] + ["DWS/runs/D2_teshis_s%s/teshis.json" % s for s in SEEDS], "deterministik[seed].%s; teshis.json a.*" % anahtar,
              n=3, bolum="valid", aciklama=ACK,
              ek_olcum={s: ({"U_ndcg@10": teshis[s]["a"]["a1_kimlik"]["kullanici_bazli_ndcg@10"], "ref": teshis[s]["a"]["a1_kimlik"]["ref_val_ndcg@10"]}
                            if anahtar == "a1_kimlik" else
                            {k2: v2 for k2, v2 in teshis[s]["a"]["a3_le50_islemsiz" if anahtar == "a3_ariza" else "a4_genislik_200_vs_50"].items()
                             if k2 in ("sira_farkli_kullanici", "max_abs_skor_farki", "ndcg_degisen", "n")}) for s in SEEDS})
    bnames = ["b1_padding_genisligi", "b2_nedensel_maske", "b3_padding_maskesi", "b4_gather_indexes", "b5_konum_indeksleme",
              "b6_konum_tablosu", "b7_gradyan_akisi", "b8_determinizm"]
    gecen_ck = sum(1 for s in SEEDS for kol in ("birim_L200", "birim_L50") if all(det[s][kol][b] for b in bnames))
    kayit("D2T", "birim_b1_b8_gecen_checkpoint", "b1–b8 birim denetimleri (L200 + L50 × 3 seed)", gecen_ck, [d2p] + ["DWS/runs/D2_teshis_s%s/teshis.json" % s for s in SEEDS],
          "deterministik[seed].birim_L200 / birim_L50", n=6, bolum="sentetik", denetimler=bnames, aciklama=ACK,
          uyari="b6 karar girdisine katılmaz (BEKLENTI Ek 1); b6 'destekleyici' alanında eğitilmemiş imza yok")
    b6 = {s: {k: round(v["norm_medyan"], 3) for k, v in teshis[s]["birim"]["H03_len200"]["b6_konum_tablosu"]["gruplar"].items()} for s in SEEDS}
    kayit("D2T", "b6_L200_konum_satiri_norm_medyan_50_198", "L200 konum tablosu satır normu medyanı (satır 50–198)", None,
          ["DWS/runs/D2_teshis_s%s/teshis.json" % s for s in SEEDS], "birim.H03_len200.b6_konum_tablosu.gruplar.*.norm_medyan",
          seed_degerleri={s: teshis[s]["birim"]["H03_len200"]["b6_konum_tablosu"]["gruplar"]["50_198"]["norm_medyan"] for s in SEEDS},
          seed_0_49={s: teshis[s]["birim"]["H03_len200"]["b6_konum_tablosu"]["gruplar"]["0_49"]["norm_medyan"] for s in SEEDS},
          init_bandinda_oran_50_198={s: teshis[s]["birim"]["H03_len200"]["b6_konum_tablosu"]["gruplar"]["50_198"]["init_bandinda_oran"] for s in SEEDS},
          init_bandi=d2["esikler"]["init_bandi"], bolum="sentetik", aciklama=ACK + "; 50–198 satırları başlangıç bandı dışında, yani eğitilmiş")
    b9 = teshis["42"]["b9_son_konum_sayimi"]
    b9p = ["DWS/runs/D2_teshis_s%s/teshis.json" % s for s in SEEDS] + ["DWS/varyantlar/D2_teshis/duman/s%s/teshis_birim_duman.json" % s for s in SEEDS]
    for k, ad, ek in [("L50_konum49", "L50, son-sorgu konumu 49", {}),
                      ("L200_konum49", "L200, son-sorgu konumu 49", {}),
                      ("L200_konum50_198_medyan", "L200, son-sorgu konumları 50–198 (konum başına medyan)",
                       {"min": b9["ozet"]["L200_konum50_198_min"], "maks": b9["ozet"]["L200_konum50_198_max"]}),
                      ("L200_konum199", "L200, son-sorgu konumu 199", {}),
                      ("L200_son_konumu_ge50_oran", "L200 eğitim öneklerinden son konumu ≥50 olanların oranı", {})]:
        kayit("D2T", "b9_son_sorgu_konum_sayisi" if "oran" not in k else "b9_son_konum_ge50_orani", ad, b9["ozet"][k], b9p,
              "b9_son_konum_sayimi.ozet.%s (3 seed ve duman ile özdeş)" % k, bolum="train", train_hedef_toplam=b9["train_hedef_toplam"],
              aciklama=ACK + "; eğitimde son-sorgu konumu olarak denetlenme sayısı (M-RB tutarlılık gözlemi, sınanmadı)", **ek)
    duman = jload(os.path.join(DWS, "varyantlar", "D2_teshis", "duman", "s42", "teshis_birim_duman.json"))
    kayit("D2T", "onkayit_sha256", "BEKLENTI.md (tam koşum anında = güncel dosya)", teshis["42"]["onkayit"]["sha256"],
          ["DWS/runs/D2_teshis_s%s/teshis.json" % s for s in SEEDS] + ["DWS/varyantlar/D2_teshis/BEKLENTI.md"], "onkayit.sha256; shasum(BEKLENTI.md)",
          duman_onkayit_sha256=duman["onkayit"]["sha256"], duman_zaman_utc=duman["zaman_utc"], tam_ilk_valid_zaman_utc=teshis["42"]["zaman_utc"],
          betik_sha256_tam=teshis["42"]["betik_sha256"], betik_sha256_duman=duman["betik_sha256"], bolum="valid", aciklama=ACK,
          uyari="Ön-kayıt e5e20127 (duman) → eca73ea6 (tam) arasındaki değişiklik Ek 1'de beyanlı ve (a) ölçümünden ÖNCE; ilk hâlin sha'sı ve bayt farkı arşivde yok (makalede tek cümle sınırlılık)")
    kayit("D2T", "muhur_eslesen_checkpoint", "H03_MUHUR.json (L200 + L50 × 3 seed)", sum(1 for s in SEEDS for v in teshis[s]["muhur"].values() if v["esit"]),
          ["DWS/runs/D2_teshis_s%s/teshis.json" % s for s in SEEDS], "muhur[*].esit", n=6, bolum="valid", aciklama=ACK)

    # ---------------- KRR: karar eki (deney-tahlilci, 2026-10-13) + kullanıcı kararları (brief)
    ke = "DWS/sonuclar/karar-ek-2026-10-13.md"
    br = "MWS/notes/brief.md"
    for met, yon, deg, konum, ek in [
        ("onay", "H02 kural 5 → KÜÇÜK ETKİ (valid, n=3)", "ONAY", "§3 tablo satır 1; §1.4", {"kayitlar": ["H02-004"]}),
        ("onay", "H02 aşama 3 İHLAL kapanışı (s2020 9256.5 sn > 9000)", "ONAY", "§3 tablo satır 2", {"kayitlar": ["H02-015"]}),
        ("onay", "H03 kural 1 → ÖLDÜR", "ONAY", "§3 tablo satır 3", {}),
        ("onay", "H03 kural 5 (Δ_val < −0.005 → İNCELE) eşiğe yakınlık", "ONAY (tetiklenmedi), not kapandı", "§3 tablo satır 4",
         {"not_": "İNCELE'nin istediği konum/maske/padding denetimi D-2'de yapıldı, arıza yok; makalede 'eşiğe yakın, denetim test sonrası' yazılır"}),
        ("onay", "H01 → BULGU", "ONAY", "§3 tablo satır 5", {}),
        ("bayrak", "D-2 (H03 literatüre ters yön)", "KIRMIZI → SARI (kapandı, arıza yok)", "§0; §2.4; §4", {"okuma": "O1"}),
        ("bayrak", "D-5 (H02 valid işaret dönüşü testte tekrarlanmadı; popülasyon bileşeni baskın)", "SARI (dil kuralı)", "§4 D-5", {}),
        ("bayrak", "I-7 (ikinci açılışta katı kimlik ölçütü geçmedi; tolerans testten önce, onaylı)", "SARI (şeffaflık)", "§4 I-7", {}),
        ("bayrak", "I-8 (H02 test uni100 s2020 süresi Mac uykusuyla şişti)", "SARI (şeffaflık): toplam süre hesaplama maliyeti olarak raporlanmaz", "§1.1; §4 I-8; §6",
         {"not_": "Metrik etkilenmedi (kontrol valid birebir). Süre sayıları KAY kayıtlarında (.done kaynaklı)"}),
        ("kullanici_karari", "KK-1: K4(b) daraltılır → 'ortalama birimi ve popülasyon bileşimi raporlanan farkı kaydırıyor (valid + test)'", "(i) seçildi",
         "karar-ek §5 KK-1; brief.md 'Güncelleme 2026-10-13'", {"metin_onerisi": "karar-ek §1.5–1.6"}),
        ("kullanici_karari", "KK-2: tez cümlesi", "DEĞİŞMEZ ((i) seçildi)", "karar-ek §5 KK-2; brief.md 'Güncelleme 2026-10-13'", {}),
        ("kullanici_karari", "KK-3: M-RB mekanizması", "yalnız Tartışma'da 'sınanmadı' varsayımı; yeni deney yok ((i) seçildi)",
         "karar-ek §5 KK-3; brief.md 'Güncelleme 2026-10-13'", {}),
    ]:
        kayit("KRR", met, yon, deg, [ke] + ([br] if met == "kullanici_karari" else []), konum, kaynak="yazilim",
              aciklama="karar eki (deney-tahlilci mod 3, 2026-10-13); karar.md değişmedi" if met != "kullanici_karari" else "kullanıcı kararı (brief.md güncellemesi 2026-10-13)",
              **ek)
    kayit("KRR", "bayrak_toplam", "karar.md (11) + karar eki (3)", 14, ke, "§0 tablo 'Yeni bayraklar' satırı ('Toplam: 11 + 3 = 14')",
          dagilim="S 1 · D 5 · I 8", aciklama="D-2 SARI'ya indi")

    # ---------------- ZAY-029+: popülerlik kademesi eşikleri (hata-analizi.md satır 22 tanımı)
    ke_ = oz["kademe_esik"]
    hd = oz["hedef_kademe_dagilimi"]
    tanim = "train sayımına göre sıralanan öğelerin ilk %20'si head, sonraki %30'u torso, kalan %50'si tail (hata-analizi.md satır 22)"
    kayit("ZAY", "populerlik_kademe_oge_sayisi", "head (ilk %20)", ke_["head_oge"], ozr, "kademe_esik.head_oge / head_min_pop / head_etkilesim_payi",
          kova="head", min_pop_train=ke_["head_min_pop"], train_etkilesim_payi=ke_["head_etkilesim_payi"], hedef_sayisi_valid=hd["head"],
          oge_sayisi_train=ke_["oge_sayisi_train"], bolum="valid", aciklama=tanim + "; eşik bir tercih (hata-analizi.md satır 178)")
    kayit("ZAY", "populerlik_kademe_oge_sayisi", "torso (sonraki %30)", ke_["torso_oge"], ozr, "kademe_esik.torso_oge / torso_min_pop",
          kova="torso", min_pop_train=ke_["torso_min_pop"], hedef_sayisi_valid=hd["torso"], oge_sayisi_train=ke_["oge_sayisi_train"], bolum="valid", aciklama=tanim)
    kayit("ZAY", "populerlik_kademe_oge_sayisi", "tail (kalan %50)", ke_["tail_oge"], ozr, "kademe_esik.tail_oge",
          kova="tail", hedef_sayisi_valid=hd["tail"], oge_sayisi_train=ke_["oge_sayisi_train"], bolum="valid", aciklama=tanim)
    denetle(ke_["head_oge"] + ke_["torso_oge"] + ke_["tail_oge"] == ke_["oge_sayisi_train"], "kademe öğe sayıları toplamı tutmuyor")
    denetle(hd["head"] + hd["torso"] + hd["tail"] == 6040, "kademe hedef dağılımı 6,040 değil")

    # ---------------- KAY-036+: ilk açılış sonrası koşum grupları ve güncel toplamlar
    for g in YENI_GRUPLAR:
        lst = gruplar.get(g, [])
        rcs = [x[1].get("rc") for x in lst]
        kayit("KAY", "kosum_sayisi", g, len(lst), "DWS/runs/*/.done", "dizin taraması (%s)" % ", ".join(x[0] for x in lst[:3]) + ("…" if len(lst) > 3 else ""),
              rc0=sum(1 for x in rcs if x == 0), toplam_done_sure_sn=round(sum((x[1].get("sure_sn") or 0) for x in lst), 1),
              medyan_done_sure_sn=(round(st.median([(x[1].get("sure_sn") or 0) for x in lst]), 1) if lst else None),
              medyan_sure_full_maskeli_sn=(round(st.median([x[1].get("sure_sn") or 0 for x in lst if ("_full_" in x[0] or "_maskeli_" in x[0])]), 1)
                                           if g.startswith("H02") else None),
              medyan_sure_pop100_uni100_sn=(round(st.median([x[1].get("sure_sn") or 0 for x in lst if ("_pop100_" in x[0] or "_uni100_" in x[0])]), 1)
                                            if g.startswith("H02") else None),
              cihazlar=sorted(set((x[3].get("cihaz") or "?").split(" —")[0] for x in lst)),
              uyari=("I-8: toplam süre bir uyku olayıyla şişmiş (uni100 s2020); hesaplama maliyeti olarak raporlanmaz, koşum başına medyan verilir"
                     if g.startswith("H02") else "Test sonrası teşhis; yalnız valid + sentetik girdi"))
    kayit("KAY", "kosum_sayisi_toplam_guncel", "DWS/runs (2026-10-13 taraması; H02 test + D2 dahil)", sum(len(v) for v in gruplar.values()), "DWS/runs/",
          "dizin taraması (BILDIRIM.log/README.md hariç)", rc0=sum(1 for v in gruplar.values() for x in v if x[1].get("rc") == 0),
          ilk_acilis_sonu=sum(len(v) for k, v in gruplar.items() if k not in YENI_GRUPLAR))
    kayit("KAY", "kesik_oturum_dizini_guncel", "DWS/runs_kesik (2026-10-13 taraması)", len(kesik), "DWS/runs_kesik/", "dizin taraması (kapıya girmez)",
          ilk_acilis_sonu=len([x for x in kesik if not x.startswith(("H02_P2-test", "D2_teshis"))]))
    kk = [x for x in kesik if x.startswith("H02_P2-test")]
    for x in kk:
        so = open(os.path.join(DWS, "runs_kesik", x, "stdout.log"), encoding="utf-8").read()
        hb = jload(os.path.join(DWS, "runs_kesik", x, ".heartbeat"))
        test_cikti = any(t in so for t in ("test(", "test (", "test_ndcg", "TEST"))
        kayit("KAY", "kesik_test_kosumu", x, 1, ["DWS/runs_kesik/%s/stdout.log" % x, "DWS/runs_kesik/%s/.heartbeat" % x, "DWS/varyantlar/K5_test_H02/kos.log.kesik1"],
              "stdout.log (son satır: valid geçişi + kimlik kapısı notu); .heartbeat", bolum="test", stdout_test_ciktisi_var=test_cikti,
              son_kalp_atisi=hb.get("zaman"), gecen_sn=hb.get("gecen_sn"),
              uyari="H02 ikinci açılışında pop100 s42 koşumu 01:08'de başladı, valid geçişinden sonra test çıktısı yazılmadan kesildi (son kalp atışı %s); "
                    "11:33'te aynı komutla yeniden koşuldu (kos.log). Test değeri gözlenmeden kesildiği için seçim değildir; ama test-acilis-h02.md "
                    "'her koşum bir kez koştu' ifadesi bu koşum için 'bir kez tamamlandı' olarak okunmalı" % hb.get("zaman"))
        denetle(not test_cikti, "kesik test koşumu stdout'unda test çıktısı var: %s" % x)
    u = done("H02_P2-test_uni100_s2020")[1]
    so = open(os.path.join(DWS, "runs", "H02_P2-test_uni100_s2020", "stdout.log"), encoding="utf-8").read().splitlines()
    vs = None
    for i, ln in enumerate(so, start=1):
        mm = re.search(r"valid\(uni100\) RecBole .*\(([0-9.]+)s\)", ln)
        if mm:
            vs = (float(mm.group(1)), i)
    kayit("KAY", "kosum_sure_sn", "H02_P2-test_uni100_s2020", u["sure_sn"], ["DWS/runs/H02_P2-test_uni100_s2020/.done", "DWS/runs/H02_P2-test_uni100_s2020/stdout.log"],
          ".done → sure_sn, metrics.degerlendirme_sure_sn; stdout.log satır %s (valid geçişi)" % (vs[1] if vs else "?"), birim="sn",
          degerlendirme_sure_sn=u["metrics"].get("degerlendirme_sure_sn"), valid_gecisi_sn=(vs[0] if vs else None),
          uyari="I-8: Mac düşük pil uykusu (pmset 2026-10-13 14:03:35 'Low Power Sleep … Charge:1%', 21:02:13 uyanma; karar-ek §1.1). Metrik etkilenmedi (kontrol valid birebir); süre hesaplama maliyeti olarak RAPORLANAMAZ")
    kayit("KAY", "h02_test_toplam_sure_sn", "K5 ikinci açılış (12 koşum, CPU)", ta2["acilis_zamani"]["toplam_kosum_sn"], t2p, "acilis_zamani.toplam_kosum_sn",
          birim="sn", uyari="I-8: bir koşumun uykuyla şişmiş süresini içerir; hesaplama maliyeti olarak raporlanmaz")


def main():
    ta = jload(os.path.join(DWS, "sonuclar", "test-acilis.json"))
    mozet_p = os.path.join(DWS, "sonuclar", "hata-analizi-betik", "cikti", "maskeli_ozet.json")
    mozet = jload(mozet_p)
    koken_p = os.path.join(DWS, "sonuclar", "muhurlu", "K35_MASKELI_KOKEN.json")
    koken = jload(koken_p)
    koken_ok = koken.get("yeniden_uretim", {}).get("tum_esit")

    # ============================================================ 1. MERDİVEN (valid + test)
    valid_run = {
        ("ebeveyn", "full"): "h01a3_full_s%s",
        ("ebeveyn", "pop100"): "h01a3_pop100_s%s",
        ("ebeveyn", "uni100"): "h01a3_uni100_s%s",
        ("L50", "full"): "baseline_L50_tam_s%s",
        ("L50", "pop100"): "baseline_L50_pop100_s%s",
        ("L50", "uni100"): "baseline_L50_uni100_s%s",
        ("L200", "full"): "H03_len200_tam_s%s",
        ("L200", "pop100"): "H03_len200_pop100_s%s",
        ("L200", "uni100"): "H03_len200_uni100_s%s",
    }
    valid_kaynak_aciklama = {
        ("ebeveyn", "full"): "H01 aşama 3 (baseline_full_reeval; = baseline_ithal içe aktarım)",
        ("ebeveyn", "pop100"): "H01 aşama 3 pop100 (ön-kayıtlı)",
        ("ebeveyn", "uni100"): "H01 aşama 3 uni100 (RETROSPEKTİF / keşifsel, karar.md I-1)",
        ("L50", "full"): "H03 aşama 3 tam eğitim (A100, donanım-eşli kontrol)",
        ("L50", "pop100"): "Faz 1.5 G1 (makale için sonradan eklendi; ön-kayıtlı)",
        ("L50", "uni100"): "H03 ikincil uni100",
        ("L200", "full"): "H03 aşama 3 tam eğitim (A100)",
        ("L200", "pop100"): "Faz 1.5 G1 (makale için sonradan eklendi; ön-kayıtlı)",
        ("L200", "uni100"): "H03 ikincil uni100",
    }
    merdiven = {}  # (kol, prot, bolum, metrik) -> dict(ort, std, seeds, id)
    for kol in KOLLAR:
        for prot in PROTOKOLLER:
            # ---- valid
            seeds = {m: {} for m in METRIKLER}
            dosyalar = []
            for s in SEEDS:
                if prot == "maskeli":
                    p, v = maskeli_valid(kol, s)
                    ozet = mozet[MASKELI_OZET_ANAHTAR[kol] % s]
                    denetle(abs(v["ndcg@10"] - ozet["ndcg_maskeli"]) < 1e-9, "maskeli ndcg uyuşmuyor %s %s" % (kol, s))
                    denetle(abs(v["hit@10"] - ozet["hit_maskeli"]) < 1e-9, "maskeli hit uyuşmuyor %s %s" % (kol, s))
                    for m in METRIKLER:
                        seeds[m][s] = v[m]
                    dosyalar.append(rel(p))
                else:
                    run = valid_run[(kol, prot)] % s
                    p, d = done(run)
                    for m in METRIKLER:
                        seeds[m][s] = d["metrics"]["val_" + m]
                    dosyalar.append(rel(p))
            for m in METRIKLER:
                vals = [seeds[m][s] for s in SEEDS]
                o, sd = ort_std(vals)
                if prot == "maskeli":
                    konum = "sütun sira_maskeli → %s = ort(%s) (6,040 kullanıcı); NDCG/HR maskeli_ozet.json ile eşit" % (
                        m, {"ndcg@10": "1/log2(r+2)·[r<10]", "hit@10": "[r<10]", "mrr@10": "1/(r+1)·[r<10]"}[m])
                    uy = ("K3.5 geçmiş-maskeli yeniden puanlama kosum.py ile koşulmadı: .done damgası YOK. Köken "
                          "DWS/sonuclar/muhurlu/K35_MASKELI_KOKEN.json (bağımsız yeniden üretim tum_esit=%s). "
                          "Post-hoc, ön-kayıtsız protokol (karar.md §9.9). Valid maske = train öğeleri." % koken_ok)
                    if m == "mrr@10":
                        uy += " MRR@10 maskeli_ozet.json'da yok; CSV sira_maskeli'den bu betikte hesaplandı."
                else:
                    konum = ".done → metrics.val_%s (seed %s)" % (m, "/".join(SEEDS))
                    uy = None
                r = kayit("MRD", m, KOLLAR[kol][0], o, dosyalar, konum,
                          bolum="valid", protokol=prot, std=sd, n=3, seed_degerleri=seeds[m],
                          donanim=KOLLAR[kol][1], aciklama=valid_kaynak_aciklama.get((kol, prot), "K3.5 maskeli yeniden puanlama"),
                          uyari=uy)
                merdiven[(kol, prot, "valid", m)] = {"ort": o, "std": sd, "seeds": seeds[m], "id": r["id"], "kaynak": r["kaynak_dosya"]}
                # çapraz denetim: test-acilis.json valid (aynı protokol)
                tav = ta["ana"]["%s|%s" % (KOLLAR[kol][2], prot)][m]["valid"]
                denetle(abs(round(o, 4) - round(tav[0], 4)) <= 0.00011, "valid ort test-acilis ile uyuşmuyor %s %s %s: %s vs %s" % (kol, prot, m, o, tav[0]))
            # ---- test
            tseeds = {m: {} for m in METRIKLER}
            tdos = []
            for s in SEEDS:
                run = "%s-test_%s_s%s" % (KOLLAR[kol][2], prot, s)
                p, d = done(run)
                tdos.append(rel(p))
                for m in METRIKLER:
                    tseeds[m][s] = d["metrics"]["test_" + m]
                    ja = ta["ana"]["%s|%s" % (KOLLAR[kol][2], prot)][m]["seed"][s]
                    denetle(abs(ja - tseeds[m][s]) < 1e-12, "test seed .done != test-acilis.json %s" % run)
                # kontrol_valid
                kv = d["metrics"].get("kontrol_valid_ndcg@10")
                if prot != "maskeli":
                    vv = merdiven[(kol, prot, "valid", "ndcg@10")]["seeds"][s]
                    denetle(kv is None or abs(kv - vv) < 1e-4, "kontrol_valid uyuşmuyor %s: %s vs %s" % (run, kv, vv))
            for m in METRIKLER:
                vals = [tseeds[m][s] for s in SEEDS]
                o, sd = ort_std(vals)
                tj = ta["ana"]["%s|%s" % (KOLLAR[kol][2], prot)][m]["test"]
                denetle(abs(o - tj[0]) < 1e-9 and abs(sd - tj[1]) < 1e-9, "test ort/std uyuşmuyor %s %s %s" % (kol, prot, m))
                r = kayit("MRD", m, KOLLAR[kol][0], o, tdos + ["DWS/sonuclar/test-acilis.json"],
                          ".done → metrics.test_%s ; test-acilis.json → ana['%s|%s']['%s']['test'] = [ort, std, n]" % (m, KOLLAR[kol][2], prot, m),
                          bolum="test", protokol=prot, std=sd, n=3, seed_degerleri=tseeds[m], donanim=KOLLAR[kol][1],
                          aciklama="K5 test kilidi, tek açılış (2026-10-12T22:53 → 2026-10-13T00:23); yerel CPU çıkarım",
                          uyari=("Ebeveynin test full/uni100 değerleri önceki çalışmadan biliniyordu (beyan, test-acilis.md §1)"
                                 if kol == "ebeveyn" and prot in ("full", "uni100") else
                                 ("Test maskesi = train + valid öğeleri (valid'de yalnız train); test-acilis.md §3" if prot == "maskeli" else None)))
                merdiven[(kol, prot, "test", m)] = {"ort": o, "std": sd, "seeds": tseeds[m], "id": r["id"], "kaynak": r["kaynak_dosya"]}

    # ---- merdiven oranları (test-acilis.json merdiven / merdiven_ek)
    oranlar = {}
    for kol in KOLLAR:
        for prot in ["maskeli", "pop100", "uni100"]:
            for bolum in ["valid", "test"]:
                for m in METRIKLER:
                    if m == "ndcg@10":
                        k = "%s|%s/full|%s" % (KOLLAR[kol][2], prot, bolum)
                        v = ta["merdiven"][k]
                        konum = "merdiven['%s']" % k
                    else:
                        k = "%s|%s|%s/full|%s" % (KOLLAR[kol][2], m, prot, bolum)
                        v = ta["merdiven_ek"][k]
                        konum = "merdiven_ek['%s']" % k
                    r = kayit("ORN", "oran_%s_%s/full" % (m, prot), KOLLAR[kol][0], v[0], "DWS/sonuclar/test-acilis.json",
                              konum + " = [ort, std, n] (seed başına oran, sonra ort±std)", bolum=bolum, protokol=prot,
                              std=v[1], n=v[2], birim="×")
                    oranlar[(kol, prot, bolum, m)] = {"ort": v[0], "std": v[1], "id": r["id"]}

    # ---- merdiven.csv
    mcsv = os.path.join(MWS, "evidence", "merdiven.csv")
    with open(mcsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kol", "donanim_egitim", "protokol", "bolum", "metrik", "ort", "std_ddof1", "n",
                    "s42", "s1234", "s2020", "oran_vs_full_ort", "oran_vs_full_std", "evidence_id", "oran_evidence_id", "kaynak"])
        for kol in KOLLAR:
            for bolum in ["valid", "test"]:
                for prot in PROTOKOLLER:
                    for m in METRIKLER:
                        e = merdiven[(kol, prot, bolum, m)]
                        o = oranlar.get((kol, prot, bolum, m))
                        w.writerow([KOLLAR[kol][0], KOLLAR[kol][1], prot, bolum, m, "%.6f" % e["ort"], "%.6f" % e["std"], 3,
                                    "%.6f" % e["seeds"]["42"], "%.6f" % e["seeds"]["1234"], "%.6f" % e["seeds"]["2020"],
                                    "%.4f" % o["ort"] if o else "1.0000", "%.4f" % o["std"] if o else "",
                                    e["id"], o["id"] if o else "", " ; ".join(e["kaynak"]) if isinstance(e["kaynak"], list) else e["kaynak"]])

    # ============================================================ 2. KOL FARKLARI
    kol_ad = {"L200 − L50": "L200 − L50", "L200 − ebeveyn": "L200 − ebeveyn", "L50 − ebeveyn": "L50 − ebeveyn"}
    for k, v in ta["farklar"].items():
        prot, fark, m = k.split("|")
        kayit("FRK", "fark_" + m, fark, v["delta"], "DWS/sonuclar/test-acilis.json", "farklar['%s']" % k,
              bolum="test", protokol=prot, ga95=v["ga95"], n_kullanici=v["n_kullanici"],
              seed_farklari=dict(zip(SEEDS, v["seed_farklari"])), p_seed_esli_t=v["p_seed_esli_t"],
              ga_kapsar_sifir=(v["ga95"][0] <= 0 <= v["ga95"][1]),
              yontem_ga="kullanıcı-düzeyi eşli yüzdelik bootstrap, B=5000, rng 20261012; seed varyansı GA'ya girmez",
              uyari=("Seed-eşli t, n=3: 'anlamlı' dili kullanılmaz (karar.md I-6)" if v["p_seed_esli_t"] >= 0.05 else
                     "Tek p<0.05 istisnası (karar.md I-6); n=3"))
    # valid farklar (NDCG@10) — kaynak başına
    h03 = jload(os.path.join(DWS, "sonuclar", "H03_ikincil.json"))
    g1 = jload(os.path.join(DWS, "sonuclar", "G1_pop100.json"))
    hp = "DWS/sonuclar/H03_ikincil.json"
    h03_p = {"L200_eksi_ithal": 0.061, "L200_eksi_L50": 0.093, "L50_eksi_ithal": 0.794}  # aşağıda H03.md'den okunur
    # p değerlerini H03.md tablosundan oku (elle yazma yok)
    h03md = open(os.path.join(DWS, "hipotezler", "H03.md"), encoding="utf-8").read().splitlines()
    pmap = {}
    for i, ln in enumerate(h03md, start=1):
        mm = re.match(r"\|\s*(H03 − ebeveyn|H03 − baseline_L50|baseline_L50 − ebeveyn)\s*\|.*\|\s*([0-9.]+)\s*\|\s*$", ln)
        if mm:
            pmap[mm.group(1)] = (float(mm.group(2)), i)
    pkey = {"L200_eksi_ithal": "H03 − ebeveyn", "L200_eksi_L50": "H03 − baseline_L50", "L50_eksi_ithal": "baseline_L50 − ebeveyn"}
    for k in h03_p:
        denetle(pkey[k] in pmap and abs(pmap[pkey[k]][0] - h03_p[k]) < 1e-9, "H03.md p okunamadı %s" % k)
    adlar = {"L200_eksi_L50": "L200 − L50", "L200_eksi_ithal": "L200 − ebeveyn", "L50_eksi_ithal": "L50 − ebeveyn"}
    for k, ad in adlar.items():
        v = h03["kullanici_esli_full"][k]["tum"]
        dlt = h03["delta"][k]["val_ndcg@10"]
        kayit("FRK", "fark_ndcg@10", ad, dlt["ort"], [hp, "DWS/hipotezler/H03.md"],
              "delta['%s']['val_ndcg@10'] (seed-eşli ort); GA: kullanici_esli_full['%s']['tum'] (fark_ort %.6f); p: H03.md satır %d" % (k, k, v["fark_ort"], pmap[pkey[k]][1]),
              bolum="valid", protokol="full", ga95=v["ga95"], fark_yuvarlanmamis=v["fark_ort"],
              seed_farklari=dlt["seed"], p_seed_esli_t=pmap[pkey[k]][0], ga_kapsar_sifir=(v["ga95"][0] <= 0 <= v["ga95"][1]),
              yontem_ga="kullanıcı-düzeyi eşli yüzdelik bootstrap, B=10000, rng 20261012",
              uyari=("D-2 (beklenti ihlali): literatür (Kang T5 +0.030 uni100 BCE; Klenitskiy +0.021 full BCE) L200 kazancı bekler; "
                     "kart beklentisi +0.007…+0.026. Kod denetimi yalnız config farkı + ≤50 kova kontrolü; konum/maske/padding birim denetimi AÇILMADI"
                     if k == "L200_eksi_L50" else None))
    # maskeli valid L200-L50 (hata-analizi-fark.csv k_tum)
    fp = os.path.join(DWS, "sonuclar", "hata-analizi-fark.csv")
    for i, row in csv_satirlari(fp):
        if row["eksen"] == "k_tum" and row["karsilastirma"] == "L200_A100_maskeli - L50_A100_maskeli" and row["metrik"] == "ndcg@10":
            kayit("FRK", "fark_ndcg@10", "L200 − L50", float(row["fark_ort"]), rel(fp), "satır %d (k_tum, L200_A100_maskeli - L50_A100_maskeli, ndcg@10)" % i,
                  bolum="valid", protokol="maskeli", ga95=[float(row["ga95_alt"]), float(row["ga95_ust"])],
                  seed_farklari={"42": float(row["s42"]), "1234": float(row["s1234"]), "2020": float(row["s2020"])},
                  ga_kapsar_sifir=(float(row["ga95_alt"]) <= 0 <= float(row["ga95_ust"])),
                  yontem_ga="kullanıcı-düzeyi yüzdelik bootstrap, B=5000, rng 20261012 (hata_kirilim.py)",
                  uyari="D-4: testte maskeli L200−ebeveyn GA sıfırı dışlıyor; 'maske L200 kaybını siler' yalnız donanım-eşli kıyasta")
    for k in ["L200_eksi_ithal", "L50_eksi_ithal"]:
        idx = {"L200_eksi_ithal": 1, "L50_eksi_ithal": 2}[k]
        val = ta["valid_test"]["maskeli"]["fark_valid"][idx]
        kayit("FRK", "fark_ndcg@10", adlar[k], val, "DWS/sonuclar/test-acilis.json",
              "valid_test['maskeli']['fark_valid'][%d] (sıra: L200−L50, L200−ebeveyn, L50−ebeveyn)" % idx,
              bolum="valid", protokol="maskeli", ga95=None, uyari="Valid için kullanıcı-düzeyi GA ve seed-eşli p üretilmedi (DWS'de yok) → tabloda '--'")
    for k, ad in adlar.items():
        v = g1["kullanici_esli"][k]["val_ndcg@10"]["tum"]
        dlt = g1["delta"][k]["val_ndcg@10"]
        kayit("FRK", "fark_ndcg@10", ad, dlt["ort"], "DWS/sonuclar/G1_pop100.json",
              "delta['%s']['val_ndcg@10']; GA: kullanici_esli['%s']['val_ndcg@10']['tum']" % (k, k),
              bolum="valid", protokol="pop100", ga95=v["ga95"], fark_yuvarlanmamis=v["fark_ort"], seed_farklari=dlt["seed"],
              ga_kapsar_sifir=(v["ga95"][0] <= 0 <= v["ga95"][1]), yontem_ga="kullanıcı-düzeyi eşli bootstrap, B=10000, rng 20261012",
              uyari="Valid seed-eşli p üretilmedi → '--'")
    for k, ad in adlar.items():
        dlt_src = h03["uni100"]["delta"].get(k)
        if k in h03["uni100"]["kullanici_esli"]:
            v = h03["uni100"]["kullanici_esli"][k]["tum"]
            kayit("FRK", "fark_ndcg@10", ad, dlt_src["val_ndcg@10"]["ort"], hp,
                  "uni100.delta['%s']['val_ndcg@10']; GA: uni100.kullanici_esli['%s']['tum']" % (k, k),
                  bolum="valid", protokol="uni100", ga95=v["ga95"], fark_yuvarlanmamis=v["fark_ort"],
                  seed_farklari=dlt_src["val_ndcg@10"]["seed"], ga_kapsar_sifir=(v["ga95"][0] <= 0 <= v["ga95"][1]),
                  yontem_ga="kullanıcı-düzeyi eşli bootstrap, B=10000, rng 20261012", uyari="Valid seed-eşli p üretilmedi → '--'")
        else:
            kayit("FRK", "fark_ndcg@10", ad, dlt_src["val_ndcg@10"]["ort"], hp, "uni100.delta['%s']['val_ndcg@10']" % k,
                  bolum="valid", protokol="uni100", ga95=None, seed_farklari=dlt_src["val_ndcg@10"]["seed"],
                  uyari="Bu fark için kullanıcı-düzeyi GA DWS'de yok → '--'")
    # HR@10 valid farkları (I-3 bağlamı)
    kayit("FRK", "fark_hit@10", "L200 − L50", h03["delta"]["L200_eksi_L50"]["val_hit@10"]["ort"], hp,
          "delta['L200_eksi_L50']['val_hit@10']", bolum="valid", protokol="full", seed_farklari=h03["delta"]["L200_eksi_L50"]["val_hit@10"]["seed"])
    kayit("FRK", "fark_hit@10", "L200 − L50", h03["uni100"]["delta"]["L200_eksi_L50"]["val_hit@10"]["ort"], hp,
          "uni100.delta['L200_eksi_L50']['val_hit@10']", bolum="valid", protokol="uni100",
          seed_farklari=h03["uni100"]["delta"]["L200_eksi_L50"]["val_hit@10"]["seed"])
    # H03 kova farkları (mekanizma, valid full)
    for kova in ["gecmis_le50", "gecmis_51_200", "gecmis_gt200"]:
        for k in ["L200_eksi_L50", "L200_eksi_ithal"]:
            v = h03["kullanici_esli_full"][k][kova]
            kayit("FRK", "fark_ndcg@10_" + kova, adlar[k], v["fark_ort"], hp, "kullanici_esli_full['%s']['%s']" % (k, kova),
                  bolum="valid", protokol="full", ga95=v["ga95"], n_kullanici=v["n"], ga_kapsar_sifir=(v["ga95"][0] <= 0 <= v["ga95"][1]))
    # uzunluk eşiği karşılaştırmaları: hit kazanan/kaybeden
    for s in SEEDS:
        se = h03["kullanici_esli_full"]["L200_eksi_L50"]["seed_esli"][s]
        kayit("FRK", "hit_kazanan_kaybeden_kullanici", "L200 − L50", None, hp,
              "kullanici_esli_full['L200_eksi_L50']['seed_esli']['%s']" % s, bolum="valid", protokol="full", seed=s,
              kazanan=se["hit_kazanan_kullanici"], kaybeden=se["hit_kaybeden_kullanici"])

    # ============================================================ 3. REPLİKASYON
    rk = "DWS/sonuclar/replikasyon-kapisi.md"
    rseeds = {s: done("baseline_ithal_s%s" % s)[1]["metrics"]["val_ndcg@10"] for s in SEEDS}
    o, sd = ort_std([rseeds[s] for s in SEEDS])
    kayit("REP", "val_ndcg@10", "ebeveyn (RecBole 1.2.1 SASRec, içe aktarım)", o,
          ["DWS/runs/baseline_ithal_s%s/.done" % s for s in SEEDS] + [rk],
          ".done → metrics.val_ndcg@10; replikasyon-kapisi.md §1 satır 13 (0.1426 ± 0.0012)", bolum="valid", protokol="full",
          std=sd, n=3, seed_degerleri=rseeds, karar="YEŞİL")
    tk = {s: jload(os.path.join(DWS, "runs", "baseline_ithal_s%s" % s, "test_kilitli.json")) for s in SEEDS}
    kayit("REP", "test_ndcg@10", "ebeveyn (RecBole 1.2.1 SASRec, içe aktarım)", merdiven[("ebeveyn", "full", "test", "ndcg@10")]["ort"],
          ["DWS/sonuclar/test-acilis.json", rk], "ana['baseline_ithal|full']['ndcg@10']['test']; replikasyon-kapisi.md §2 satır 42",
          bolum="test", protokol="full", std=merdiven[("ebeveyn", "full", "test", "ndcg@10")]["std"], n=3,
          seed_degerleri=merdiven[("ebeveyn", "full", "test", "ndcg@10")]["seeds"],
          uyari="Önceki çalışmada görülmüştü (test_kilitli.json); K5 açılışı 4 ondalıkta birebir yeniden üretti")
    for s in SEEDS:
        ia = jload(os.path.join(DWS, "runs", "baseline_ithal_s%s" % s, "ithal_dogrulama.json")) if os.path.exists(
            os.path.join(DWS, "runs", "baseline_ithal_s%s" % s, "ithal_dogrulama.json")) else {}
    kayit("REP", "kayitli_yeniden_fark_mutlak", "ebeveyn", 0.0, rk, "§2 tablo satır 30–32 (|fark| 0.0000 × 3 seed); satır 34 (5 metrik)",
          bolum="valid", protokol="full")
    kayit("REP", "lit_aralik_alt", "SASRec (Qiu vd. 2022 DuoRec T2, RecBole tabanlı, max_len 50, 5-core)", 0.0910,
          "DWS/notlar/literatur-cipa.md", "§2a F1; §3.1", kaynak="literatur", atif="qiu_2022_duorec", bolum="test", protokol="full",
          veri_seti="MovieLens-1M (5-core; kaynağın ön-işlemesi, literatur-cipa.md §2a F1)",
          degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO' yanlıştı; kaynak 5-core)",
          uyari="Literatür değeri; aynı koşulda üretilmedi (5-core, test). Yalnız kapı tanımı/bağlam")
    kayit("REP", "lit_aralik_ust", "SASRec (Liu vd. 2024 Mamba4Rec T1, RecBole, CE, max_len 200, dropout 0.2, 5-core)", 0.1687,
          "DWS/notlar/literatur-cipa.md", "§2a F11; §3.1", kaynak="literatur", atif="liu_2024_mamba4rec", bolum="test", protokol="full",
          veri_seti="MovieLens-1M (5-core, 6,040 / 3,416 / 999,611; kaynağın ön-işlemesi, literatur-cipa.md §2a F11)",
          degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO' yanlıştı; kaynak 5-core)",
          uyari="Hakemsiz arXiv; literatür değeri, yalnız kapı tanımı/bağlam")
    kayit("REP", "tolerans", "replikasyon kapısı", 0.007, rk, "§1 satır 12 (±0.007 → YEŞİL [0.084, 0.1757], SARI [0.077, 0.1827])",
          kabul_araligi=[0.084, 0.1757], sari_araligi=[0.077, 0.1827], gerekce="DuoRec T2 std ±0.0032'nin ~2 katı (literatur-cipa.md §3.1)")
    # geçersiz deneme (başarısız denemeler bölümü; karar.md §7 madde 2) — replikasyon-kapisi.md §6'dan okunur
    rk_metin = open(os.path.join(DWS, "sonuclar", "replikasyon-kapisi.md"), encoding="utf-8").read().splitlines()
    rk_tum = "\n".join(rk_metin)
    mm = re.search(r"seed 42: ([0-9.]+),\s*seed 2020: ([0-9.]+)", rk_tum)
    if mm:
        i = rk_tum[:mm.start()].count("\n") + 1
        if True:
            for s, v in (("42", mm.group(1)), ("2020", mm.group(2))):
                kayit("REP", "test_ndcg@10_gecersiz_zaman_kesiti", "önceki çalışma: zaman kesiti %80/%10/%10, LOO train ile eğitilmiş model", float(v),
                      rk, "§6 satır %d" % i, bolum="test", seed=s, gecersiz_deney=True,
                      veri_seti="MovieLens-1M (filtresiz; önceki çalışmanın %80/%10/%10 zaman kesiti, LOO train ile eğitilmiş model)",
                      degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'P1 TO+LOO' bu geçersiz denemeyi tanımlamıyordu)",
                      uyari="GEÇERSİZ deneme (sızıntı); yalnız 'başarısız denemeler' bölümünde anılır, sonuç olarak kullanılmaz")
    for i, ln in enumerate(rk_metin, start=1):
        mm = re.search(r"test çiftlerinin %([0-9.]+)'?s?ı", ln)
        if mm:
            kayit("REP", "zaman_kesiti_test_ciftlerinin_trainde_orani", "önceki çalışma: zaman kesiti denemesi", float(mm.group(1)) / 100.0,
                  rk, "§6 satır %d" % i, gecersiz_deney=True,
                  veri_seti="MovieLens-1M (filtresiz; önceki çalışmanın %80/%10/%10 zaman kesiti)",
                  degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'P1 TO+LOO')")
    for s in SEEDS:
        d = jload(os.path.join(DWS, "runs", "baseline_ithal_s%s" % s, ".done"))
        kayit("REP", "en_iyi_epoch/toplam_epoch", "ebeveyn", d["metrics"]["en_iyi_epoch"], "DWS/runs/baseline_ithal_s%s/.done" % s,
              "metrics.en_iyi_epoch / metrics.toplam_epoch", seed=s, toplam_epoch=d["metrics"]["toplam_epoch"])

    # ============================================================ 4. ALT GRUP (K3.5 kırılım + fark)
    kp = os.path.join(DWS, "sonuclar", "hata-analizi-kirilim.csv")
    for i, row in csv_satirlari(kp):
        kayit("KRL", row["metrik"], row["kol"], float(row["ort"]), rel(kp), "satır %d" % i, bolum="valid",
              eksen=row["eksen"], kova=row["kova"], n_kullanici=int(row["n"]), std=float(row["std"]),
              seed_degerleri={"42": float(row["s42"]), "1234": float(row["s1234"]), "2020": float(row["s2020"])},
              ga95=[float(row["ga95_alt"]), float(row["ga95_ust"])])
    for i, row in csv_satirlari(fp):
        kayit("AFK", "fark_" + row["metrik"], row["karsilastirma"], float(row["fark_ort"]), rel(fp), "satır %d" % i, bolum="valid",
              eksen=row["eksen"], kova=row["kova"], n_kullanici=int(row["n"]), std=float(row["std"]),
              seed_farklari={"42": float(row["s42"]), "1234": float(row["s1234"]), "2020": float(row["s2020"])},
              ga95=[float(row["ga95_alt"]), float(row["ga95_ust"])], oran=(float(row["oran"]) if row["oran"] else None),
              ga_kapsar_sifir=(float(row["ga95_alt"]) <= 0 <= float(row["ga95_ust"])))

    # ============================================================ 5. Z1–Z6 (seçici) ve maske tanıları
    oz_p = os.path.join(DWS, "sonuclar", "hata-analizi-betik", "cikti", "ozet.json")
    oz = jload(oz_p)
    ozr = rel(oz_p)
    for anahtar, metrik, ack in [
        ("gecmis_top10_ort_seed", "top10_gecmis_ogesi_ort", "Z3: maskesiz top-10'daki geçmiş öğesi sayısı (ebeveyn)"),
        ("gecmis_top10_en_az1_orani_seed", "top10_en_az1_gecmis_orani", "Z3: top-10'unda ≥1 geçmiş öğesi olan kullanıcı oranı"),
        ("gecmis_ustte_medyan_seed", "hedeften_yuksek_gecmis_medyan", "Z3: hedeften yüksek skorlu geçmiş öğesi sayısı medyanı"),
        ("hit_maskesiz_maskeli_kazanilan_kullanici_seed", "maskeyle_top10a_giren_kullanici", "Z3: maskeyle hit kazanan kullanıcı sayısı"),
        ("top10_head_payi_seed", "top10_head_slot_payi", "Z2: top-10 slotlarının head payı"),
        ("top10_tail_slot_payi_seed", "top10_tail_slot_payi", "Z2: top-10 slotlarının tail payı"),
        ("top10_farkli_oge_sayisi_seed", "top10_farkli_oge_sayisi", "Z2: tüm kullanıcıların top-10'larındaki farklı öğe"),
        ("model_cevirme_L50_L200_ayni_seed", "hit_cevirme_L50_L200_ayni_seed", "Z6: aynı seed'de L50→L200 hit çevirme oranı"),
        ("model_net_hit_L200_eksi_L50", "net_hit_L200_eksi_L50", "Z6: net hit farkı (kullanıcı sayısı)"),
    ]:
        kayit("ZAY", metrik, "ebeveyn (T4, L=50)" if "L50_L200" not in anahtar and "L200" not in anahtar else "L200 − L50 (A100)",
              None, ozr, "%s" % anahtar, bolum="valid", protokol="full", seed_degerleri=oz[anahtar], aciklama=ack)
    for anahtar, metrik, ack in [("hedef_head_payi", "valid_hedef_head_payi", "Z2"), ("hedef_tail_payi", "valid_hedef_tail_payi", "Z2"),
                                 ("hedef_gecmiste_toplam", "valid_hedef_gecmiste", "Z3: valid hedefi eğitim geçmişinde (0/6040)")]:
        kayit("ZAY", metrik, "veri", oz[anahtar], ozr, anahtar, bolum="valid", aciklama=ack)
    for kol_anahtar, ad in [("kararlilik_full_maskesiz", "ebeveyn (T4, L=50)"), ("kararlilik_L50_A100", "L50 (A100)"), ("kararlilik_L200_A100", "L200 (A100)")]:
        kk = oz[kol_anahtar]
        kayit("ZAY", "hit_kararsiz_orani", ad, kk["hit_kararsiz"], ozr, "%s.hit_kararsiz" % kol_anahtar, bolum="valid", protokol="full",
              aciklama="Z6: hit@10 durumu 3 seed arasında değişen kullanıcı oranı", hit_3_3=kk["hit_3/3"], hit_0_3=kk["hit_0/3"],
              hit_cevirme_seed_ciftleri=kk["hit_cevirme"], spearman_sira=kk["spearman_sira"])
    cb = oz["capraz_bosluk_x_bag"]
    for k, v in cb.items():
        kayit("ZAY", "ndcg@10_bosluk_x_bag", "ebeveyn (T4, L=50)", v["ndcg_full_maskesiz_seed_ort"], ozr, "capraz_bosluk_x_bag['%s']" % k,
              bolum="valid", protokol="full", kova=k, n_kullanici=v["n"], ga95=v["ga95"], aciklama="Z4 karıştırıcı denetimi")
    # L200 > L50 karşılaştırması seed başına (açıklama genelleme yapmasın; acik-isler 2026-10-13)
    l200_ust = [s for s in SEEDS if mozet["H03_len200_tam_s%s" % s]["ort_gecmis_top10"] > mozet["baseline_L50_tam_s%s" % s]["ort_gecmis_top10"]]
    l200_alt = [s for s in SEEDS if s not in l200_ust]
    zay_ack = ("H03 mekanizma adayı (hata-analizi.md §4.2): maskesiz full top-10'daki ortalama geçmiş öğesi sayısı. "
               "L200 > L50 yalnız %d/3 seed'de (%s)%s. 'L200 top-10'a daha çok geçmiş öğesi koyar' genellemesi kurulamaz; seed-koşullu yazılır" % (
                   len(l200_ust), ", ".join("s" + s for s in l200_ust),
                   "".join("; s%s'de ters (L50 %.3f, L200 %.3f)" % (s, mozet["baseline_L50_tam_s%s" % s]["ort_gecmis_top10"],
                                                                     mozet["H03_len200_tam_s%s" % s]["ort_gecmis_top10"]) for s in l200_alt)))
    for run, v in mozet.items():
        kayit("ZAY", "top10_gecmis_ogesi_ort", run, v["ort_gecmis_top10"], rel(mozet_p), "['%s'].ort_gecmis_top10" % run, bolum="valid",
              protokol="full", aciklama=zay_ack, hedef_gecmiste_n=v["hedef_gecmiste_n"],
              degisiklik=DEG + ": açıklama düzeltildi (önceki: 'L200 top-10'a daha çok geçmiş öğesi koyuyor' — s2020'de ters)")

    # ============================================================ 6. FLOAT32
    dm_p = os.path.join(DWS, "data", "data_manifest.json")
    dm = jload(dm_p)
    hs = dm["ham_sizinti"]

    def bul(d, anahtar, yol=""):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == anahtar:
                    return v, (yol + "." + k).lstrip(".")
                r = bul(v, anahtar, yol + "." + k)
                if r is not None:
                    return r
        return None
    for anahtar, metrik in [
        ("(d)_float32_degisen_timestamp_orani", "float32_yuvarlanan_zaman_damgasi_orani"),
        ("(d)_float32_yuvarlama_maks_sapma_sn", "float32_maks_sapma_sn"),
        ("(d)_float32_yuvarlama_ortalama_sapma_sn", "float32_ortalama_sapma_sn"),
        ("(d)_benzersiz_timestamp_saniye", "benzersiz_zaman_ham_saniye"),
        ("(d)_benzersiz_timestamp_float32", "benzersiz_zaman_float32"),
        ("(d)_tie_orani_saniye", "kullanici_ici_ardisik_cift_ayni_saniye_orani"),
        ("(d)_tie_orani_float32", "kullanici_ici_ardisik_cift_ayni_float32_orani"),
        ("(d)_ardisik_cift_sayisi", "kullanici_ici_ardisik_cift_sayisi"),
        ("(d)_dosya_sirasi_kullanici_ici_zamanca_azalmayan_orani", "dosya_sirasi_zamanca_azalmayan_orani"),
        ("(d)_saniye_LOO_vs_RecBole_LOO_valid_ogesi_farkli_kullanici", "ham_saniye_LOO_valid_hedefi_farkli_kullanici"),
        ("(d)_saniye_LOO_vs_RecBole_LOO_test_ogesi_farkli_kullanici", "ham_saniye_LOO_test_hedefi_farkli_kullanici"),
    ]:
        r = bul(dm, anahtar)
        denetle(r is not None, "data_manifest anahtarı yok: %s" % anahtar)
        if r is None:
            continue
        v, yol = r
        kayit("F32", metrik, "RecBole 1.2.1 veri hattı (Dataset._dataframe_to_interaction → torch.FloatTensor)", v, rel(dm_p), yol,
              birim="sn" if "sn" in metrik else "", toplam_kullanici=6040 if "kullanici" in metrik else None)
    bc = oz["bag_ici_ardisik_cift"]
    kayit("F32", "float32_bag_ici_ardisik_cift", "RecBole 1.2.1 veri hattı", bc["n_cift_f32"], ozr, "bag_ici_ardisik_cift.n_cift_f32",
          aciklama="eğitim geçmişinde aynı float32 değerini paylaşan kullanıcı-içi ardışık çift")
    kayit("F32", "float32_bag_ici_ham_saniye_azalan_orani", "RecBole 1.2.1 veri hattı", bc["ham_ts_azalan_orani_f32_bag_ici"], ozr,
          "bag_ici_ardisik_cift.ham_ts_azalan_orani_f32_bag_ici")
    kayit("F32", "float32_bag_ici_item_id_artan_orani", "RecBole 1.2.1 veri hattı", bc["item_id_artan_orani_f32"], ozr,
          "bag_ici_ardisik_cift.item_id_artan_orani_f32")
    kayit("F32", "ham_saniye_valid_hedefi_farkli_kullanici", "K3.5 yeniden kurulum", oz["valid_hedefi_float64_siralamada_farkli_kullanici"], ozr,
          "valid_hedefi_float64_siralamada_farkli_kullanici", toplam_kullanici=6040,
          aciklama="data_manifest.json ile aynı (1978); oran 1978/6040 = %32.7 (derivations.md)")
    kayit("F32", "ters_sirali_egitim_kullanici_orani", "K3.5 yeniden kurulum", oz["ters_sirali_egitim_en_az1_orani"], ozr,
          "ters_sirali_egitim_en_az1_orani", aciklama="eğitim geçmişinde ham zamanı valid hedefinden sonra olan ≥1 öğe",
          toplam_etkilesim=oz["ters_sirali_egitim_toplam"])
    kayit("F32", "ayni_float32_egitim_en_az1_orani", "K3.5 yeniden kurulum", oz["ayni_f32_egitim_en_az1_orani"], ozr, "ayni_f32_egitim_en_az1_orani",
          aciklama="valid hedefiyle aynı float32 zamanını paylaşan ≥1 eğitim etkileşimi olan kullanıcı oranı")
    h02 = jload(os.path.join(DWS, "sonuclar", "H02_ikincil.json"))
    h2p = "DWS/sonuclar/H02_ikincil.json"
    fk = h02["float32_kesit_denetimi"]
    kayit("F32", "P2_valid_test_siniri_yanlis_taraf_valid_hedefi", "H02 P2 global zamansal bölme", fk["yanlis_taraftaki_valid_hedefi"]["sayi"], h2p,
          "float32_kesit_denetimi.yanlis_taraftaki_valid_hedefi.sayi", toplam_ornek=99416, veri_seti=VERI_P2V,
          degisiklik=DEG + ": veri_seti P1 → P2 düzeltildi",
          aciklama="P2 kesiti float32 sırasıyla yapılıyor; ham saniyeye göre 1 valid hedefi test tarafında olmalıydı")
    kayit("F32", "P2_train_valid_siniri_yanlis_taraf", "H02 P2 global zamansal bölme",
          fk["olcum"]["train_valid"]["yanlis_taraf_once_kumede_(ham>t*)"] + fk["olcum"]["train_valid"]["yanlis_taraf_sonra_kumede_(ham<t*)"],
          h2p, "float32_kesit_denetimi.olcum.train_valid.yanlis_taraf_*", veri_seti=VERI_P2E, degisiklik=DEG + ": veri_seti P1 → P2 düzeltildi")
    kayit("F32", "P2_kullanici_ici_float32_esli_valid_hedefi_orani", "H02 P2 global zamansal bölme",
          fk["kullanici_ici_float32_esi_olan_valid_hedefi"]["oran"], h2p, "float32_kesit_denetimi.kullanici_ici_float32_esi_olan_valid_hedefi.oran",
          sayi=fk["kullanici_ici_float32_esi_olan_valid_hedefi"]["sayi"], veri_seti=VERI_P2V, degisiklik=DEG + ": veri_seti P1 → P2 düzeltildi")

    # ============================================================ 7. H02 (valid, n=3) + test yuvası
    a = h02["ana"]
    kayit("H02", "val_ndcg@10_ornek_ort", "P2 global zamansal RS 8:1:1 (sıfırdan eğitim)", a["P2_ort_std"][0], h2p, "ana.P2_ort_std[0]",
          veri_seti=VERI_P2V, protokol="full", degisiklik=DEG + ": protokol=full alanı eklendi",
          bolum="valid", std=a["P2_ort_std"][1], n=3, seed_degerleri=a["P2_seed_degerleri"], ga95=a["P2_ornek_ort_GA95_kullanici_bootstrap"],
          deger_yuvarlanmamis=a["P2_ornek_ort_3seed_yuvarlanmamis"],
          uyari="I-4 karışık donanım (s42 T4; s1234 epoch 0–9 T4 / 10–99 A100-40GB; s2020 0–75 T4 / 76–147 A100-40GB). I-5 s42 .done şef yeniden damgası (kullanıcı onayı 2026-10-13). Aşama 3 İHLAL kaydı (s2020 süre) kapatıldı ama duruyor")
    kayit("H02", "val_ndcg@10_kullanici_ort", "P2 global zamansal RS 8:1:1", a["P2_kullanici_ort_3seed"], h2p, "ana.P2_kullanici_ort_3seed",
          bolum="valid", n=3, seed_degerleri=a["P2_kullanici_ort_seed"], ga95=a["P2_kullanici_ort_GA95"], protokol="full",
          veri_seti=VERI_P2V, degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO', içerik P2) ve protokol=full alanı eklendi")
    kayit("H02", "val_ndcg@10", "P1 LOO (ebeveyn)", a["P1_ort_3seed"], h2p, "ana.P1_ort_3seed", bolum="valid", n=3,
          seed_degerleri=a["P1_seed_degerleri"], ga95=a["P1_GA95"], protokol="full",
          degisiklik=DEG + ": protokol=full alanı eklendi (veri_seti P1 etiketi bu kayıt için doğru, değişmedi)")
    i_d = h02["isaret_donusu"]
    kayit("H02", "fark_ndcg@10_ornek_ort", "P2 − P1", i_d["ornek_ort_delta"], h2p, "isaret_donusu.ornek_ort_delta", bolum="valid",
          ga95=i_d["ornek_ort_delta_GA95"], ga_kapsar_sifir=True, seed_farklari=h02["delta"]["seed_esli_P2_eksi_P1"],
          sinif=h02["kural5"]["sinif"], yontem_ga="bağımsız kullanıcı bootstrap, B=10000 (P1 ve P2 farklı birimler)",
          protokol="full", veri_seti=VERI_P2P1, degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO', içerik P2−P1) ve protokol=full alanı eklendi")
    kayit("H02", "fark_ndcg@10_kullanici_ort", "P2 − P1", i_d["kullanici_ort_delta"], h2p, "isaret_donusu.kullanici_ort_delta", bolum="valid",
          ga95=i_d["kullanici_ort_delta_GA95"], ga_kapsar_sifir=False, seed_farklari=i_d["kullanici_ort_delta_seed"],
          uyari="D-3 işaret dönüşü: yalnız örnek-ortalama raporlanırsa I ihlali; iki birim yan yana verilir. D-5 (karar-ek 2026-10-13): "
                "valid'deki işaret dönüşü testte tekrarlanmadı (test karşılığı H02 test kayıtları); 'işaret dönüşü' yalnız "
                "'valid'e özgü, testte tekrarlanmadı' kaydıyla yazılır",
          protokol="full", veri_seti=VERI_P2P1, degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO', içerik P2−P1) ve protokol=full alanı eklendi")
    ay = h02["ayristirma_betimsel"]
    for k, ad in [("agirlik_ornek_vs_kullanici", "ağırlık (örnek-ort − kullanıcı-ort, P2)"),
                  ("bolme_sabit_populasyon", "bölme/zaman/train, sabit popülasyon (1,135 kullanıcı)"),
                  ("populasyon", "popülasyon (P1 1,135 − P1 6,040)"), ("toplam", "toplam (P2 örnek-ort − P1)")]:
        kayit("H02", "ayristirma_" + k, ad, ay[k], h2p, "ayristirma_betimsel.%s" % k, bolum="valid",
              ga95=ay.get("bolme_sabit_populasyon_GA95_esli") if k == "bolme_sabit_populasyon" else None,
              aciklama="post-hoc betimsel ayrıştırma, kartın ablasyonu değil", protokol="full", veri_seti=VERI_P2P1,
              degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO', içerik P2−P1) ve protokol=full alanı eklendi")
    kayit("H02", "val_ndcg@10_P1_1135_kullanici", "P1 LOO (ebeveyn), P2 valid kullanıcıları", ay["P1_1135_kullanici"], h2p,
          "ayristirma_betimsel.P1_1135_kullanici", bolum="valid", protokol="full", veri_seti=VERI_P1ALT % ("valid", "1,135"),
          degisiklik=DEG + ": veri_seti alt küme olarak düzeltildi (önceki: tüm 6,040 kullanıcı etiketi) ve protokol=full alanı eklendi")
    kayit("H02", "val_ndcg@10_P1_diger_4905_kullanici", "P1 LOO (ebeveyn), diğer kullanıcılar", ay["P1_diger_4905_kullanici"], h2p,
          "ayristirma_betimsel.P1_diger_4905_kullanici", bolum="valid", protokol="full",
          veri_seti="MovieLens-1M (filtresiz, P1 TO+LOO); P2 valid penceresi DIŞINDAKİ 4,905 kullanıcı",
          degisiklik=DEG + ": veri_seti alt küme olarak düzeltildi (önceki: tüm 6,040 kullanıcı etiketi) ve protokol=full alanı eklendi")
    od = h02["ornek_dagilimi"]
    kayit("H02", "en_aktif_yuzde10_kullanici_ornek_payi", "P2 valid", od["en_aktif_%10_kullanicinin_ornek_payi"], h2p,
          "ornek_dagilimi.en_aktif_%10_kullanicinin_ornek_payi", bolum="valid", P2_valid_ornek=od["P2_valid_ornek"], P2_valid_kullanici=od["P2_valid_kullanici"],
          protokol="full", veri_seti=VERI_P2V, degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO', içerik P2) ve protokol=full alanı eklendi")
    for s, v in h02["seed"].items():
        kayit("H02", "egitim", "H02_P2_tam_s%s" % s, v["egitim_sure_sn"], h2p, "seed['%s']" % s, birim="sn", seed=s,
              en_iyi_epoch=v["en_iyi_epoch"], toplam_epoch=v["toplam_epoch"], devam_sayisi=v["devam_sayisi"],
              cihaz_son_oturum=v["cihaz_metrics"], donanim_notu=h02["donanim"]["s%s" % s], veri_seti=VERI_P2E,
              degisiklik=DEG + ": veri_seti P1 → P2 eğitim kümesi düzeltildi")
    kayit("H02", "butce_gpu_saat", "H02 (ön-uçuş + 3 tam koşum + v2 yeniden değerlendirme)", h02["butce"]["harcanan_saat_yaklasik"], h2p,
          "butce.harcanan_saat_yaklasik", birim="saat", ust_sinir=h02["butce"]["ust_sinir"], not_=h02["butce"]["not"], veri_seti=VERI_P2E,
          degisiklik=DEG + ": veri_seti P1 → P2 eğitim kümesi düzeltildi")
    # H02-017…020: ikinci test açılışı (test-acilis-h02.json; .done ile çapraz denetim h02_test_capraz())
    ta2 = jload(os.path.join(DWS, "sonuclar", "test-acilis-h02.json"))
    t2p = "DWS/sonuclar/test-acilis-h02.json"
    h02_test_capraz(ta2, merdiven, h02)
    for prot in PROTOKOLLER:
        an = ta2["ana"][prot]["ndcg@10"]
        kr = ta2["karsilastirma"]["test"][prot]["ndcg@10"]
        kayit("H02", "test_ndcg@10_ornek_ort", "P2 global zamansal RS 8:1:1", an["test_ornek"][0],
              [t2p] + ["DWS/runs/H02_P2-test_%s_s%s/.done" % (prot, s) for s in SEEDS],
              "ana['%s']['ndcg@10'].test_ornek = [ort, std, n]; seed: .done → metrics.test_ndcg@10" % prot,
              bolum="test", protokol=prot, std=an["test_ornek"][1], n=an["test_ornek"][2], seed_degerleri=an["seed_test_ornek"],
              ga95=kr["P2_ornek_ort_GA95"], ortalama_birimi="örnek (resmî ana değer)", veri_seti=VERI_P2T,
              aciklama="K5 İKİNCİ test açılışı (yalnız H02_P2; 2026-10-13T01:07:12 → 21:22:29 yerel); ilk açılıştan ayrı beyan; "
                       "kimlik kapısı toleransı ve ana birim kararı testten önce, kullanıcı onaylı",
              uyari="Karar girdisi değil (I-6; kural 5 kararı valid'de KÜÇÜK ETKİ olarak kalır). D-5: valid'deki işaret dönüşü testte "
                    "tekrarlanmadı; P2−P1 test farkı model/bölme kalitesi farkı olarak okunamaz (popülasyon bileşeni baskın)" +
                    ("; örneklenmiş protokolde örnek başına ana değer, RecBole birleşik değer ikincil (ayrı kayıt)" if prot in ("pop100", "uni100") else ""),
              degisiklik=DEG + ": 'bekliyor' yuvası dolduruldu (metrik adı test_ndcg@10 → test_ndcg@10_ornek_ort; kaynak test-acilis-h02.json)")

    # ============================================================ 8. DENEY KAYDI
    runs_dir = os.path.join(DWS, "runs")
    gruplar = {}
    for r in sorted(os.listdir(runs_dir)):
        p = os.path.join(runs_dir, r)
        if not os.path.isdir(p):
            continue
        if r.startswith(HAKEM_ONEK) or r.startswith(SONRA_ONEK):   # hakem (KK-5) ve makale sonrası (A1–A3, H04) koşumları: 2026-10-13 kesitine girmez, id kaymasın
            continue
        dn = os.path.join(p, ".done")
        cf = os.path.join(p, "config.json")
        d = jload(dn) if os.path.exists(dn) else {}
        c = jload(cf) if os.path.exists(cf) else {}
        m = d.get("metrics", {})
        if not os.path.exists(dn):
            g = "damgasız / sürüyor (.done yok)"
        elif r.startswith("H02_P2-test"):
            g = "H02 test (ikinci açılış)"
        elif r.startswith("D2_teshis"):
            g = "D2 teşhis (test sonrası, 3 çıkarım)"
        elif "-test_" in r:
            g = "K5 test (36 çıkarım)"
        elif r.startswith("h01a"):
            g = "H01 değerlendirme modu (21 çıkarım)"
        elif r.startswith("baseline_ithal_s"):
            g = "K3 içe aktarım (3)"
        elif "_pop100_s" in r:
            g = "Faz 1.5 G1 pop100 (6 çıkarım)"
        elif "_uni100_s" in r:
            g = "H03 ikincil uni100 (6 çıkarım)"
        elif r.startswith("H02_P2_tam"):
            g = "H02 tam eğitim (3)"
        elif r.startswith("H03_len200_tam") or r.startswith("baseline_L50_tam"):
            g = "H03 tam eğitim (6, aynı A100'de eşzamanlı)"
        else:
            g = "duman / ön-uçuş"
        gruplar.setdefault(g, []).append((r, d, c, m))
        if c.get("kaynak_turu") == "egitim":
            kayit("KAY", "egitim_sure_sn", r, m.get("egitim_sure_sn"), rel(dn), "metrics.egitim_sure_sn", birim="sn",
                  cihaz=m.get("cihaz"), devam_sayisi=m.get("devam_sayisi"), toplam_epoch=m.get("toplam_epoch"),
                  en_iyi_epoch=m.get("en_iyi_epoch"), epoch_sure_sn=m.get("epoch_sure_sn"), tepe_bellek_mb=m.get("tepe_bellek_mb"),
                  paralel_kosum=m.get("paralel_kosum"), asama=c.get("asama"), kuyruk=c.get("kuyruk"), rc=d.get("rc"),
                  done_sure_sn=d.get("sure_sn"),
                  uyari=("egitim_sure_sn birden çok Colab oturumunun toplamıdır; 6 koşum aynı GPU'yu paylaştığından GPU-saate çevrilemez (H03.md)"
                         if c.get("asama") == "3" and r.startswith(("H03_len200_tam", "baseline_L50_tam")) else None))
    for g, lst in sorted(gruplar.items()):
        if g in YENI_GRUPLAR:   # ilk açılış sonrası gruplar: id kaymasın diye ek bölümde (KAY-036+) kaydedilir
            continue
        rcs = [x[1].get("rc") for x in lst]
        kayit("KAY", "kosum_sayisi", g, len(lst), "DWS/runs/*/.done", "dizin taraması (%s)" % ", ".join(x[0] for x in lst[:3]) + ("…" if len(lst) > 3 else ""),
              rc0=sum(1 for x in rcs if x == 0), toplam_done_sure_sn=round(sum((x[1].get("sure_sn") or 0) for x in lst), 1),
              cihazlar=sorted(set((x[3].get("cihaz") or "?").split(" —")[0] for x in lst)))
    kayit("KAY", "kosum_sayisi_toplam", "DWS/runs (K5 ilk test açılışı sonuna kadar)", sum(len(v) for k, v in gruplar.items() if k not in YENI_GRUPLAR),
          "DWS/runs/", "dizin taraması (BILDIRIM.log/README.md hariç; 'H02_P2-test_*' ve 'D2_teshis_*' hariç)",
          uyari="İlk açılış sonu kesiti (2026-10-13T01:02 taraması ile aynı). H02 ikinci test açılışı (12) ve D2 teşhisi (3) hariç; güncel toplam ayrı kayıtta (kosum_sayisi_toplam_guncel)",
          degisiklik=DEG + ": değer değişmedi; kapsam açıkça 'ilk açılış sonuna kadar' olarak etiketlendi")
    kesik = [x for x in os.listdir(os.path.join(DWS, "runs_kesik")) if os.path.isdir(os.path.join(DWS, "runs_kesik", x)) and not x.startswith(HAKEM_ONEK)]
    kayit("KAY", "kesik_oturum_dizini", "DWS/runs_kesik (K5 ilk test açılışı sonuna kadar)", len([x for x in kesik if not x.startswith(("H02_P2-test", "D2_teshis"))]),
          "DWS/runs_kesik/", "dizin taraması (kapıya girmez; 'H02_P2-test_*' ve 'D2_teshis_*' hariç)",
          uyari="İlk açılış sonu kesiti. H02 ikinci açılışındaki kesik test koşumu hariç; güncel sayı ayrı kayıtta (kesik_oturum_dizini_guncel)",
          degisiklik=DEG + ": değer değişmedi; kapsam açıkça etiketlendi")
    kayit("KAY", "gpu_saat_H03", "H03 (A100, aşama 1+2+tam)", 6.1, "DWS/hipotezler/H03.md", "Sonuç › Süre ve bellek: 'A100 duvar saati yaklaşık 6.1 saat' (son kalp atışına göre alt sınır)",
          birim="saat")
    kayit("KAY", "gpu_saat_toplam_yaklasik", "H02 + H03", 12.6, "DWS/sonuclar/karar.md", "§4 madde 4: 'harcanan ≈12.6 GPU-saat / 30: H03 ≈6.1, H02 ≈6.54'",
          birim="saat", butce=30)
    kayit("KAY", "gpu_saat_ebeveyn_tahmin", "ebeveyn eğitimi (önceki çalışma, T4)", "5–5.5", "MWS/evidence/software_manifest.md",
          "Donanım ve Süre Kayıtları: '~5–5.5 GPU-saat (tahmin)' (ekran görüntüsü; makine ölçümü yok)", birim="saat",
          uyari="Tahmin; ölçüm değil. Bütçeye sayılmadı (önceki çalışma)")
    kayit("KAY", "k5_test_toplam_sure_sn", "K5 test açılışı (36 koşum, CPU)", 5408, "DWS/sonuclar/test-acilis.md", "§6 satır 60", birim="sn")
    kayit("KAY", "tur_sayisi", "K4 manipülasyon döngüsü", 1, "DWS/sonuclar/karar.md", "§4 madde 4; manifest 'fiilen 1 tur'",
          uyari="Durma kuralı (2 tur Δ<0.003) tetiklenmedi; K5'e kullanıcı kararıyla geçildi")
    sh = h03["sure_onucus_sirali"]
    kayit("KAY", "epoch_egitim_orani_L200_L50", "A100 ön-uçuş (sıralı)", sh["oran_L200_L50_epoch_egitim_onucus_A100"], hp,
          "sure_onucus_sirali.oran_L200_L50_epoch_egitim_onucus_A100", birim="×",
          T4_duman=sh["oran_L200_L50_epoch_train_T4_duman"], kart_FLOP=sh["kart_FLOP_modeli_oran"], Kang_T5=sh["kart_Kang_T5_oran"])

    # ============================================================ 9. NİTEL PANEL (G2)
    gp = os.path.join(DWS, "sonuclar", "G2_nitel_panel.csv")
    goruldu = set()
    for i, row in csv_satirlari(gp):
        if (row["kategori"], row["user_id"]) in goruldu:
            continue
        goruldu.add((row["kategori"], row["user_id"]))
        kayit("NIT", "hedef_sira0_maskesiz/maskeli", "ebeveyn s42 (valid)", int(row["hedef_sira0_maskesiz"]), rel(gp), "satır %d" % i,
              bolum="valid", kategori=row["kategori"], user_id=int(row["user_id"]), hedef=row["hedef_film_adi"],
              sira_maskeli=int(row["hedef_sira0_maskeli"]), gecmis_ustte_d=int(row["gecmis_ustte_d"]),
              gecmis_top10_g=int(row["gecmis_top10_maskesiz_g"]), gecmis_uzunlugu=int(row["gecmis_uzunlugu"]))
    g2md = open(os.path.join(DWS, "sonuclar", "G2_nitel_panel.md"), encoding="utf-8").read().splitlines()
    for i, ln in enumerate(g2md, start=1):
        mm = re.search(r"Aday küme büyüklüğü: (\d+)", ln)
        if mm:
            kat = "T" if "T1, T2" in ln else ("K" if "**K" in ln else "D")
            kayit("NIT", "aday_kume_buyuklugu", "ön-kayıtlı seçim ölçütü (seed 20261012)", int(mm.group(1)), "DWS/sonuclar/G2_nitel_panel.md",
                  "satır %d" % i, kategori=kat)
        mm = re.search(r"medyan\(d\) = (\d+), medyan\(g\) = (\d+)", ln)
        if mm:
            kayit("NIT", "populasyon_medyan_d", "ebeveyn s42 (valid)", int(mm.group(1)), "DWS/sonuclar/G2_nitel_panel.md", "satır %d" % i)
            kayit("NIT", "populasyon_medyan_g", "ebeveyn s42 (valid)", int(mm.group(2)), "DWS/sonuclar/G2_nitel_panel.md", "satır %d" % i)

    # ============================================================ 10. LİTERATÜR (bağlam; tablolarda kendi ölçümlerle yan yana KONMAZ)
    cipa = "DWS/notlar/literatur-cipa.md"
    litm = "MWS/notes/literature.md"
    for metrik, yontem, deger, konum, atif, ek in [
        ("ndcg@10_uni100", "SASRec (Kang & McAuley 2018 T3; BCE, len 200, dropout 0.2, uni100 eğitim öğeleri hariç)", 0.5905, "§2b S1", "kang_2018_sasrec", {}),
        ("ndcg@10_uni100_L50", "SASRec (Kang & McAuley 2018 T5, n=50)", 0.557, "§2b S2", "kang_2018_sasrec", {}),
        ("ndcg@10_uni100_L200", "SASRec (Kang & McAuley 2018 T5, n=200)", 0.587, "§2b S2", "kang_2018_sasrec", {}),
        ("fark_ndcg@10_L200_L50_uni100", "SASRec (Kang & McAuley 2018 T5; 0.557 → 0.587)", 0.030, "§5b satır (b)", "kang_2018_sasrec", {"bicim": "+0.030 (%5.4)"}),
        ("ndcg@10_full_L50", "SASRec BCE (Klenitskiy & Vasilev 2023 §4)", 0.1135, "§2a F4", "klenitskiy_2023_dross", {}),
        ("ndcg@10_full_L200", "SASRec BCE (Klenitskiy & Vasilev 2023 T2)", 0.1341, "§2a F5", "klenitskiy_2023_dross", {}),
        ("fark_ndcg@10_L200_L50_full", "SASRec BCE (Klenitskiy & Vasilev 2023; 0.1135 → 0.1341)", 0.021, "§5b satır (b)", "klenitskiy_2023_dross", {"bicim": "+0.021 (%18)"}),
        ("ndcg@10_full_CE_L200", "SASRec+ CE (Klenitskiy & Vasilev 2023 T2)", 0.1821, "§2a F9", "klenitskiy_2023_dross", {}),
        ("ndcg@10_full_sampledCE3000", "SASRec+ 3000 (Klenitskiy & Vasilev 2023 T2)", 0.1857, "§2a F10", "klenitskiy_2023_dross", {}),
        ("ndcg@10_full_softmax_L200", "SASRec-Softmax (Petrov & Macdonald 2023 gSASRec T3)", 0.169, "§2a F7", "petrov_2023_gsasrec", {}),
        ("ndcg@10_pop100", "SASRec BCE (Petrov & Macdonald 2022 T5a)", 0.4033, "§2b S3", "petrov_2022_bert4rec", {}),
        ("ndcg@10_full", "SASRec BCE (Petrov & Macdonald 2022 T5a)", 0.1078, "§2a F3", "petrov_2022_bert4rec", {"not_": "pop100/full ≈ ×3.7"}),
        ("hr@10_uni100", "SASRec (Dallmann vd. 2021 T3, BPR)", 0.798, "§2b S4", "dallmann_2021_sampling", {}),
        ("hr@10_pop100", "SASRec (Dallmann vd. 2021 T3, BPR)", 0.656, "§2b S4", "dallmann_2021_sampling", {}),
        ("hr@10_full", "SASRec (Dallmann vd. 2021 T3, BPR)", 0.185, "§2b S4", "dallmann_2021_sampling", {}),
    ]:
        kayit("LIT", metrik, yontem, deger, cipa, konum, kaynak="literatur", atif=atif, veri_seti="MovieLens-1M (kaynağın ön-işlemesi)",
              uyari="Aynı koşulda üretilmedi; kendi ölçümlerimizle aynı sayısal tabloya konmaz, yalnız bağlam", **{k.rstrip("_"): v for k, v in ek.items()})
    for metrik, yontem, deger, konum in [
        ("ndcg@10_full_LOO", "SASRec (Volodkevich vd. 2026 SplitLight T4; hakemsiz ön-baskı)", 0.1861, "satır 130 (F12)"),
        ("ndcg@10_full_LOO_karistirilmis", "SASRec, çakışan zaman damgaları karıştırılmış (SplitLight T4)", 0.1685, "satır 131 (F12s)"),
        ("ndcg@10_GTS_q0.9", "SASRec GTS q0.9 (SplitLight T4)", 0.0905, "satır 132 (F13)"),
        ("zaman_damgasi_cakisma_orani", "ML-1M etkileşimleri (SplitLight T3)", 0.5289, "satır 185 (%52.89)"),
    ]:
        kayit("LIT", metrik, yontem, deger, litm, konum, kaynak="literatur", atif="volodkevich_2026_splitlight",
              veri_seti="MovieLens-1M (5-core + ardışık tekrar silme)", uyari="Hakemsiz ön-baskı: 'ön-baskıda bildirildiği üzere' dili; bağlam")
    kayit("LIT", "tek_gunde_tum_puanlar_kullanici_orani", "Fan vd. 2024 (MovieLens1518)", 0.4919, litm, "satır 170 (%49.19)", kaynak="literatur",
          atif="fan_2024_movielens", veri_seti="MovieLens1518 (ML-25M alt kümesi; ML-1M DEĞİL)",
          uyari="arXiv HTML'den; tam metinden teyit önerildi (literature.md); 2026-10-13 şef: veri_seti etiketi düzeltildi (literature.md §3.2, taslak.md), ML-1M mekanizması olarak kullanılmaz")

    # ============================================================ 11. CONFIG (Tablo 1: RecBole vs Kang)
    cfg_rb = "MWS/evidence/software_manifest.md"
    for metrik, rb, kang, birim in [
        ("gizli_boyut_d", 64, 50, ""), ("blok_sayisi", 2, 2, ""), ("baslik_sayisi", 2, 1, ""),
        ("dropout", 0.5, 0.2, ""), ("max_dizi_uzunlugu", 50, 200, ""), ("ogrenme_orani", 0.001, 0.001, ""),
        ("batch", 2048, 128, ""),
    ]:
        kayit("CFG", metrik, "RecBole 1.2.1 SASRec varsayılanı", rb, [cfg_rb, cipa],
              "manifest §1.2 'SASRec modeli' (RB/properties/model/SASRec.yaml, dataset/sample.yaml); literatur-cipa.md §1 yapısal farklar tablosu",
              kaynak="yazilim")
        kayit("CFG", metrik, "SASRec orijinal (Kang & McAuley 2018, ML-1M)", kang, cipa, "§1 yapısal farklar tablosu", kaynak="literatur",
              atif="kang_2018_sasrec", veri_seti="MovieLens-1M (Kang & McAuley 2018 ön-işlemesi; bu çalışmada yeniden koşulmadı)",
              degisiklik=DEG + ": veri_seti düzeltildi (önceki etiket 'filtresiz 6,040 / P1 TO+LOO' orijinal SASRec kurulumunu tanımlamıyordu)")
    kayit("CFG", "aday_sayisi_full", "RecBole 1.2.1 full ranking (padding hariç)", 3706, cfg_rb, "§1.2: '3,706 aday'")
    for run, prot in [("h01a3_uni100_s42", "uni100"), ("h01a3_pop100_s42", "pop100")]:
        d = done(run)[1]["metrics"]
        kayit("CFG", "ort_aday_sayisi", "RecBole 1.2.1 %s (100 negatif, yerine koyarak; geçmiş dışlanmaz)" % prot, d["ort_aday_sayisi"],
              "DWS/runs/%s/.done" % run, "metrics.ort_aday_sayisi", protokol=prot, seed="42",
              neg_gecmiste_oran=d.get("neg_gecmiste_oran"), kullanici_gecmiste_neg_var_oran=d.get("kullanici_gecmiste_neg_var_oran"),
              neg_tekrar_oran=d.get("neg_tekrar_oran"))

    # ============================================================ 12. EK 2026-10-13: H02 test ayrıntısı, D2 teşhisi, karar eki, kademe, deney kaydı güncel
    ek_2026_10_13(ta2, t2p, gruplar, kesik, oz, ozr, merdiven)

    # ============================================================ 13. HAKEM TUR 1 (R2, R4, R5, R15, R16) — evidence/scripts/hakem_tur1.py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hakem_tur1
    hakem_tur1.uygula(sys.modules[__name__], ta)

    # ============================================================ 14. HAKEM EK KONTROLLERİ (R9, R11, R12, R13, R14) — evidence/scripts/hakem_ek.py (HKM-*)
    import hakem_ek
    hakem_ek.uygula(sys.modules[__name__])

    # ============================================================ 15. MAKALE SONRASI: sınırlılık kontrolleri A1–A3 (SNR-*) + H04 GRU4Rec (G4R-*), KAY-046+
    import sinir_h04
    sinir_h04.uygula(sys.modules[__name__])

    # ============================================================ G1 tamamlanma denetimi (karar.md §9.11)
    g1v = done("H03_len200_pop100_s2020")[1]["metrics"]["val_ndcg@10"]
    t = done("H03_len200-test_pop100_s2020")[1]["metrics"].get("kontrol_valid_ndcg@10")
    denetle(abs(g1v - t) < 1e-9, "G1 L200 s2020 valid (%s) test kontrol_valid (%s) ile eşleşmiyor" % (g1v, t))

    # .md kaynaklı tekil sayılar: değer kaynak metinde gerçekten geçiyor mu? (elle yazım denetimi)
    for r in KAYITLAR:
        kd = r["kaynak_dosya"]
        if not isinstance(kd, str) or not kd.endswith(".md") or not isinstance(r["deger"], (int, float)) or isinstance(r["deger"], bool):
            continue
        yol = os.path.join(DWS, kd[4:]) if kd.startswith("DWS/") else os.path.join(MWS, kd[4:])
        metin = open(yol, encoding="utf-8").read()
        v = r["deger"]
        adaylar = {("%g" % v), ("%.4f" % v), ("{:,}".format(v) if isinstance(v, int) else ""), ("%.2f" % (v * 100)), ("%.1f" % v)}
        adaylar.discard("")
        denetle(any(a in metin for a in adaylar), "%s değeri %s kaynak metinde bulunamadı (%s)" % (r["id"], v, kd))

    if HATALAR:
        print("ÇAPRAZ DENETİM HATALARI:\n  " + "\n  ".join(HATALAR))
        sys.exit(3)

    out = {
        "deney_meta": {
            "dws": DWS,
            "donanim": "Eğitim: Colab Tesla T4 (ebeveyn, H02 kısmen), Colab A100-SXM4-80GB (H03), A100-SXM4-40GB (H02 kısmen); tüm değerlendirmeler yerel M3 Pro CPU (arm64)",
            "tarih": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tekrar_sayisi": 3,
            "seedler": [42, 1234, 2020],
            "kosul": "RecBole 1.2.1 SASRec, ML-1M filtresiz; valid ve test AYRI kayıt; test kilidi iki kez açıldı: K5 ilk açılış "
                     "(2026-10-12T22:53 → 2026-10-13T00:23; ebeveyn + L50 + L200, 36 koşum) ve H02_P2 ikinci açılışı (2026-10-13T01:07 → 21:22; "
                     "12 koşum, karar girdisi değil). D2 teşhisi test sonrası, yalnız valid. std ddof=1. Kullanıcı-düzeyi GA'lar seed varyansını içermez.",
            "uretici": "evidence/scripts/build_evidence.py",
            "capraz_denetim": "geçti (test .done == test-acilis.json; valid ort == test-acilis valid; maskeli CSV == maskeli_ozet.json; G1 L200 s2020 == test kontrol_valid; "
                              "H02 test .done == test-acilis-h02.json == leaderboard-test-h02.csv (12/12); H02 valid full == H02_ikincil.json; P1 test == ilk açılış MRD; "
                              "D2 .done == teshis.json == D2_teshis.json; D2 U == H03 L200 valid, B == L50 valid; ön-kayıt/betik sha == güncel dosya; HAKEM: .done == metrics.json == birleşik JSON == sonuclar CSV == kullanıcı CSV yeniden hesabı (R9/R11/R12/R14), "
                              "BEKLENTI sha == ONKAYIT_MUHUR == JSON onkayit, R13 betik + 20 girdi sha == güncel dosyalar; SINIR A1–A3: .done == metrics.json == birleşik JSON == sonuclar CSV (A1 run hücre CSV dahil), A2 T3 sayımı CSV'den yeniden, A1/A3 okuma kuralı yeniden, BEKLENTI sha == mühür; H04: tam .done == teşhis kimliği == betimsel full, betimsel .done == JSON == CSV, SASRec L50 betimsel == MRD L50 (4 hane), ckpt sha == H04_MUHUR, ön-kayıt kopyası == kart Sonuç üstü)",
            "guncelleme": "2026-10-13 Faz 2 ek: H02 ikinci test açılışı, D2 teşhisi, karar eki (KRR), veri_seti düzeltmeleri (her düzeltilen kayıtta 'degisiklik' alanı); "
                          "2026-10-14 hakem tur 1 (hakem_tur1.py): LIT-021, KAY-043, ham-değer p (FRK/D2T), H02 ters sıra ayrıştırması, REP/LIT etiketleri; "
                          "2026-10-14 hakem ek kontrolleri (hakem_ek.py): HKM-* (R9, R11, R12, R13 damgasız, R14; hakem sonrası, test sonrası, yalnız valid), KAY-044/045 (118 damgalı koşum); "
                          "2026-10-15 sınırlılık kontrolleri + H04 (sinir_h04.py): SNR-* (A1–A3; makale sonrası; A2 test sonrası keşifsel; A3 yaklaşık), G4R-* (GRU4Rec; KIRMIZI kapı, yalnız betimsel), KAY-046+ (güncel damgalı toplam)",
            "kayit_sayisi": len(KAYITLAR),
            "onek_sayilari": SAYAC,
        },
        "kayitlar": KAYITLAR,
    }
    # terk işaretlerini koru (şef koyduysa)
    ep = os.path.join(MWS, "evidence", "evidence.json")
    if os.path.exists(ep):
        eski = jload(ep)
        terk = {r["id"]: r for r in eski.get("kayitlar", []) if r.get("durum") == "terk"}
        for r in KAYITLAR:
            if r["id"] in terk:
                r["durum"] = "terk"
                if "paradigma" in terk[r["id"]]:
                    r["paradigma"] = terk[r["id"]]["paradigma"]
    with open(ep, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("yazıldı:", ep, "kayıt:", len(KAYITLAR), SAYAC)
    print("yazıldı:", mcsv)


if __name__ == "__main__":
    main()
