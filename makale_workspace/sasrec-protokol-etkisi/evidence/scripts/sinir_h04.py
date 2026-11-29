# -*- coding: utf-8 -*-
"""
sinir_h04.py — makale sonrası sınırlılık kontrolleri (A1–A3; önek SNR-) ve H04 GRU4Rec ikinci model kolu (önek G4R-),
ayrıca deney kaydı devamı (KAY-046+). build_evidence.py içinden hakem_ek.uygula'dan SONRA çağrılır; mevcut id'ler kaymaz.

Kaynaklar (DWS yalnız okunur):
  A1: sonuclar/SINIR_A1.json + SINIR_A1_fark.csv + SINIR_A1_hucre.csv;  runs/SINIR_A1_s*/.done, metrics.json, a1_hucre.csv
  A2: sonuclar/SINIR_A2.json + SINIR_A2_kirilim.csv + SINIR_A2_fark.csv; runs/SINIR_A2-test_s*/.done (alt_grup)
  A3: sonuclar/SINIR_A3.json + SINIR_A3_kume.csv;                       runs/SINIR_A3_s*/.done
  ön-kayıt: varyantlar/SINIR_A{1,2,3}/BEKLENTI.md + varyantlar/SINIR_ortak/ONKAYIT_MUHUR.txt
  H04: hipotezler/H04.md (Sonuç), sonuclar/h04-teshis.md, sonuclar/replikasyon-h04.md, sonuclar/muhurlu/H04_MUHUR.json,
       sonuclar/muhurlu/H04_kart_onkayit.md, runs/H04_gru4rec_tam_s*/.done (valid), varyantlar/H04_teshis/cikti/*.json,
       sonuclar/H04_betimsel.json + H04_betimsel.csv, runs/H04_betimsel_s*/.done, ckpt/H04_gru4rec_tam_s*/GRU4Rec-best.pth

Çapraz denetimler (başarısızsa build_evidence rc=3): .done rc=0 ve .done.metrics == metrics.json; .done ↔ birleşik JSON
(seed düzeyi); JSON ↔ sonuclar CSV (satır satır); run CSV ↔ sonuclar CSV (A1 hücre); A2 T3 sayımları fark CSV'sinden
yeniden; BEKLENTI sha == mühür == JSON onkayit; mühür zamanı < ilk SINIR koşumu; H04 tam .done == teşhis kimliği ==
betimsel full; SASRec L50 betimsel == MRD L50 doğrulama (4 hane); ckpt sha == H04_MUHUR; H04 ön-kayıt kopyası sha == mühür.

Etiketler (BAĞLAYICI): A1/A3 "makale sonrası sınırlılık kontrolü"; A2 ayrıca "test sonrası, keşifsel"; A3 ayrıca "yaklaşık
(eğitimsiz)". H04 kayıtları durum=gecerli ama aciklama "KIRMIZI replikasyon kapısı; yalnız betimsel; sınıf/iddia yok; test yok".
"""
import csv
import gzip
import hashlib
import json
import os
import re
import statistics as st

DEGH = "2026-10-15 kanit-cikarici (sınırlılık kontrolleri A1–A3 + H04)"
ACK = "makale sonrası sınırlılık kontrolü"
ACK1 = ACK + "; yalnız valid; ön-kayıtlı (mühür 2026-10-14T19:22:33Z); eğitim yok, test yok; yerel CPU"
ACK2 = ACK + "; test sonrası, keşifsel; karar değiştirmez; yeni test çağrısı yok (K5 ilk açılış çıktıları okundu)"
ACK3 = ACK + "; yaklaşık (eğitimsiz) yeniden puanlama; kesin ölçüm yeniden eğitim ister; yalnız valid"
ACKH = "KIRMIZI replikasyon kapısı; yalnız betimsel; sınıf/iddia yok; test yok"
VERI = "MovieLens-1M (filtresiz, 6,040 kullanıcı / 3,706 öğe; P1 TO+LOO)"
SEED = ["42", "1234", "2020"]
MUHUR = "varyantlar/SINIR_ortak/ONKAYIT_MUHUR.txt"
ONK = {"A1": "varyantlar/SINIR_A1/BEKLENTI.md", "A2": "varyantlar/SINIR_A2/BEKLENTI.md", "A3": "varyantlar/SINIR_A3/BEKLENTI.md"}
SON = {}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _satirlar(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt", encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            yield i, row


def _y(a, b, tol):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def _ids(B, onek):
    return [r["id"] for r in B.KAYITLAR if r["id"].startswith(onek + "-")]


# ================================================================== ön-kayıt mührü (A1–A3)
def onkayit(B):
    D = B.DWS
    satirlar = open(os.path.join(D, MUHUR), encoding="utf-8").read().splitlines()
    m_sha, m_satir = {}, {}
    for i, ln in enumerate(satirlar, start=1):
        mm = re.match(r"^([0-9a-f]{64})\s+(\S+)$", ln.strip())
        if mm:
            m_sha[mm.group(2)] = mm.group(1)
            m_satir[mm.group(2)] = i
    mz = [ln for ln in satirlar if "Mühür zamanı" in ln]
    muhur_zamani = mz[0].split(":", 1)[1].strip() if mz else None
    B.denetle(muhur_zamani == "2026-10-14T19:22:33Z", "SINIR ONKAYIT_MUHUR zamanı okunamadı: %s" % muhur_zamani)
    out = {}
    for k, yol in ONK.items():
        guncel = _sha(os.path.join(D, yol))
        B.denetle(m_sha.get(yol) == guncel, "%s güncel sha != mühür" % yol)
        js = B.jload(os.path.join(D, "sonuclar", "SINIR_%s.json" % k))
        B.denetle(js["onkayit"]["sha256"] == guncel and js["onkayit"]["muhurle_esit"] is True, "SINIR_%s.json onkayit sha != güncel" % k)
        bm = open(os.path.join(D, yol), encoding="utf-8").read()
        yz = re.search(r"Yazılma zamanı:\*\*\s*([0-9T:\-]+Z)", bm)
        out[k] = B.kayit("SNR", "onkayit_sha256", "SINIR_%s ön-kayıt (BEKLENTI.md)" % k, guncel, ["DWS/" + yol, "DWS/" + MUHUR],
                         "%s sha256; mühür satırı %s" % (yol, m_satir.get(yol)), bolum=("test" if k == "A2" else "valid"), kontrol=k,
                         muhur_zamani_utc=muhur_zamani, yazilma_zamani_utc=(yz.group(1) if yz else None), betik_sha256=js["betik_sha256"],
                         aciklama={"A1": ACK1, "A2": ACK2, "A3": ACK3}[k] + "; ön-kayıt koşumdan önce yazıldı ve mühürlendi",
                         degisiklik=DEGH + ": yeni kayıt")
    SON["onkayit"] = {k: r["id"] for k, r in out.items()}
    return muhur_zamani


def kosumlar(B, run_fmt, varyant, hipotez):
    res = {}
    for s in SEED:
        run = run_fmt % s
        p, d = B.done(run)
        mj = B.jload(os.path.join(B.DWS, "runs", run, "metrics.json"))
        B.denetle(d["metrics"] == mj, ".done metrics != metrics.json %s" % run)
        cf = B.jload(os.path.join(B.DWS, "runs", run, "config.json"))
        B.denetle(cf.get("varyant") == varyant and cf.get("hipotez") == hipotez, "config varyant/hipotez beklenmedik %s" % run)
        res[s] = (run, d, cf)
    return res


# ================================================================== A1
def a1(B):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "SINIR_A1.json")
    fp = os.path.join(D, "sonuclar", "SINIR_A1_fark.csv")
    hp = os.path.join(D, "sonuclar", "SINIR_A1_hucre.csv")
    j = B.jload(jp)
    ks = kosumlar(B, "SINIR_A1_s%s", "SINIR_A1", "SINIR")
    B.denetle(j["eksik_seed"] == [], "A1 eksik seed var")
    for s, (run, d, cf) in ks.items():
        B.denetle(cf["baslangic"] > "2026-10-14T22:22:33", "A1 koşumu mühürden önce başlamış görünüyor %s" % run)   # yerel = UTC+3
        B.denetle(not any(k.startswith(("val_", "test_")) for k in d["metrics"]), "%s val_/test_ anahtarı taşıyor" % run)
        m = d["metrics"]
        B.denetle(m["sinir_a1_kimlik_gecti"] == 1 and m["duman_n"] == 0, "A1 kimlik/duman %s" % run)
        i = SEED.index(s)
        for p in ["pop100", "uni100"]:
            for met in ["ndcg@10", "hit@10"]:
                for kol in ["ebeveyn", "L50", "L200"]:
                    h = j["protokol"][p]["duzey"][met][kol]["hucre"][i]
                    B.denetle(_y(m["sinir_a1_%s_%s_%s_ort5" % (p, kol, met)], st.mean(h), 2e-6)
                              and _y(m["sinir_a1_%s_%s_%s_sd5" % (p, kol, met)], st.stdev(h), 3e-6), "A1 .done düzey != json %s %s %s %s" % (run, p, kol, met))
                for c in ["L200-L50", "L200-ebeveyn", "L50-ebeveyn"]:
                    h = j["protokol"][p]["fark"]["%s|%s" % (c, met)]["hucre"][i]
                    B.denetle(_y(m["sinir_a1_%s_%s_%s_ort5" % (p, c, met)], st.mean(h), 2e-6)
                              and _y(m["sinir_a1_%s_%s_%s_sd5" % (p, c, met)], st.stdev(h), 3e-6)
                              and _y(m["sinir_a1_%s_%s_%s_ana" % (p, c, met)], h[0], 1e-6), "A1 .done fark != json %s %s %s %s" % (run, p, c, met))
            kim = j["kosum"][s]["kimlik"][p]
            B.denetle(kim["gecti"] is True and all(v == 0 for v in kim["K1_ebeveyn_R11_sira_farkli"].values())
                      and kim["K2_L50"]["sira_farkli"] == 0 and kim["K2_L200"]["sira_farkli"] == 0
                      and all(x["kollar_ayni"] and x["R11_ile_ayni"] for x in kim["K3_negatif"].values()), "A1 kimlik %s %s" % (s, p))
    SON["a1_kimlik"] = B.kayit("SNR", "kimlik_gecen_seed", "SINIR_A1 kimlik (K1 ebeveyn ↔ R11, K2 L50/L200 ↔ preds_valid, K3 negatif parmak izi)",
                               sum(1 for s in SEED if all(j["kosum"][s]["kimlik"][p]["gecti"] for p in ["pop100", "uni100"])),
                               [B.rel(jp)] + ["DWS/runs/%s/.done" % ks[s][0] for s in SEED], "kosum[s].kimlik.{pop100,uni100}.gecti",
                               bolum="valid", n=3, aciklama=ACK1 + "; kullanıcı sırası K1/K2'de 6,040/6,040 birebir, üç kol aynı negatifleri gördü (K3)",
                               degisiklik=DEGH + ": yeni kayıt")["id"]
    # hücre CSV ↔ json ↔ run CSV
    cek = {s: [s, "101", "202", "303", "404"] for s in SEED}
    run_h = {}
    for s in SEED:
        for _, row in _satirlar(os.path.join(D, "runs", "SINIR_A1_s%s" % s, "a1_hucre.csv")):
            run_h[(s, row["kol"], row["protokol"], row["neg_seed"])] = row
    nh = 0
    for i, row in _satirlar(hp):
        s, kol, p, ns = row["model_seed"], row["kol"], row["protokol"], row["neg_seed"]
        si, ni = SEED.index(s), cek[s].index(ns)
        nh += 1
        for met in ["ndcg@10", "hit@10"]:
            B.denetle(_y(row[met], j["protokol"][p]["duzey"][met][kol]["hucre"][si][ni], 1e-6), "A1 hücre CSV != json %s %s %s %s" % (s, kol, p, ns))
            rr = run_h.get((s, kol, p, ns))
            B.denetle(rr is not None and _y(rr[met], row[met], 1e-6) and rr["neg_sha256"] == row["neg_sha256"], "A1 run hücre CSV != sonuclar %s %s %s %s" % (s, kol, p, ns))
            B.kayit("SNR", "a1_hucre_%s" % met, "SINIR_A1 %s, model seed %s, negatif seed %s" % (kol, s, ns), float(row[met]), B.rel(hp),
                    "satır %d (kol=%s, protokol=%s, model_seed=%s, neg_seed=%s, sütun %s)" % (i, kol, p, s, ns, met),
                    bolum="valid", protokol=p, kol=kol, model_seed=s, neg_seed=ns, ana_cekilis=(row["ana"] == "True"), n_kullanici=int(row["n"]),
                    neg_sha256=row["neg_sha256"], aday_ort=float(row["aday_ort"]), aciklama=ACK1, degisiklik=DEGH + ": yeni kayıt")
    B.denetle(nh == 90 and len(run_h) == 90, "A1 hücre sayısı 90 değil (%d / %d)" % (nh, len(run_h)))
    # düzey (kol × protokol × metrik)
    dz = {}
    for p in ["pop100", "uni100"]:
        for met in ["ndcg@10", "hit@10"]:
            for kol in ["ebeveyn", "L50", "L200"]:
                x = j["protokol"][p]["duzey"][met][kol]
                dz[(p, met, kol)] = B.kayit("SNR", "a1_duzey_%s_ort5" % met, "SINIR_A1 %s (3 model × 5 çekiliş ort.)" % kol, x["ort5"], B.rel(jp),
                                            "protokol.%s.duzey.%s.%s.{ort5,sd_neg,ana_ort}" % (p, met, kol), bolum="valid", protokol=p, kol=kol,
                                            sd_neg=x["sd_neg"], ana_ort=x["ana_ort"], aciklama=ACK1, degisiklik=DEGH + ": yeni kayıt")["id"]
    # fark CSV ↔ json
    fk = {}
    for i, row in _satirlar(fp):
        p, met, c = row["protokol"], row["metrik"], row["karsilastirma"]
        x = j["protokol"][p]["fark"]["%s|%s" % (c, met)]
        for a, b in [("delta_ort5", "delta_ort5"), ("delta_ana", "delta_ana"), ("sd_cekilis_arasi", "sd_cekilis_arasi"),
                     ("sd_cekilis_ici_model", "sd_cekilis_ici(model)"), ("se_kullanici", "se_kullanici_tek_cekilis"),
                     ("sd_neg_duzey_ebeveyn", "sd_neg_duzey_ebeveyn"), ("oran_fark_duzey", "oran_fark_duzey")]:
            B.denetle(_y(row[a], x[b], 1.5e-6), "A1 fark CSV != json %s %s %s %s" % (p, met, c, a))
        B.denetle(_y(row["ga95_alt"], x["ga95"][0], 1.5e-6) and _y(row["ga95_ust"], x["ga95"][1], 1.5e-6), "A1 fark GA %s %s %s" % (p, met, c))
        B.denetle(row["isaret_ayni"] == x["isaret_ayni_hucre"] and x["okuma_E"].startswith(row["okuma_E"]) and row["sinif"] == x["sinif"]
                  and (row["ayirt"] in x["ayirt"]), "A1 fark okuma CSV != json %s %s %s" % (p, met, c))
        # ön-kayıtlı kural yeniden: E1 ⇔ sd_arasi < 0.5·sd_neg; ayırt edilemez ⇔ 2·sd_arasi ≥ |Δ_ana|
        e = "E1" if x["sd_cekilis_arasi"] < 0.5 * x["sd_neg_duzey_ebeveyn"] else "E2"
        ay = "tek çekiliş gürültüsünden ayırt edilemez" if 2 * x["sd_cekilis_arasi"] >= abs(x["delta_ana"]) else "ayırt edilebilir"
        B.denetle(e == row["okuma_E"] and ay == row["ayirt"], "A1 okuma kuralı yeniden hesapla tutmuyor %s %s %s" % (p, met, c))
        uy = None
        if not (0.15 <= x["oran_fark_duzey"] <= 1.0):
            uy = ("Ön-kayıt §4 a priori oran aralığı [0.15, 1.0] DIŞINDA (%.3f): eşli farkın çekiliş sd'si ebeveyn düzey sd_neg'inden büyük "
                  "(kollar arası çekiliş gürültüsü korelasyonu ρ < 0.5 ile tutarlı). Okuma E2'dir; beklenti ihlali bir arıza değil, "
                  "ölçülen gürültü yapısıdır (eşik değişmedi)") % x["oran_fark_duzey"]
        r = B.kayit("SNR", "a1_fark_%s_ort5" % met, "SINIR_A1 %s (5 çekiliş × 3 model ort.)" % c.replace("-", " − "), x["delta_ort5"], B.rel(fp),
                    "satır %d (protokol=%s, metrik=%s, karşılaştırma=%s)" % (i, p, met, c), bolum="valid", protokol=p, karsilastirma=c,
                    ga95=list(x["ga95"]), delta_ana=x["delta_ana"], ana_eksi_ort5=x.get("ana_eksi_ort5"), sd_cekilis_arasi=x["sd_cekilis_arasi"],
                    sd_cekilis_arasi_seed_ort=x.get("sd_cekilis_arasi_seed_ort"), sd_cekilis_ici_model=x["sd_cekilis_ici(model)"],
                    se_kullanici=x["se_kullanici_tek_cekilis"], sd_neg_duzey_ebeveyn=x["sd_neg_duzey_ebeveyn"], oran_fark_duzey=x["oran_fark_duzey"],
                    isaret_ayni=x["isaret_ayni_hucre"], seed_ort5=dict(zip(SEED, x["seed_ort5"])), iki_yonlu=x.get("iki_yonlu"),
                    okuma_E=row["okuma_E"], ayirt=row["ayirt"], sinif=row["sinif"], uyari=uy,
                    aciklama=ACK1 + "; GA kullanıcı düzeyi (15 hücre üzerinden ortalanmış kullanıcı farkı), B=10,000, rng 20261014; seed varyansı hariç",
                    degisiklik=DEGH + ": yeni kayıt")
        fk[(p, met, c)] = r
    B.denetle(len(fk) == 12, "A1 fark satırı 12 değil")
    oz = j["ozet_uni100_ndcg_L200-L50"]
    B.denetle(_y(oz["delta_ort5"], fk[("uni100", "ndcg@10", "L200-L50")]["deger"], 1e-12), "A1 özet != fark")
    oranlar = [r["oran_fark_duzey"] for r in fk.values()]
    e2 = sum(1 for r in fk.values() if r["okuma_E"] == "E2")
    ay_pop = sum(1 for (p, _, _), r in fk.items() if p == "pop100" and r["ayirt"] == "ayırt edilebilir")
    ay_uni = sum(1 for (p, _, _), r in fk.items() if p == "uni100" and r["ayirt"] == "ayırt edilebilir")
    oku = B.kayit("SNR", "onkayitli_okuma", "SINIR_A1 (eşli kol farkının negatif çekiliş varyansı; 12 protokol × metrik × karşılaştırma)", e2,
                  [B.rel(fp), B.rel(jp)], "okuma_E sütunu (E2 sayısı); oran_fark_duzey min/maks; ayirt sütunu",
                  bolum="valid", n_hucre=12, okuma="E2 (eşli fark çekilişe dayanıklı değil) %d/12" % e2,
                  oran_fark_duzey_min=min(oranlar), oran_fark_duzey_maks=max(oranlar),
                  ayirt_edilebilir_pop100=ay_pop, ayirt_edilebilir_uni100=ay_uni, n_pop100=6, n_uni100=6,
                  ozet_uni100_ndcg_L200_L50=fk[("uni100", "ndcg@10", "L200-L50")]["id"], ozet_uni100_hr_L200_L50=fk[("uni100", "hit@10", "L200-L50")]["id"],
                  kaynak_kayitlar=[r["id"] for r in fk.values()],
                  aciklama=ACK1 + "; R11'in HR@10 okuması ('ebeveyn düzey çekiliş gürültüsünü aşar') eşli fark ölçülünce tersine döndü: uni100 L200−L50 "
                                  "NDCG@10 ve HR@10 farkları tek çekiliş gürültüsünden ayırt edilemez",
                  degisiklik=DEGH + ": yeni kayıt")
    SON["a1"] = dict(fark={"%s|%s|%s" % k: v["id"] for k, v in fk.items()}, okuma=oku["id"], duzey={"%s|%s|%s" % k: v for k, v in dz.items()})


# ================================================================== A2 (test sonrası, keşifsel)
def a2(B):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "SINIR_A2.json")
    kp = os.path.join(D, "sonuclar", "SINIR_A2_kirilim.csv")
    fp = os.path.join(D, "sonuclar", "SINIR_A2_fark.csv")
    j = B.jload(jp)
    ks = kosumlar(B, "SINIR_A2-test_s%s", "SINIR_A2-test", "SINIR")
    B.denetle(j["eksik_seed"] == [], "A2 eksik seed var")
    for s, (run, d, cf) in ks.items():
        B.denetle(cf["baslangic"] > "2026-10-14T22:22:33", "A2 koşumu mühürden önce başlamış görünüyor %s" % run)
        B.denetle(d["metrics"]["sinir_a2_kimlik_gecti"] == 1 and j["kosum"][s]["kimlik"]["gecti"] is True
                  and all(v["gecti"] for v in j["kosum"][s]["kimlik"]["dosya"].values()), "A2 kimlik %s" % run)
    ag = {s: ks[s][1]["metrics"]["alt_grup"] for s in SEED}
    n_k = 0
    for i, row in _satirlar(kp):
        b, kol, p, met, g = row["bolum"], row["kol"], row["protokol"], row["metrik"], row["grup"]
        anahtar = "%s_%s_%s_%s_%s" % (b, kol, p, met, g)
        sv = [float(row["s" + s]) for s in SEED]
        for s, v in zip(SEED, sv):
            B.denetle(anahtar in ag[s] and _y(ag[s][anahtar], v, 1.5e-6), "A2 kırılım CSV != .done %s s%s" % (anahtar, s))
            B.denetle(ag[s].get("n_%s_%s" % (b, g)) == int(row["n"]), "A2 n uyuşmuyor %s" % anahtar)
        B.denetle(_y(row["ort"], st.mean(sv), 2e-6), "A2 kırılım ort != seed ort %s" % anahtar)
        n_k += 1
        B.kayit("SNR", "a2_%s_%s" % (met, p), "SINIR_A2 %s, alt grup %s" % (kol, g), float(row["ort"]), B.rel(kp),
                "satır %d (bolum=%s, kol=%s, protokol=%s, metrik=%s, grup=%s)" % (i, b, kol, p, met, g), bolum=b, protokol=p, kol=kol, grup=g,
                n_kullanici=int(row["n"]), std=float(row["sd"]), n=3, seed_degerleri=dict(zip(SEED, sv)),
                oran_full=(float(row["oran_full"]) if row["oran_full"] not in ("", None) else None),
                aciklama=(ACK2 if b == "test" else ACK + "; valid yan yana (K3.5 değerleriyle aynı tanım); keşifsel"), degisiklik=DEGH + ": yeni kayıt")
    B.denetle(n_k == 336, "A2 kırılım satırı 336 değil (%d)" % n_k)
    # fark CSV + T3 yeniden sayım
    fk = {}
    for i, row in _satirlar(fp):
        b, p, c, g = row["bolum"], row["protokol"], row["karsilastirma"], row["grup"]
        r = B.kayit("SNR", "a2_fark_ndcg@10", "SINIR_A2 %s, alt grup %s" % (c.replace("-", " − "), g), float(row["fark_ndcg@10"]), B.rel(fp),
                    "satır %d (bolum=%s, protokol=%s, karşılaştırma=%s, grup=%s)" % (i, b, p, c, g), bolum=b, protokol=p, karsilastirma=c, grup=g,
                    n_kullanici=int(row["n"]), ga95=[float(row["ga95_alt"]), float(row["ga95_ust"])], fark_hit10=float(row["fark_hit@10"]),
                    seed_farklari=dict(zip(SEED, json.loads(row["seed"]))),
                    aciklama=(ACK2 if b == "test" else ACK + "; valid yan yana; keşifsel") + "; GA kullanıcı düzeyi, seed varyansı hariç, B=10,000, rng 20261014",
                    degisiklik=DEGH + ": yeni kayıt")
        fk[(b, p, c, g)] = r
    B.denetle(len(fk) == 144, "A2 fark satırı 144 değil")
    hucreler = sorted(set(k[1:] for k in fk))
    B.denetle(len(hucreler) == 72, "A2 hücre sayısı 72 değil")
    disla = lambda g: g[0] > 0 or g[1] < 0
    isa = lambda x: (x > 0) - (x < 0)
    uyum = sum(1 for h in hucreler if isa(fk[("valid",) + h]["deger"]) == isa(fk[("test",) + h]["deger"]))
    vd = [h for h in hucreler if disla(fk[("valid",) + h]["ga95"])]
    vd_ayni = sum(1 for h in vd if isa(fk[("valid",) + h]["deger"]) == isa(fk[("test",) + h]["deger"]))
    td = [h for h in hucreler if disla(fk[("test",) + h]["ga95"])]
    td_ayni = sum(1 for h in td if isa(fk[("valid",) + h]["deger"]) == isa(fk[("test",) + h]["deger"]))
    t3 = j["T3_kol_farki_isareti"]
    B.denetle((t3["hucre"], t3["isaret_uyumu"], t3["valid_GA_sifiri_disliyor"], t3["bunlardan_testte_isaret_ayni"],
               t3["test_GA_sifiri_disliyor"], t3["bunlardan_validde_isaret_ayni"]) == (72, uyum, len(vd), vd_ayni, len(td), td_ayni),
              "A2 T3 sayımları fark CSV'sinden yeniden üretilemedi")
    ozel = {b: fk[(b, "full", "L200-L50", "gecmis_51_200")] for b in ["valid", "test"]}
    for b in ["valid", "test"]:
        B.denetle(_y(ozel[b]["deger"], t3["ozel_L200-L50_full_51_200"][b]["fark"], 1.5e-6), "A2 özel hücre %s" % b)
    t3r = B.kayit("SNR", "a2_t3_isaret_uyumu", "SINIR_A2 T3 kol farkı işareti (6 alt grup × 4 protokol × 3 karşılaştırma, valid ↔ test)", uyum,
                  [B.rel(fp), B.rel(jp)], "fark CSV'sinden yeniden sayım == T3_kol_farki_isareti", bolum="test", n_hucre=72,
                  valid_GA_sifiri_disliyor=len(vd), bunlardan_testte_isaret_ayni=vd_ayni, test_GA_sifiri_disliyor=len(td),
                  bunlardan_validde_isaret_ayni=td_ayni, ozel_L200_L50_full_51_200={b: ozel[b]["id"] for b in ozel},
                  aciklama=ACK2, degisiklik=DEGH + ": yeni kayıt")
    # T1 / T2
    t1 = {}
    for k, v in j["T1_sisme_sirasi"].items():
        b, kol = k.split("|")
        t1[k] = B.kayit("SNR", "a2_t1_sisme_sirasi_korunan", "SINIR_A2 T1 şişme sırası (%s, %s; uni100/full + pop100/full × kademe + kova)" % (kol, b),
                        v["sayi_4te"], B.rel(jp), "T1_sisme_sirasi['%s'].sayi_4te / okuma" % k, bolum=b, kol=kol, n_sira=4, okuma=v["okuma"],
                        maskeli_kademe=v["maskeli"]["kademe_tail>torso>head"], maskeli_kova=v["maskeli"]["kova_gt200>51_200>le50"],
                        ebeveyn_birincil=(kol == "ebeveyn"),
                        aciklama=(ACK2 if b == "test" else ACK + "; valid yan yana") + ("; L50/L200 betimsel (ön-kayıt §5)" if kol != "ebeveyn" else ""),
                        degisiklik=DEGH + ": yeni kayıt")["id"]
    B.denetle(j["okuma_T1_ebeveyn_test"] == "korunuyor" and j["T1_sisme_sirasi"]["test|ebeveyn"]["sayi_4te"] == 4, "A2 T1 ebeveyn test okuması")
    t2 = {}
    for b, v in j["T2_zayiflik_sirasi"].items():
        t2[b] = B.kayit("SNR", "a2_t2_zayiflik_sirasi", "SINIR_A2 T2 zayıflık sırası (ebeveyn full NDCG@10; head>torso>tail, ≤50>51–200>>200)",
                        int(v["head>torso>tail"]) + int(v["le50>51_200>gt200"]), B.rel(jp), "T2_zayiflik_sirasi.%s" % b, bolum=b, n_sira=2,
                        degerler=v["deger"], aciklama=(ACK2 if b == "test" else ACK + "; valid yan yana"), degisiklik=DEGH + ": yeni kayıt")["id"]
    SON["a2"] = dict(t3=t3r["id"], t1=t1, t2=t2, ozel={b: ozel[b]["id"] for b in ozel})


# ================================================================== A3 (yaklaşık, eğitimsiz)
def a3(B):
    D = B.DWS
    jp = os.path.join(D, "sonuclar", "SINIR_A3.json")
    kp = os.path.join(D, "sonuclar", "SINIR_A3_kume.csv")
    j = B.jload(jp)
    ks = kosumlar(B, "SINIR_A3_s%s", "SINIR_A3", "SINIR")
    B.denetle(j["eksik_seed"] == [], "A3 eksik seed var")
    for s, (run, d, cf) in ks.items():
        m = d["metrics"]
        B.denetle(cf["baslangic"] > "2026-10-14T22:22:33", "A3 koşumu mühürden önce başlamış görünüyor %s" % run)
        kim = j["kosum"][s]["kimlik"]
        B.denetle(m["sinir_a3_kimlik_gecti"] == 1 and kim["gecti"] and kim["full_sira_farkli"] == 0 and kim["maskeli_sira_farkli"] == 0
                  and kim["degisen_n"] == 1978, "A3 kimlik %s" % run)
        sy = j["sayim"]
        B.denetle(m["sinir_a3_degisen_n"] == sy["degisen"] and m["sinir_a3_sizintili_n"] == sy["sizintili"]
                  and m["sinir_a3_hedef_ham_test_f32_n"] == sy["hedef_ham_test_f32"] and m["sinir_a3_girdi_degisen_hedef_ayni_n"] == sy["hedef_ayni_girdi_degisen"],
                  "A3 sayım .done != json %s" % run)
        i = SEED.index(s)
        for kume, kv in j["kume"].items():
            B.denetle(m["sinir_a3_n_%s" % kume] == kv["n"], "A3 n %s %s" % (kume, run))
            for pm in ["full|ndcg@10", "full|hit@10", "maskeli|ndcg@10", "maskeli|hit@10"]:
                p, met = pm.split("|")
                B.denetle(_y(m["sinir_a3_%s_%s_f32_%s" % (kume, p, met)], kv[pm]["f32_seed"][i], 1e-12)
                          and _y(m["sinir_a3_%s_%s_ham_%s" % (kume, p, met)], kv[pm]["ham_seed"][i], 1e-12), "A3 .done != json %s %s %s" % (run, kume, pm))
    sy = j["sayim"]
    sayim_id = {}
    for k, v in sy.items():
        sayim_id[k] = B.kayit("SNR", "a3_sayim_%s" % k, "SINIR_A3 sayım (float32 ↔ ham saniye valid hedefi)", v, B.rel(jp), "sayim.%s" % k,
                              bolum="valid", n=6040, aciklama=ACK3, degisiklik=DEGH + ": yeni kayıt")["id"]
    B.denetle(sy["sizintili"] + sy["hedef_ham_test_f32"] == sy["degisen"], "A3 sızıntılı + test hedefi != değişen")
    satir = {}
    for i, row in _satirlar(kp):
        kume, p, met = row["kume"], row["protokol"], row["metrik"]
        kv = j["kume"][kume]["%s|%s" % (p, met)]
        B.denetle(_y(row["f32"], kv["f32_ort"], 1.5e-6) and _y(row["ham"], kv["ham_ort"], 1.5e-6) and _y(row["delta"], kv["delta"], 1.5e-6)
                  and _y(row["ga95_alt"], kv["ga95"][0], 1.5e-6) and _y(row["ga95_ust"], kv["ga95"][1], 1.5e-6)
                  and int(row["n"]) == j["kume"][kume]["n"], "A3 küme CSV != json %s %s %s" % (kume, p, met))
        B.denetle(_y(kv["delta"], st.mean(kv["ham_seed"]) - st.mean(kv["f32_seed"]), 1e-9), "A3 Δ != ham − f32 %s %s" % (kume, p))
        okuma = row["okuma"] or None
        if okuma:
            B.denetle(okuma == j["okuma"][p], "A3 okuma CSV != json %s" % p)
            ga = kv["ga95"]
            yeniden = ("F1" if (-0.003 < ga[0] and ga[1] < 0.003) else ("F2" if (abs(kv["delta"]) >= 0.003 and (ga[0] > 0 or ga[1] < 0)) else "F3"))
            B.denetle(okuma.startswith(yeniden), "A3 ön-kayıtlı okuma kuralı yeniden hesapla tutmuyor %s" % p)
        uy = None
        if kume == "S5_degisen_sizintili" and met == "ndcg@10":
            uy = ("Ön-kayıt §4 a priori beklentisi 'S5 Δ > 0 (model hedefi eğitimde gördü)'; ölçülen Δ %.4f GA [%.4f, %.4f] — beklentinin tersi "
                  "(beklenti-ihlali.md: arıza alarmı olarak işaretlendi, mekanizma ölçülmedi). Ön-kayıt bunu 'kural değil, beklenti' diye "
                  "tanımladı; birincil S2 okumasını değiştirmez. Bu sayı 'bulgu' olarak tabloya konmaz") % (kv["delta"], kv["ga95"][0], kv["ga95"][1])
        if kume == "S6_hedef_ayni":
            uy = "Hedef aynı, yalnız girdi sırası değişebilir (3,879 kullanıcıda girdi değişti): Δ girdi sırası kaymasını yansıtır, hedef değişimini değil; betimsel"
        r = B.kayit("SNR", "a3_delta_%s" % met, "SINIR_A3 ham saniye − float32 (%s, %s)" % (kume, p), float(row["delta"]), B.rel(kp),
                    "satır %d (kume=%s, protokol=%s, metrik=%s)" % (i, kume, p, met), bolum="valid", protokol=p, kume=kume,
                    n_kullanici=int(row["n"]), f32=kv["f32_ort"], ham=kv["ham_ort"], ga95=list(kv["ga95"]),
                    seed_farklari=dict(zip(SEED, kv["delta_seed"])), okuma=okuma, birincil=(kume == "S2_tumu_sizintisiz"), uyari=uy,
                    aciklama=ACK3 + "; GA kullanıcı düzeyi (3 seed ort. kullanıcı farkı), seed varyansı hariç, B=10,000, rng 20261014. "
                                    "Model float32 sırasıyla eğitildi, yalnız valid hedefi/girdisi ham saniyeyle yeniden kuruldu (SINIR_A3.json sinir)",
                    degisiklik=DEGH + ": yeni kayıt")
        satir[(kume, p, met)] = r["id"]
    B.denetle(len(satir) == 24, "A3 küme satırı 24 değil")
    SON["a3"] = dict(satir={"%s|%s|%s" % k: v for k, v in satir.items()}, sayim=sayim_id)


# ================================================================== H04 (GRU4Rec; KIRMIZI, betimsel)
def h04(B):
    D = B.DWS
    tp = "DWS/sonuclar/h04-teshis.md"
    rp = "DWS/sonuclar/replikasyon-h04.md"
    kp = "DWS/hipotezler/H04.md"
    mp = os.path.join(D, "sonuclar", "muhurlu", "H04_MUHUR.json")
    mu = B.jload(mp)
    # ön-kayıt kopyası ve mühür
    onk = os.path.join(D, "sonuclar", "muhurlu", "H04_kart_onkayit.md")
    B.denetle(_sha(onk) == mu["kart"]["sha256"], "H04 ön-kayıt kopyası sha != H04_MUHUR kart sha")
    kart = open(os.path.join(D, "hipotezler", "H04.md"), encoding="utf-8").read()
    onk_m = open(onk, encoding="utf-8").read()
    ust = kart.split("## Sonuç")[0]
    B.denetle(onk_m.split("## Sonuç")[0] == ust, "H04 kartı Sonuç üstü ön-kayıt kopyasından farklı (kart üstü değiştirilmiş)")
    B.kayit("G4R", "onkayit_sha256", "H04 kartı ön-kayıt kopyası (sonuclar/muhurlu/H04_kart_onkayit.md)", mu["kart"]["sha256"],
            ["DWS/sonuclar/muhurlu/H04_kart_onkayit.md", B.rel(mp), kp], "H04_MUHUR.kart.sha256 == shasum(H04_kart_onkayit.md); kart 'Sonuç' üstü kopyayla aynı",
            bolum="valid", aciklama=ACKH + "; kart koşumdan önce yazıldı; Sonuç bölümü sonradan eklendi, üstü değişmedi", degisiklik=DEGH + ": yeni kayıt")
    for yol, sha in sorted(mu["birincil_best"].items()):
        B.denetle(_sha(os.path.join(D, yol)) == sha, "H04 ckpt sha != mühür %s" % yol)
        B.kayit("G4R", "ckpt_sha256", yol.split("/")[1], sha, [B.rel(mp), "DWS/" + yol], "H04_MUHUR.birincil_best['%s'] == shasum(dosya)" % yol,
                bolum="valid", aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")
    # tam eğitim .done (valid)
    tam = kosumlar(B, "H04_gru4rec_tam_s%s", "H04_gru4rec", "H04")
    for s, (run, d, cf) in tam.items():
        m = d["metrics"]
        B.denetle(cf.get("asama") == 3 and m["model"] == "GRU4Rec" and m["param_esit"] is True and m["devam_sayisi"] == 0
                  and m["sizinti_valid"] == 0.0 and m["sizinti_test"] == 0.0 and not any(k.startswith("test_") for k in m), "H04 tam koşum beklenmedik %s" % run)
    gid = {}
    for met in ["ndcg@10", "hit@10", "mrr@10", "recall@10", "precision@10"]:
        v = [tam[s][1]["metrics"]["val_" + met] for s in SEED]
        o, sd = st.mean(v), st.stdev(v)
        gid[met] = B.kayit("G4R", met, "GRU4Rec (RecBole 1.2.1 varsayılan, L=50, A100-40GB)", o, ["DWS/runs/%s/.done" % tam[s][0] for s in SEED],
                           ".done → metrics.val_%s (seed %s)" % (met, "/".join(SEED)), bolum="valid", protokol="full", std=sd, n=3,
                           seed_degerleri=dict(zip(SEED, v)), donanim="Colab NVIDIA A100-SXM4-40GB (eğitim); değerlendirme RecBole (Colab)",
                           aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")["id"]
    ku = [tam[s][1]["metrics"]["val_ndcg@10_kullanici_ort"] for s in SEED]
    B.kayit("G4R", "ndcg@10_kullanici_ort", "GRU4Rec (RecBole 1.2.1 varsayılan)", st.mean(ku), ["DWS/runs/%s/.done" % tam[s][0] for s in SEED],
            ".done → metrics.val_ndcg@10_kullanici_ort", bolum="valid", protokol="full", std=st.stdev(ku), n=3, seed_degerleri=dict(zip(SEED, ku)),
            aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")
    for s in SEED:
        run, d, cf = tam[s]
        m = d["metrics"]
        B.kayit("G4R", "egitim_sure_sn", run, m["egitim_sure_sn"], "DWS/runs/%s/.done" % run, "metrics.egitim_sure_sn", birim="sn", bolum="valid",
                en_iyi_epoch=m["en_iyi_epoch"], toplam_epoch=m["toplam_epoch"], epoch_sure_sn=m["epoch_sure_sn"], tepe_bellek_mb=m["tepe_bellek_mb"],
                cihaz=m["cihaz"], param_sayisi=m["param_sayisi"], model_hiper=m["model_hiper"], devam_sayisi=m["devam_sayisi"], done_sure_sn=d["sure_sn"], aciklama=ACKH,
                degisiklik=DEGH + ": yeni kayıt")
    # replikasyon kapısı (md kaynaklı; değerler metinde aranır)
    rk = open(os.path.join(D, "sonuclar", "replikasyon-h04.md"), encoding="utf-8").read()
    B.denetle("KIRMIZI" in rk.splitlines()[0], "replikasyon-h04.md başlığı KIRMIZI değil")
    B.denetle(abs(round(B.KAYITLAR[[r["id"] for r in B.KAYITLAR].index(gid["ndcg@10"])]["deger"], 4) - 0.1822) < 1e-9, "H04 ort != 0.1822 (replikasyon-h04.md)")
    kapi = B.kayit("G4R", "replikasyon_kapisi_karar", "H04 GRU4Rec replikasyon kapısı (val full NDCG@10)", "KIRMIZI", rp,
                   "başlık + 'Karar' satırı; H04 kart kaydı: SARI üst 0.1788 aşıldı (üst uç)", bolum="valid", protokol="full",
                   olcum=gid["ndcg@10"], uyari="Kapı aralığı literatür TEST değerlerinden kuruldu, ölçüm VALID (h04-teshis.md §2d); sınıf yine KIRMIZI",
                   aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")["id"]
    for metrik, deger, konum, atif in [
            ("replikasyon_band_alt", 0.0671, "tablo 'Literatür değeri/aralığı' (Qiu vd. 2022 DuoRec T2, RecBole, L50, 5-core)", "qiu_2022_duorec"),
            ("replikasyon_band_ust", 0.1648, "tablo 'Literatür değeri/aralığı' (Klenitskiy & Vasilev 2023 T2, CE, L200)", "klenitskiy_2023_dross")]:
        B.kayit("G4R", metrik, "GRU4Rec ML-1M LOO full NDCG@10 (literatür; H04 kapı bandı)", deger, rp, konum, bolum="test",
                kaynak="literatur", atif=atif, veri_seti="MovieLens-1M (kaynağın ön-işlemesi)",
                uyari="Aynı koşulda üretilmedi; TEST değeri; kendi ölçümlerimizle aynı sayısal tabloya konmaz, yalnız bağlam",
                aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")
    for metrik, deger, konum in [("replikasyon_tolerans", 0.007, "tablo 'Tolerans (mutlak)'"),
                                 ("replikasyon_kabul_ust", 0.1718, "tablo 'kabul aralığı [0.0601, 0.1718]'"),
                                 ("replikasyon_sari_ust", 0.1788, "H04 kart kaydı: 'SARI bandı [0.0531, 0.1788]'")]:
        B.kayit("G4R", metrik, "H04 GRU4Rec replikasyon kapısı eşiği (kart tanımı; literatür bandından türetilmiş)", deger, rp, konum, bolum="valid",
                aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")
    # K11: G − S (teşhis; h04-teshis.md + teshis_ozet.json)
    to = B.jload(os.path.join(D, "varyantlar", "H04_teshis", "cikti", "teshis_ozet.json"))
    tor = "DWS/varyantlar/H04_teshis/cikti/teshis_ozet.json"
    teshis_ids = {}
    for k, ad in [("nd_full", "fark_ndcg@10_G_eksi_S_full"), ("nd_mask", "fark_ndcg@10_G_eksi_S_maskeli"),
                  ("hit_full", "fark_hit@10_G_eksi_S_full"), ("hit_mask", "fark_hit@10_G_eksi_S_maskeli"),
                  ("gecmis_top10", "fark_h10_G_eksi_S")]:
        x = to["G_eksi_S"][k]
        teshis_ids[k] = B.kayit("G4R", ad, "GRU4Rec − SASRec L50 (H04 teşhisi, K11)", x["G_eksi_S"], tor, "G_eksi_S.%s" % k, bolum="valid",
                                ga95=x["GA95"], aciklama=ACKH + "; K11 İNCELE tetiği (+0.015 eşiği) — teşhis betimseldir; GA kullanıcı düzeyi, seed varyansı hariç",
                                uyari=("GA H04_betimsel.json ile 4. ondalıkta farklı (ayrı bootstrap koşumu); Ek tablosu H04_betimsel'i kullanır" if k in ("nd_full", "nd_mask") else None),
                                degisiklik=DEGH + ": yeni kayıt")["id"]
    x = to["G_eksi_S"]["maske_kazanci_G_eksi_S"]
    teshis_ids["maske_kazanci"] = B.kayit("G4R", "fark_maske_kazanci_G_eksi_S", "GRU4Rec − SASRec L50 (maskeli − full kazancı)", x["deger"], tor,
                                          "G_eksi_S.maske_kazanci_G_eksi_S", bolum="valid", ga95=x["GA95"], aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")["id"]
    for mod in ["GRU4Rec", "SASRec_L50"]:
        o, sd = to["model_ozet"][mod]["h10"]
        teshis_ids["h10_" + mod] = B.kayit("G4R", "top10_gecmis_ogesi_ort", mod, o, tor, "model_ozet.%s.h10" % mod, bolum="valid", protokol="full",
                                           std=sd, n=3, aciklama=ACKH + "; mekanik avantaj hipotezi (h10) desteklenmedi (h04-teshis.md §2c)",
                                           degisiklik=DEGH + ": yeni kayıt")["id"]
    for kv, x in to["kovalar"].items():
        B.kayit("G4R", "fark_ndcg@10_G_eksi_S_full_kova", "GRU4Rec − SASRec L50, geçmiş kovası %s" % kv, x["G_eksi_S_full"], tor, "kovalar.%s" % kv,
                bolum="valid", protokol="full", kova=kv, n_kullanici=x["n"], G_full=x["G_full"], S_full=x["S_full"], G_eksi_S_maskeli=x["G_eksi_S_mask"],
                aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")
    for run, x in to["ogrenme_egrisi"].items():
        B.kayit("G4R", "ogrenme_egrisi_en_iyi_eksi_son10", run, x["en_iyi_eksi_son10_ort"], tor, "ogrenme_egrisi.%s" % run, bolum="valid",
                toplam_epoch=x["toplam_epoch"], en_iyi_epoch=x["en_iyi_epoch"], en_iyi=x["en_iyi"], son10_ort=x["son10_ort"],
                ardisik_fark_sd=x["ardisik_fark_sd"], aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")
    # sızıntı + config + kimlik (run başına özet)
    giris, k2g, kim = 0, 0, 0
    for s in SEED:
        oz = B.jload(os.path.join(D, "varyantlar", "H04_teshis", "cikti", "ozet_H04_gru4rec_tam_s%s.json" % s))
        k2 = B.jload(os.path.join(D, "varyantlar", "H04_teshis", "cikti", "k2_tam_s%s.json" % s))
        giris += oz["girdi_yolu"]["hedef_girdide_n"] + oz["girdi_yolu"]["hedef_gecmiste_n"]
        k2g += int(k2["karar"] == "GEÇTİ" and k2["izin_disi_fark"] == [] and k2["config_dict_farki"] == {})
        kim += int(all(v["ayni_4"] for v in oz["kimlik"]["resmi_metrik"].values()))
        B.denetle(_y(oz["maskeli"]["ndcg_full"], tam[s][1]["metrics"]["val_ndcg@10_kullanici_ort"], 5e-7), "H04 teşhis full != .done kullanıcı-ort s%s" % s)
    B.kayit("G4R", "hedef_girdide_veya_gecmiste_n", "H04 teşhis girdi yolu (3 seed × 6,040 valid hedefi)", giris,
            ["DWS/varyantlar/H04_teshis/cikti/ozet_H04_gru4rec_tam_s%s.json" % s for s in SEED] + [tp],
            "girdi_yolu.hedef_girdide_n + hedef_gecmiste_n (toplam)", bolum="valid", n=3,
            sizinti_valid_done=[tam[s][1]["metrics"]["sizinti_valid"] for s in SEED], aciklama=ACKH + "; sızıntı 0", degisiklik=DEGH + ": yeni kayıt")
    B.kayit("G4R", "config_k2_gecen_seed", "H04 K2 config farkı (GRU4Rec ↔ SASRec L50; config_dict farkı yok, izin dışı final_config farkı yok)", k2g,
            ["DWS/varyantlar/H04_teshis/cikti/k2_tam_s%s.json" % s for s in SEED], "karar == GEÇTİ, izin_disi_fark == [], config_dict_farki == {}",
            bolum="valid", n=3, aciklama=ACKH + "; final_config farkı yalnız model anahtarları (GRU4Rec.yaml / SASRec.yaml)", degisiklik=DEGH + ": yeni kayıt")
    B.kayit("G4R", "kimlik_gecen_seed", "H04 valid kimliği (Colab ↔ yerel CPU, 5 metrik 4 hanede)", kim,
            ["DWS/varyantlar/H04_teshis/cikti/ozet_H04_gru4rec_tam_s%s.json" % s for s in SEED], "kimlik.resmi_metrik.*.ayni_4", bolum="valid", n=3,
            aciklama=ACKH + "; sıra farkları ±1, hepsi top-10 dışında (GPU↔CPU float32)", degisiklik=DEGH + ": yeni kayıt")
    B.denetle(giris == 0 and k2g == 3 and kim == 3, "H04 teşhis özeti beklenmedik (sızıntı %d, K2 %d, kimlik %d)" % (giris, k2g, kim))
    B.kayit("G4R", "test_acilisi", "H04 (GRU4Rec) test kümesi", 0, [kp, tp], "Sonuç: 'Test: açılmadı'; DWS/runs'ta H04*-test* koşumu yok",
            bolum="test", aciklama=ACKH + "; KIRMIZI üst uç: 'çözülene kadar test açılmaz'; KK-6 kartı KIRMIZI kapattı", degisiklik=DEGH + ": yeni kayıt")
    B.denetle(not any(x.startswith("H04") and "-test" in x for x in os.listdir(os.path.join(D, "runs"))), "H04 test koşumu bulundu")
    # betimsel merdiven (H04_betimsel.json + csv + .done)
    bj = B.jload(os.path.join(D, "sonuclar", "H04_betimsel.json"))
    bc = os.path.join(D, "sonuclar", "H04_betimsel.csv")
    bet = kosumlar(B, "H04_betimsel_s%s", "H04_betimsel", "H04")
    B.denetle(bj["eksik_seed"] == [], "H04 betimsel eksik seed")
    KOLK = {"GRU4Rec": "G", "SASRec_L50": "L50"}
    for s in SEED:
        run, d, cf = bet[s]
        m = d["metrics"]
        B.denetle(m["betimsel_kimlik_gecti"] == 1 and m["betimsel_K9_negatif_ayni"] == 1 and m["duman_n"] == 0, "H04 betimsel kimlik %s" % run)
        B.denetle(not any(k.startswith(("val_", "test_")) for k in m), "%s val_/test_ anahtarı taşıyor" % run)
        for met in ["ndcg@10", "hit@10"]:
            for kol, kk in KOLK.items():
                for p in ["full", "maskeli", "pop100", "uni100", "kang"]:
                    B.denetle(_y(m["betimsel_%s_%s_%s" % (kk, p, met)], bj["deger"][met][kol][p]["seed"][s], 1e-12), "H04 betimsel .done != json %s %s %s %s" % (s, kol, p, met))
        for p in ["full", "maskeli", "pop100", "uni100", "kang"]:
            B.denetle(_y(m["betimsel_G-S_%s_ndcg@10" % p], bj["fark_G-S"]["ndcg@10"][p]["seed"][s], 1e-12), "H04 betimsel G−S .done %s %s" % (s, p))
        # betimsel GRU4Rec full == tam .done (4 hane / kullanıcı-ort 6 hane)
        B.denetle(round(bj["deger"]["ndcg@10"]["GRU4Rec"]["full"]["seed"][s], 4) == tam[s][1]["metrics"]["val_ndcg@10"]
                  and _y(bj["deger"]["ndcg@10"]["GRU4Rec"]["full"]["seed"][s], tam[s][1]["metrics"]["val_ndcg@10_kullanici_ort"], 5e-7), "H04 betimsel full != tam .done s%s" % s)
    # SASRec L50 betimsel == ana merdivendeki L50 (A100) doğrulama değerleri (4 hane)
    for p in ["full", "maskeli", "pop100", "uni100"]:
        for met in ["ndcg@10", "hit@10"]:
            mr = [r for r in B.KAYITLAR if r["id"].startswith("MRD-") and r["metrik"] == met and r["yontem"] == "L50 (A100)" and r["bolum"] == "valid" and r["protokol"] == p]
            B.denetle(len(mr) == 1, "MRD L50 %s %s bulunamadı" % (p, met))
            if mr:
                for s in SEED:
                    B.denetle(abs(round(bj["deger"][met]["SASRec_L50"][p]["seed"][s], 4) - mr[0]["seed_degerleri"][s]) <= 1e-4 + 1e-9,
                              "H04 betimsel SASRec L50 != MRD L50 %s %s s%s" % (p, met, s))
    bid = {}
    for i, row in _satirlar(bc):
        olcu, met, kol, p = row["olcu"], row["metrik"], row["kol"], row["protokol"]
        kaynak = {"deger": bj["deger"], "oran": bj["oran"], "fark_G-S": bj["fark_G-S"], "oran_fark_G-S": bj["oran_fark_G-S"]}[olcu][met]
        x = kaynak[p] if olcu in ("fark_G-S", "oran_fark_G-S") else kaynak[kol][p]
        sv = [float(row["s" + s]) for s in SEED]
        B.denetle(all(_y(a, x["seed"][s], 1.5e-6) for a, s in zip(sv, SEED)) and _y(row["ort"], x["ort"], 1.5e-6) and _y(row["sd"], x["sd"], 1.5e-6),
                  "H04 betimsel CSV != json satır %d" % i)
        ga = None
        if row["ga95_alt"]:
            ga = [float(row["ga95_alt"]), float(row["ga95_ust"])]
            B.denetle(_y(ga[0], x["kullanici_GA95"][0], 1.5e-6) and _y(ga[1], x["kullanici_GA95"][1], 1.5e-6), "H04 betimsel GA CSV != json satır %d" % i)
        ad = {"GRU4Rec": "GRU4Rec (RecBole varsayılan)", "SASRec_L50": "SASRec L50 (A100)", "G-S": "GRU4Rec − SASRec L50"}[kol]
        r = B.kayit("G4R", "betimsel_%s_%s" % (olcu, met), ad, x["ort"], B.rel(bc), "satır %d (olcu=%s, metrik=%s, kol=%s, protokol=%s)" % (i, olcu, met, kol, p),
                    bolum="valid", protokol=p, olcu=olcu, kol=kol, std=x["sd"], n=3, seed_degerleri=dict(zip(SEED, sv)), ga95=ga,
                    aciklama=ACKH + "; " + ("seed sd nominal seed eşlemesi (G_s − S_s); GA kullanıcı düzeyi, seed varyansı hariç" if olcu.startswith("fark") else
                                           "pop100/uni100 ana çekiliş (negatif seed = model seed, iki kol aynı negatifler); Kang 5 çekiliş ort."),
                    degisiklik=DEGH + ": yeni kayıt")
        bid[(olcu, met, kol, p)] = r["id"]
    B.denetle(len(bid) == 54, "H04 betimsel satır sayısı 54 değil (%d)" % len(bid))
    B.denetle(all(bj["saglama"]["maskeli_le_full_ihlal"][s][k] == 0 for s in SEED for k in ("G", "L50"))
              and all(bj["saglama"][t][s][k] for t in ("pop100_lt_uni100", "kang_gt_uni100") for s in SEED for k in ("GRU4Rec", "SASRec_L50")), "H04 betimsel sağlama")
    SON["h04"] = dict(valid=gid, kapi=kapi, teshis=teshis_ids, betimsel={"|".join(k): v for k, v in bid.items()})


# ================================================================== deney kaydı (KAY-046+)
def kay(B):
    D = B.DWS
    runs = sorted(x for x in os.listdir(os.path.join(D, "runs")) if os.path.isdir(os.path.join(D, "runs", x)))
    yeni = [x for x in runs if x.startswith(B.SONRA_ONEK)]
    onceki = [r for r in B.KAYITLAR if r["metrik"] == "kosum_sayisi_toplam_hakem_dahil"]
    B.denetle(len(onceki) == 1 and onceki[0]["deger"] + len(yeni) == len(runs), "KAY: 2026-10-14 kesiti + yeni != güncel run sayısı")
    gruplar = [
        ("Sınırlılık kontrolleri A1–A3 (makale sonrası; 9 çıkarım, yerel CPU)", [x for x in yeni if x.startswith("SINIR_")]),
        ("H04 duman (aşama 1, yerel CPU; GRU4Rec + SASRec ref)", [x for x in yeni if x.startswith(("H04_gru4rec_duman", "H04ref_SASRec_duman"))]),
        ("H04 ön-uçuş + tam eğitim (Colab A100-40GB; KIRMIZI kart)", [x for x in yeni if x.startswith(("H04_gru4rec_onucus", "H04_gru4rec_tam", "H04ref_SASRec_onucus"))]),
        ("H04 betimsel merdiven (yerel CPU; KIRMIZI kart, betimsel)", [x for x in yeni if x.startswith("H04_betimsel")]),
    ]
    B.denetle(sum(len(l) for _, l in gruplar) == len(yeni), "KAY: yeni koşumların hepsi bir gruba girmedi")
    gid = {}
    for ad, lst in gruplar:
        ds = [B.done(x)[1] for x in lst]
        r = B.kayit("KAY", "kosum_sayisi", ad, len(lst), "DWS/runs/*/.done", "dizin taraması (%s…)" % ", ".join(lst[:3]),
                    rc0=sum(1 for d in ds if d.get("rc") == 0), toplam_done_sure_sn=round(sum(d.get("sure_sn") or 0 for d in ds), 1),
                    cihazlar=sorted(set((d["metrics"].get("cihaz") or "?").split(" —")[0] for d in ds)), kosumlar=lst,
                    aciklama=(ACK + "; A2 test sonrası (yeni test çağrısı yok)" if ad.startswith("Sınır") else ACKH),
                    degisiklik=DEGH + ": yeni kayıt")
        gid[ad] = r["id"]
    colab = [x for x in yeni if x.startswith(("H04_gru4rec_onucus", "H04_gru4rec_tam", "H04ref_SASRec_onucus"))]
    gsn = sum(B.done(x)[1]["sure_sn"] for x in colab)
    g = B.kayit("KAY", "gpu_saat_H04", "H04 (Colab A100-40GB; ön-uçuş + tam, kümülatif)", 0.941, "DWS/sonuclar/h04-teshis.md",
                "§0 'Bütçe (K7)': 'H04 kümülatif A100 süresi 0.941 sa (≤ 8.0)'", birim="sa", butce=8.0,
                done_sure_toplam_sn=round(gsn, 1), done_sure_toplam_sa=round(gsn / 3600, 3),
                not_="Damga sürelerinin toplamı (%s sa) çapraz bilgi; resmî değer kart bütçe kaydı" % round(gsn / 3600, 3),
                aciklama=ACKH, degisiklik=DEGH + ": yeni kayıt")
    t = B.kayit("KAY", "kosum_sayisi_toplam_sinir_h04_dahil", "DWS/runs (2026-10-15 taraması; A1–A3 + H04 dahil)", len(runs), "DWS/runs/",
                "dizin taraması (BILDIRIM.log/README.md hariç)", rc0=sum(1 for x in runs if B.done(x)[1].get("rc") == 0),
                kesit_2026_10_14=onceki[0]["deger"], sinir=len([x for x in yeni if x.startswith("SINIR_")]),
                h04=len([x for x in yeni if x.startswith(("H04_", "H04ref_"))]),
                kesik_dizin_guncel=len([x for x in os.listdir(os.path.join(D, "runs_kesik")) if os.path.isdir(os.path.join(D, "runs_kesik", x))]),
                kesik_dizin_sinir_h04=len([x for x in os.listdir(os.path.join(D, "runs_kesik")) if x.startswith(B.SONRA_ONEK)]),
                aciklama="Güncel damgalı koşum toplamı: 2026-10-14 kesiti (%s) + %s" % (onceki[0]["id"], " + ".join(gid.values())),
                degisiklik=DEGH + ": yeni kayıt")
    for r in onceki:
        r["uyari"] = "2026-10-14 kesiti (A1–A3 ve H04 hariç); güncel toplam %s" % t["id"]
        r["degisiklik"] = (r.get("degisiklik", "") + " | " if r.get("degisiklik") else "") + DEGH + ": değer değişmedi; güncel toplam ayrı kayda bağlandı"
    B.denetle(t["deger"] == t["rc0"], "güncel toplamda rc != 0 koşum var")
    B.denetle(t["kesik_dizin_sinir_h04"] == 0, "runs_kesik altında SINIR/H04 dizini var")
    SON["kay"] = dict(gruplar=gid, toplam=t["id"], gpu=g["id"])


def uygula(B):
    onkayit(B)
    a1(B)
    a2(B)
    a3(B)
    h04(B)
    kay(B)
    print("sinir_h04: SNR %d kayıt (%s…%s); G4R %d kayıt (%s…%s); KAY %s" % (
        len(_ids(B, "SNR")), _ids(B, "SNR")[0], _ids(B, "SNR")[-1], len(_ids(B, "G4R")), _ids(B, "G4R")[0], _ids(B, "G4R")[-1],
        ", ".join(list(SON["kay"]["gruplar"].values()) + [SON["kay"]["gpu"], SON["kay"]["toplam"]])))
    json.dump(SON, open(os.path.join(B.MWS, "evidence", "scripts", "_sinir_h04_ozet.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return SON
