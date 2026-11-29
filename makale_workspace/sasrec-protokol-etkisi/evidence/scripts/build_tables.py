#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_tables.py — makale tablolarını YALNIZ evidence/evidence.json'dan üretir (figure-style.md §A4, kalite S8).

Düzen: Springer sn-jnl (tek sütun) → `table` + `\\textwidth` (tabular* + \\extracolsep{\\fill} ya da tabularx).
\\small, caption üstte, booktabs (\\toprule/\\midrule/\\botrule). `Y` sütun tipi preamble'da:
\\newcolumntype{Y}{>{\\centering\\arraybackslash}X}  (bas-editor ekler; önizleme belgesinde de tanımlı).

Pre-attentive kodlama (kural 7): her sütun tanımı metrik yönünü taşır (YON). \\iyi{}/\\kotu{} yalnız
kol FARKI hücrelerine ve yalnız kullanıcı-düzeyi %95 GA sıfırı dışladığında VE seed-eşli p<0.05 olduğunda
(p yuvarlanmamış seed değerlerinden; hakem tur 1 R4/R15), yönden kodla atanır. Yalnız GA'nın sıfırı dışladığı
hücreler renksiz kalır ve nötr $^\\dagger$ alır. Protokoller arası "en iyi" anlamsızdır → merdiven tabloları nötr.
Ön-kayıt durumu (hakem R7) tüm tablolarda tek lejantla işaretlenir: K keşifsel, PH post-hoc, TS test sonrası.
"""
import json
import os

MWS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EV = json.load(open(os.path.join(MWS, "evidence", "evidence.json"), encoding="utf-8"))["kayitlar"]
OUT = os.path.join(MWS, "evidence", "tables")
os.makedirs(OUT, exist_ok=True)

YON = {"ndcg@10": "yuksek", "hit@10": "yuksek", "mrr@10": "yuksek"}   # metrik yönü (S8)
KOL = {"ebeveyn (T4, L=50)": "Ebeveyn (T4)", "L50 (A100)": "L50 (A100)", "L200 (A100)": "L200 (A100)"}
KOL_SIRA = list(KOL)
PROT = {"full": "full", "maskeli": "maskeli", "pop100": "pop100", "uni100": "uni100"}
PROT_SIRA = ["full", "maskeli", "pop100", "uni100"]
FARK = {"L200 − L50": "L200 $-$ L50", "L200 − ebeveyn": "L200 $-$ ebeveyn", "L50 − ebeveyn": "L50 $-$ ebeveyn"}
KULLANILAN = {}


def bul(onek, **f):
    sonuc = [r for r in EV if r["id"].startswith(onek + "-") and all(r.get(k) == v for k, v in f.items())]
    if len(sonuc) != 1:
        raise SystemExit("kayıt bulunamadı/çoklu: %s %s → %d" % (onek, f, len(sonuc)))
    return sonuc[0]


def kullan(tablo, r):
    KULLANILAN.setdefault(tablo, []).append(r["id"])
    return r


def sayi(x, nd=4, isaret=False):
    if x is None:
        return "--"
    while x != 0 and round(x, nd) == 0 and nd < 6:   # hakem R24: '−0.0000' yerine anlamlı ilk basamak
        nd += 1
    s = ("%+." + str(nd) + "f") % x if isaret else ("%." + str(nd) + "f") % x
    return s.replace("-", "$-$").replace("+", "$+$")


def pm(o, s, nd=4):
    return "%s$\\pm$%s" % (sayi(o, nd), sayi(s, nd))


def ga(g, nd=4, isaret=True):
    if not g:
        return "--"
    return "[%s, %s]" % (sayi(g[0], nd, isaret), sayi(g[1], nd, isaret))


ALFA = 0.05
HANCER = "$^{\\dagger}$"
# Ön-kayıt işaretleri (hakem R7) — tüm tablolarda aynı lejant
ON_K, ON_PH, ON_TS = "$^{\\mathrm{K}}$", "$^{\\mathrm{PH}}$", "$^{\\mathrm{TS}}$"
LEJANT_ONKAYIT = ("Ön-kayıt durumu: işaretsiz satırlar ön-kayıtlı; %s keşifsel (ön-kayıtsız ölçüm); %s post-hoc (ön-kayıtsız, "
                  "sonuçlar görüldükten sonra eklenen protokol ya da ayrıştırma); %s test kümesi açıldıktan sonra eklendi." % (ON_K, ON_PH, ON_TS))
LEJANT_RENK = ("%sKullanıcı-düzeyi GA sıfırı dışlıyor, ancak seed-eşli $p\\ge0.05$ ya da $p$ hesaplanmadı: renksiz. GA'lar seed "
               "varyansını içermez; $p$ yuvarlanmamış seed değerlerinden hesaplandı; çoklu karşılaştırma düzeltmesi yapılmadı, "
               "aralıklar ve $p$ değerleri betimseldir." % HANCER)


def renkli(deger_str, delta, g, p=None, yon="yuksek"):
    """Renk yalnız GA sıfırı dışlar VE seed-eşli p<0.05 ise (hakem R4; kural 7: yalnız anlamlı farklar renklenir).
    Yalnız GA dışlıyorsa nötr + hançer; GA kapsıyorsa düz."""
    if not g or g[0] <= 0 <= g[1]:
        return deger_str
    if p is None or p >= ALFA:
        return deger_str + HANCER
    iyi = (delta > 0) if yon == "yuksek" else (delta < 0)
    return ("\\iyi{%s}" if iyi else "\\kotu{%s}") % deger_str


def dipnot(*parcalar):
    return "\\footnotetext{%s}" % " ".join(parcalar)


def yaz(ad, govde):
    p = os.path.join(OUT, ad + ".tex")
    bas = "%% OTOMATİK ÜRETİLDİ — evidence/scripts/build_tables.py; elle düzenleme yapmayın.\n%% Kanıt id'leri: " + \
          ", ".join(sorted(set(KULLANILAN.get(ad, [])))) + "\n"
    with open(p, "w", encoding="utf-8") as f:
        f.write(bas + govde)
    print("yazıldı:", p)


# ------------------------------------------------------------------ Tablo 2: merdiven (NDCG@10)
def tab_merdiven(metrikler, ad, caption, label):
    sutun = []
    for m in metrikler:
        sutun += [(m, "valid"), (m, "test")]
    L = ["\\begin{table}[!htbp]", "\\centering\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{%s}\\label{%s}" % (caption, label),
         "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}%scccc@{}}" % ("ll" if ad == "tab_merdiven" else "l"), "\\toprule"]
    g = "" if ad == "tab_merdiven" else "_"   # HR/MRR tablosunda protokol grup başlığı satırı (genişlik)
    if ad == "tab_merdiven":
        L.append(" & & \\multicolumn{2}{c}{NDCG@10} & \\multicolumn{2}{c}{Oran ($\\times$ full)} \\\\")
        L.append("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}")
    else:
        L.append(" & \\multicolumn{2}{c}{HR@10} & \\multicolumn{2}{c}{MRR@10} \\\\")
        L.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
    L.append("Protokol & Kol & doğrulama & test & doğrulama & test \\\\" if not g else "Protokol / kol & doğrulama & test & doğrulama & test \\\\")
    L.append("\\midrule")
    for pi, prot in enumerate(PROT_SIRA):
        for ki, kol in enumerate(KOL_SIRA):
            hucre = []
            if ad == "tab_merdiven":
                for b in ["valid", "test"]:
                    r = kullan(ad, bul("MRD", metrik="ndcg@10", yontem=kol, bolum=b, protokol=prot))
                    hucre.append(pm(r["deger"], r["std"]))
                for b in ["valid", "test"]:
                    if prot == "full":
                        hucre.append("$\\times$1")
                    else:
                        r = kullan(ad, bul("ORN", metrik="oran_ndcg@10_%s/full" % prot, yontem=kol, bolum=b, protokol=prot))
                        hucre.append("$\\times$%s$\\pm$%s" % (sayi(r["deger"], 2), sayi(r["std"], 2)))
            else:
                for m in metrikler:
                    for b in ["valid", "test"]:
                        r = kullan(ad, bul("MRD", metrik=m, yontem=kol, bolum=b, protokol=prot))
                        hucre.append(pm(r["deger"], r["std"]))
            pe = PROT[prot] + (ON_PH if prot == "maskeli" else "")                       # R7: maskeli post-hoc (karar.md §9.9)
            ke = KOL[kol] + (ON_K if (prot == "uni100" and kol == "ebeveyn (T4, L=50)") else "")   # R7: I-1 retrospektif
            if g:
                if ki == 0:
                    L.append("\\multicolumn{5}{@{}l}{\\textit{%s}} \\\\" % pe)
                L.append("\\quad %s & %s \\\\" % (ke, " & ".join(hucre)))
            else:
                L.append("%s & %s & %s \\\\" % (pe if ki == 0 else "", ke, " & ".join(hucre)))
        if pi < len(PROT_SIRA) - 1:
            L.append("\\midrule")
    ek_dipnot = ""
    if ad == "tab_merdiven":
        # hakem R12 (HKM): özgün Kang & McAuley protokolü basamağı — yalnız doğrulama, ebeveyn; test hücresi '--' (test kilidi açılmadı)
        kg = kullan(ad, bul("HKM", metrik="r12_kang_ndcg@10"))
        ko = kullan(ad, bul("HKM", metrik="r12_oran_kang/full_ndcg@10"))
        kullan(ad, bul("HKM", metrik="onkayitli_okuma", yontem="HAKEM_R12 (Kang basamağı)"))
        L.append("\\midrule")
        L.append("Kang%s & %s & %s & -- & $\\times$%s$\\pm$%s & -- \\\\" % (
            ON_TS, KOL["ebeveyn (T4, L=50)"], pm(kg["deger"], kg["std"]), sayi(ko["deger"], 2), sayi(ko["std"], 2)))
        ek_dipnot = ("Kang: uni100, özgün SASRec değerlendirmesi (eğitim öğeleri negatiflerden dışlanır, hedef dışlanmaz, tekrar sayılır); "
                     "yalnız doğrulamada ölçüldü, her seed beş negatif çekilişin ortalamasıdır.")
    L += ["\\botrule", "\\end{tabular*}", dipnot(*([ek_dipnot] if ek_dipnot else []) + [LEJANT_ONKAYIT]), "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 3: replikasyon
def tab_replikasyon():
    ad = "tab_replikasyon"
    v = kullan(ad, bul("REP", metrik="val_ndcg@10"))
    t = kullan(ad, bul("MRD", metrik="ndcg@10", yontem="ebeveyn (T4, L=50)", bolum="test", protokol="full"))
    fark = kullan(ad, bul("REP", metrik="kayitli_yeniden_fark_mutlak"))
    alt = kullan(ad, bul("REP", metrik="lit_aralik_alt"))
    ust = kullan(ad, bul("REP", metrik="lit_aralik_ust"))
    tol = kullan(ad, bul("REP", metrik="tolerans"))
    duo = kullan(ad, bul("LIT", metrik="ndcg@10_pm_payi"))          # R2: DuoRec ± payı (SASRec değil)
    k3 = kullan(ad, bul("KAY", metrik="k3_test_full_hesaplama"))    # R5: K3'te test_kilitli.json
    for s_ in ["42", "1234", "2020"]:
        if abs(k3["seed_degerleri"][s_] - t["seed_degerleri"][s_]) > 1e-12:
            raise SystemExit("K3 test_kilitli != K5 test (seed %s)" % s_)
    # R5: "ebeveynin testi bir kez açıldı" ifadesi yanlıştı (test K3'te test_kilitli.json olarak da hesaplandı; KAY kaydı)
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Replikasyon kapısı: ebeveyn SASRec (RecBole 1.2.1, T4) seed değerleri ve kapı aralığı. "
         "Kapı yalnız doğrulamayı okur; test değerleri önceki çalışmadan biliniyordu.}\\label{tab:replikasyon}",
         "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccc@{}}", "\\toprule",
         " & doğrulama & test & En iyi / & $|$kayıtlı $-$ \\\\", "Seed & NDCG@10 & NDCG@10$^{a}$ & toplam epoch & yeniden$|$ \\\\", "\\midrule"]
    for s in ["42", "1234", "2020"]:
        e = kullan(ad, bul("REP", metrik="en_iyi_epoch/toplam_epoch", seed=s))
        L.append("%s & %s & %s & %d / %d & %s \\\\" % (s, sayi(v["seed_degerleri"][s]), sayi(t["seed_degerleri"][s]),
                                                      e["deger"], e["toplam_epoch"], sayi(fark["deger"])))
    L.append("\\midrule")
    L.append("Ort.\\ $\\pm$ std & %s & %s & & \\\\" % (pm(v["deger"], v["std"]), pm(t["deger"], t["std"])))
    L.append("\\midrule")
    L.append("Literatür aralığı & \\multicolumn{4}{l}{%s~\\cite{%s} -- %s~\\cite{%s} (test, farklı ön-işleme)} \\\\" % (
        sayi(alt["deger"]), alt["atif"], sayi(ust["deger"]), ust["atif"]))
    L.append("Kabul ($\\pm$%s)$^{b}$ & \\multicolumn{4}{l}{[%s, %s] $\\Rightarrow$ %s} \\\\" % (
        sayi(tol["deger"], 3), sayi(tol["kabul_araligi"][0], 3), sayi(tol["kabul_araligi"][1]), v["karar"]))
    L += ["\\botrule", "\\end{tabular*}",
          dipnot("$^{a}$Ebeveynin full test değeri içe aktarım sırasında yalnız önceki raporla tutarlılık için bir kez daha hesaplandı; "
                 "kapı ve kararlar bu değeri okumadı.",
                 "$^{b}$Tolerans koşumdan önce sabitlendi: Qiu vd.'nin DuoRec modeli için verdiği $\\pm$%s'nin (kaynakta tanımı verilmemiş; "
                 "SASRec satırında yayılım yok) yaklaşık iki katı~\\cite{%s}." % (sayi(duo["deger"]), duo["atif"])),
          "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 4: kol farkları (NDCG@10)
def tab_kol_farklari():
    ad = "tab_kol_farklari"
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Kol farkları (NDCG@10): $\\Delta$, kullanıcı GA (\\%%95), seed-eşli $p$ ($n{=}3$). "
         "\\iyi{Artış}/\\kotu{düşüş} rengi yalnız GA sıfırı dışlar ve $p<0.05$ ise; %s: yalnız GA dışlar.}\\label{tab:kol-farklari}" % HANCER,
         "\\begin{tabularx}{\\textwidth}{@{}l l Y c Y c@{}}", "\\toprule",
         "Protokol & Fark & doğrulama $\\Delta$ [\\%95 GA] & $p_{\\text{doğ}}$ & test $\\Delta$ [\\%95 GA] & $p_{\\text{test}}$ \\\\", "\\midrule"]
    for pi, prot in enumerate(PROT_SIRA):
        for fi, fark in enumerate(FARK):
            hv = kullan(ad, bul("FRK", metrik="fark_ndcg@10", yontem=fark, bolum="valid", protokol=prot))
            ht = kullan(ad, bul("FRK", metrik="fark_ndcg@10", yontem=fark, bolum="test", protokol=prot))
            # valid maskeli/pop100/uni100: ön-kayıtlı raporlamada p yok → '--' ve renk yok (p_seed_esli_t_hakem_sonrasi kullanılmaz)
            cv = renkli(sayi(hv["deger"], 4, True), hv["deger"], hv.get("ga95"), hv.get("p_seed_esli_t"), YON["ndcg@10"]) + "\\newline " + ga(hv.get("ga95"))
            ct = renkli(sayi(ht["deger"], 4, True), ht["deger"], ht.get("ga95"), ht.get("p_seed_esli_t"), YON["ndcg@10"]) + "\\newline " + ga(ht.get("ga95"))
            pv = sayi(hv.get("p_seed_esli_t"), 3)
            pt = sayi(ht.get("p_seed_esli_t"), 3)
            pe = PROT[prot] + (ON_PH if prot == "maskeli" else "")
            L.append("%s & %s & %s & %s & %s & %s \\\\" % (pe if fi == 0 else "", FARK[fark], cv, pv, ct, pt))
        if pi < len(PROT_SIRA) - 1:
            L.append("\\midrule")
    L += ["\\botrule", "\\end{tabularx}", dipnot(LEJANT_RENK, LEJANT_ONKAYIT), "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 4b: test HR@10 / MRR@10 farkları
def tab_kol_farklari_test():
    ad = "tab_kol_farklari_test"
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Test HR@10 ve MRR@10 kol farkları ($\\Delta$, kullanıcı GA, seed-eşli $p$). "
         "\\iyi{Artış}/\\kotu{düşüş}: GA sıfırı dışlar ve $p<0.05$; %s: yalnız GA.}\\label{tab:kol-farklari-test}" % HANCER,
         "\\begin{tabularx}{\\textwidth}{@{}l l Y c Y c@{}}", "\\toprule",
         "Protokol & Fark & HR@10 $\\Delta$ [\\%95 GA] & $p$ & MRR@10 $\\Delta$ [\\%95 GA] & $p$ \\\\", "\\midrule"]
    for pi, prot in enumerate(PROT_SIRA):
        for fi, fark in enumerate(FARK):
            h = []
            for m in ["hit@10", "mrr@10"]:
                r = kullan(ad, bul("FRK", metrik="fark_" + m, yontem=fark, bolum="test", protokol=prot))
                h.append(renkli(sayi(r["deger"], 4, True), r["deger"], r["ga95"], r["p_seed_esli_t"], YON[m]) + "\\newline " + ga(r["ga95"]))
                h.append(sayi(r["p_seed_esli_t"], 3))
            pe = PROT[prot] + (ON_PH if prot == "maskeli" else "")
            L.append("%s & %s & %s \\\\" % (pe if fi == 0 else "", FARK[fark], " & ".join(h)))
        if pi < len(PROT_SIRA) - 1:
            L.append("\\midrule")
    L += ["\\botrule", "\\end{tabularx}", dipnot(LEJANT_RENK, LEJANT_ONKAYIT), "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 5: alt grup şişmesi
ALT = [("k_tum", "tum", "Tümü"), ("k_kademe", "a_head", "Hedef: head"), ("k_kademe", "c_tail", "Hedef: tail"),
       ("k_uzunluk3", "a_<=50", "Geçmiş $\\le$50"), ("k_uzunluk3", "c_>200", "Geçmiş $>$200"),
       ("k_bag_f32", "a_bag_yok", "float32 bağı yok"), ("k_bag_f32", "c_3-9", "float32 bağı 3--9"),
       ("k_bosluk", "f_>30gun", "Boşluk $>$30 gün"), ("k_zaman", "e_2002-03", "Valid 2002--03")]


def tab_altgrup():
    ad = "tab_altgrup"
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Seçili alt gruplarda%s ebeveynin doğrulama NDCG@10 değeri (3 seed ort.); parantezde full'e mutlak fark ve oran. "
         "Kova tanımları metinde.}\\label{tab:altgrup}" % ON_K,
         "\\begin{tabularx}{\\textwidth}{@{}l r c Y Y Y@{}}", "\\toprule",
         "Alt grup & $n$ & full & maskeli full%s & pop100 & uni100 \\\\" % ON_PH, "\\midrule"]
    for eksen, kova, et in ALT:
        f = kullan(ad, bul("KRL", metrik="ndcg@10", yontem="full_maskesiz", eksen=eksen, kova=kova))
        h = [sayi(f["deger"])]
        for kol, kars in [("full_maskeli", "full_maskeli - full_maskesiz"), ("pop100", "pop100 - full_maskesiz"), ("uni100", "uni100 - full_maskesiz")]:
            k = kullan(ad, bul("KRL", metrik="ndcg@10", yontem=kol, eksen=eksen, kova=kova))
            o = kullan(ad, bul("AFK", metrik="fark_ndcg@10", yontem=kars, eksen=eksen, kova=kova))
            # R9(iii): oranın yanında mutlak fark (AFK deger = kullanıcı-eşli fark, 3 seed ort.)
            h.append("%s ($\\Delta$%s, $\\times$%s)" % (sayi(k["deger"]), sayi(o["deger"], 3, True), sayi(o["oran"], 2)))
        L.append("%s & %s & %s \\\\" % (et, "{:,}".format(f["n_kullanici"]), " & ".join(h)))
        if eksen == "k_tum":
            L.append("\\midrule")
    # 2026-10-15 A2 (makale sonrası sınırlılık kontrolü; test sonrası, keşifsel): test sütunu yerine dipnot
    t1 = kullan(ad, bul("SNR", metrik="a2_t1_sisme_sirasi_korunan", bolum="test", kol="ebeveyn"))
    t2 = kullan(ad, bul("SNR", metrik="a2_t2_zayiflik_sirasi", bolum="test"))
    t3 = kullan(ad, bul("SNR", metrik="a2_t3_isaret_uyumu"))
    a2 = ("Test kümesinde%s (sınırlılık kontrolü, keşifsel) ebeveynin şişme sırası (uni100 ve pop100 oranı; hedef kademesi ve geçmiş ekseni) "
          "%d/%d, tam sıralamadaki zayıflık sırası %d/%d korunur; doğrulamada GA'sı sıfırı dışlayan %d kol farkı hücresinin %d'si testte aynı işaretlidir." % (
              ON_TS, t1["deger"], t1["n_sira"], t2["deger"], t2["n_sira"], t3["valid_GA_sifiri_disliyor"], t3["bunlardan_testte_isaret_ayni"]))
    L += ["\\botrule", "\\end{tabularx}", dipnot(a2, LEJANT_ONKAYIT), "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 6: H02 (valid + test, iki ortalama birimi)
def tab_h02():
    ad = "tab_h02"
    H = lambda **f: kullan(ad, bul("H02", **f))
    M = lambda **f: kullan(ad, bul("MRD", **f))
    # valid (full) — H02-001…012 ; test (full, ikinci açılış) — H02-017… ve sonrası
    v = dict(p2=H(metrik="val_ndcg@10_ornek_ort", bolum="valid", protokol="full"),
             p2k=H(metrik="val_ndcg@10_kullanici_ort", bolum="valid", protokol="full"),
             p1=H(metrik="val_ndcg@10", bolum="valid", protokol="full"),
             d1=H(metrik="fark_ndcg@10_ornek_ort", bolum="valid", protokol="full"),
             d2=H(metrik="fark_ndcg@10_kullanici_ort", bolum="valid", protokol="full"),
             ag=H(metrik="ayristirma_agirlik_ornek_vs_kullanici", bolum="valid", protokol="full"),
             sb=H(metrik="ayristirma_bolme_sabit_populasyon", bolum="valid", protokol="full"),
             po=H(metrik="ayristirma_populasyon", bolum="valid", protokol="full"),
             pa=H(metrik="val_ndcg@10_P1_1135_kullanici", bolum="valid", protokol="full"),
             pd=H(metrik="val_ndcg@10_P1_diger_4905_kullanici", bolum="valid", protokol="full"),
             kit=H(metrik="en_aktif_yuzde10_kullanici_ornek_payi", bolum="valid", protokol="full"),
             tsb=H(metrik="ayristirma_ters_bolme_sabit_populasyon_ornek_agirlikli", bolum="valid", protokol="full"),
             tag=H(metrik="ayristirma_ters_agirlik_P1", bolum="valid", protokol="full"))
    t = dict(p2=H(metrik="test_ndcg@10_ornek_ort", bolum="test", protokol="full"),
             p2k=H(metrik="test_ndcg@10_kullanici_ort", bolum="test", protokol="full"),
             p1=M(metrik="ndcg@10", yontem="ebeveyn (T4, L=50)", bolum="test", protokol="full"),
             p1ga=H(metrik="test_ndcg@10_P1_kullanici_GA", bolum="test", protokol="full"),
             d1=H(metrik="fark_ndcg@10_ornek_ort", bolum="test", protokol="full"),
             d2=H(metrik="fark_ndcg@10_kullanici_ort", bolum="test", protokol="full"),
             ag=H(metrik="ayristirma_agirlik_ornek_vs_kullanici", bolum="test", protokol="full"),
             sb=H(metrik="ayristirma_bolme_sabit_populasyon", bolum="test", protokol="full"),
             po=H(metrik="ayristirma_populasyon", bolum="test", protokol="full"),
             pa=H(metrik="test_ndcg@10_P1_P2_kullanicilari", bolum="test", protokol="full"),
             pd=H(metrik="test_ndcg@10_P1_diger_kullanicilar", bolum="test", protokol="full"),
             n=H(metrik="test_n_kullanici", bolum="test"),
             tv=H(metrik="test_bolu_valid_ndcg@10", yontem="P2 örnek-ort", protokol="full"),
             tv1=H(metrik="test_bolu_valid_ndcg@10", yontem="P1 LOO (ebeveyn)", protokol="full"),
             tsb=H(metrik="ayristirma_ters_bolme_sabit_populasyon_ornek_agirlikli", bolum="test", protokol="full"),
             tag=H(metrik="ayristirma_ters_agirlik_P1", bolum="test", protokol="full"))
    hc = lambda r, isaret=False, g=None: "%s\\newline %s" % (sayi(r["deger"], 4, isaret), ga(g if g is not None else r.get("ga95"), 4, isaret))
    tek = lambda r, isaret=True: sayi(r["deger"], 4, isaret)
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{H02, full NDCG@10: P1 (LOO) ve P2 (global zamansal 8:1:1), iki ortalama biriminde; doğrulama ve test "
         "(ikinci açılış). Köşeli: \\%95 GA.}\\label{tab:h02}",
         "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X >{\\centering\\arraybackslash}p{3.4cm} >{\\centering\\arraybackslash}p{3.4cm}@{}}",
         "\\toprule", "Satır & Doğrulama & Test (ikinci açılış) \\\\", "\\midrule",
         "P2 değerlendirme kitlesi: kullanıcı / örnek & {:,} / {:,} & {:,} / {:,} \\\\".format(
             v["kit"]["P2_valid_kullanici"], v["kit"]["P2_valid_ornek"], t["n"]["deger"], t["n"]["n_ornek"]),
         "P1 LOO, kullanıcı-ort.\\ (6,040) & %s & %s \\\\" % (hc(v["p1"]), hc(t["p1"], g=t["p1ga"]["ga95"])),
         "P2, örnek-ort. & %s & %s \\\\" % (hc(v["p2"]), hc(t["p2"])),
         "P2, kullanıcı-ort. & %s & %s \\\\" % (hc(v["p2k"]), hc(t["p2k"])),
         "\\midrule",
         "$\\Delta$ P2 $-$ P1, örnek-ort. & %s & %s \\\\" % (hc(v["d1"], True), hc(t["d1"], True)),
         "$\\Delta$ P2 $-$ P1, kullanıcı-ort. & %s & %s \\\\" % (hc(v["d2"], True), hc(t["d2"], True)),
         "\\midrule",
         "\\multicolumn{3}{@{}l}{\\textit{Ayrıştırma%s, sıra 1: önce ağırlık (P2), sonra bölme}} \\\\" % ON_PH,
         "\\quad Bileşen: ağırlık (örnek $\\to$ kullanıcı) & %s & %s \\\\" % (tek(v["ag"]), tek(t["ag"])),
         "\\quad Bileşen: bölme, sabit popülasyon & %s & %s \\\\" % (hc(v["sb"], True), hc(t["sb"], True)),
         "\\multicolumn{3}{@{}l}{\\textit{Ayrıştırma%s, sıra 2: önce bölme (örnek ağırlıklı), sonra ağırlık (P1)}} \\\\" % ON_PH,
         "\\quad Bileşen: bölme, sabit popülasyon & %s & %s \\\\" % (hc(v["tsb"], True), hc(t["tsb"], True)),
         "\\quad Bileşen: ağırlık (örnek $\\to$ kullanıcı) & %s & %s \\\\" % (tek(v["tag"]), tek(t["tag"])),
         "Bileşen: popülasyon (P2 kitlesi vs 6,040; iki sırada aynı) & %s & %s \\\\" % (tek(v["po"]), tek(t["po"])),
         "P1 değeri: P2 kitlesi / diğer kullanıcılar & %s / %s & %s / %s \\\\" % (tek(v["pa"], False), tek(v["pd"], False), tek(t["pa"], False), tek(t["pd"], False)),
         "Test/doğrulama oranı: P2 örnek-ort.\\ / P1 & -- & %s / %s \\\\" % (sayi(t["tv"]["deger"], 3), sayi(t["tv1"]["deger"], 3)),
         "\\botrule", "\\end{tabularx}",
         dipnot("Bileşen tanımları ve iki uygulama sırası Yöntem bölümündedir; sabit-popülasyon GA'ları aynı kullanıcılar üzerinde "
                "eşli bootstrap, $\\Delta$ GA'ları bağımsız bootstrap. " + LEJANT_ONKAYIT),
         "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 6b: H02 dört protokol (valid + test)
def tab_h02_protokol():
    ad = "tab_h02_protokol"
    H = lambda **f: kullan(ad, bul("H02", **f))
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{H02, NDCG@10, dört protokol: P2 örnek / kullanıcı ortalaması, P2$-$P1 farkları ve örnek-ortalama farkının "
         "bileşenleri; doğrulama ve test (ikinci açılış). Köşeli: \\%95 GA.}\\label{tab:h02-protokol}",
         "\\begin{tabularx}{\\textwidth}{@{}l >{\\centering\\arraybackslash}p{1.45cm} Y Y c Y c@{}}", "\\toprule",
         " & & & & \\multicolumn{3}{c}{Bileşenler%s (sıra 1)} \\\\" % ON_PH, "\\cmidrule(l){5-7}",
         "Protokol & P2 örnek\\newline / kull. & $\\Delta$ örnek-ort. & $\\Delta$ kullanıcı-ort. & Ağırlık & Sabit popülasyon & Popülasyon \\\\"]
    for faz, onek, baslik in [("valid", "val", "Doğrulama"), ("test", "test", "Test (ikinci açılış)")]:
        L += ["\\midrule", "\\multicolumn{7}{@{}l}{\\textit{%s}} \\\\" % baslik]
        for prot in PROT_SIRA:
            p2 = H(metrik="%s_ndcg@10_ornek_ort" % onek if not (faz == "test") else "test_ndcg@10_ornek_ort", bolum=faz, protokol=prot)
            p2k = H(metrik="%s_ndcg@10_kullanici_ort" % onek, bolum=faz, protokol=prot)
            d1 = H(metrik="fark_ndcg@10_ornek_ort", bolum=faz, protokol=prot)
            d2 = H(metrik="fark_ndcg@10_kullanici_ort", bolum=faz, protokol=prot)
            ag = H(metrik="ayristirma_agirlik_ornek_vs_kullanici", bolum=faz, protokol=prot)
            sb = H(metrik="ayristirma_bolme_sabit_populasyon", bolum=faz, protokol=prot)
            po = H(metrik="ayristirma_populasyon", bolum=faz, protokol=prot)
            L.append("%s & %s /\\newline %s & %s\\newline %s & %s\\newline %s & %s & %s\\newline %s & %s \\\\" % (
                PROT[prot] + {"maskeli": ON_PH, "pop100": ON_K, "uni100": ON_K}.get(prot, ""), sayi(p2["deger"]), sayi(p2k["deger"]),
                sayi(d1["deger"], 4, True), ga(d1["ga95"]), sayi(d2["deger"], 4, True), ga(d2["ga95"]),
                sayi(ag["deger"], 4, True), sayi(sb["deger"], 4, True), ga(sb["ga95"]), sayi(po["deger"], 4, True)))
            for k_ in ["ayristirma_ters_bolme_sabit_populasyon_ornek_agirlikli", "ayristirma_ters_agirlik_P1"]:
                H(metrik=k_, bolum=faz, protokol=prot)      # kanıt izi: ters sıra kayıtları dipnotta anılır
    L += ["\\botrule", "\\end{tabularx}",
          dipnot("Bileşenler sıra 1'e göredir (önce ağırlık, sonra bölme); iki sıranın karşılaştırması full için Tablo~\\ref{tab:h02}'dedir. "
                 "H02 kartı yalnız full protokolü ön-kayıtlıyordu. " + LEJANT_ONKAYIT),
          "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 6c: D-2 teşhisi (test sonrası, valid)
def tab_d2():
    ad = "tab_d2"
    D = lambda **f: kullan(ad, bul("D2T", **f))
    KOVA = [("gecmis_le50", "$\\le$50"), ("gecmis_51_200", "51--200"), ("gecmis_gt200", "$>$200"), ("gecmis_gt50", "$>$50 havuzu"), ("tumu", "Tümü")]
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Dizi uzunluğu teşhisi%s (doğrulama NDCG@10): U kesiksiz L200, T son 50 öğeye kırpık L200, B L50. "
         "Renk yalnız GA sıfırı dışlar ve $p<0.05$ ise; %s: yalnız GA.}\\label{tab:d2}" % (ON_TS, HANCER),
         "\\begin{tabularx}{\\textwidth}{@{}l c c c Y Y Y@{}}", "\\toprule",
         "Kova ($n$) & U & T & B & T $-$ U & T $-$ B & U $-$ B \\\\", "\\midrule"]
    for k, et in KOVA:
        u = D(metrik="ndcg@10", kova=k, yontem="U: L200 kesiksiz")
        t = D(metrik="ndcg@10", kova=k, yontem="T: L200, girdi son 50 öğeye kırpık (genişlik 200)")
        b = D(metrik="ndcg@10", kova=k, yontem="B: L50 (A100)")
        fh = []
        for y in ["T − U", "T − B", "U − B"]:
            r = D(metrik="fark_ndcg@10", kova=k, yontem=y)
            if r["deger"] == 0 and r["ga95"] == [0.0, 0.0]:   # kırpma işlemsiz: bit düzeyinde özdeş → nötr, işaretsiz
                fh.append("0\\newline [0, 0]")
            else:
                fh.append(renkli(sayi(r["deger"], 4, True), r["deger"], r["ga95"], r.get("p_seed_esli_t"), YON["ndcg@10"]) + "\\newline " + ga(r["ga95"]))
        if k == "gecmis_gt50":
            L.append("\\midrule")
        L.append("%s (%s) & %s & %s & %s & %s \\\\" % (et, "{:,}".format(u["n_kullanici"]), sayi(u["deger"]), sayi(t["deger"]), sayi(b["deger"]), " & ".join(fh)))
    # R24: teşhis betiğinin bootstrap'ı FRK'den ayrıdır → aynı nicelikte son basamak farkı beyan edilir
    r0 = D(metrik="fark_ndcg@10", kova="tumu", yontem="U − B")
    L += ["\\botrule", "\\end{tabularx}",
          dipnot("Köşeli: \\%%95 GA; teşhis betiğinin kendi bootstrap'ı (%s), bu yüzden aynı nicelikler Tablo~\\ref{tab:kol-farklari} ile "
                 "son basamakta ayrılabilir. $p$: seed-eşli, yuvarlanmamış kullanıcı sıralarından. Kırpmanın değiştirmediği $\\le$50 kovasında "
                 "T $-$ U üç seed'de bit düzeyinde sıfırdır (nötr)." % r0["yontem_ga"].split("bootstrap ")[-1].split(";")[0].replace("rng", "rng"),
                 LEJANT_RENK, LEJANT_ONKAYIT),
          "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 7: float32
def tab_float32():
    ad = "tab_float32"
    r = {k: kullan(ad, bul("F32", metrik=k)) for k in [
        "float32_yuvarlanan_zaman_damgasi_orani", "float32_maks_sapma_sn", "benzersiz_zaman_ham_saniye", "benzersiz_zaman_float32",
        "kullanici_ici_ardisik_cift_ayni_saniye_orani", "kullanici_ici_ardisik_cift_ayni_float32_orani",
        "float32_bag_ici_ham_saniye_azalan_orani", "ham_saniye_LOO_valid_hedefi_farkli_kullanici",
        "ham_saniye_LOO_test_hedefi_farkli_kullanici", "P2_valid_test_siniri_yanlis_taraf_valid_hedefi"]}
    yz = lambda x, nd=1: "\\%" + ("%." + str(nd) + "f") % (100 * x)
    satir = [
        ("Yuvarlanan zaman damgası (maks.\\ sapma)", "%s (%d sn)" % (yz(r["float32_yuvarlanan_zaman_damgasi_orani"]["deger"]), r["float32_maks_sapma_sn"]["deger"])),
        ("Benzersiz zaman: ham saniye $\\to$ float32", "{:,} $\\to$ {:,}".format(r["benzersiz_zaman_ham_saniye"]["deger"], r["benzersiz_zaman_float32"]["deger"])),
        ("Kullanıcı-içi ardışık çiftte eşit zaman: saniye / float32", "%s / %s" % (yz(r["kullanici_ici_ardisik_cift_ayni_saniye_orani"]["deger"], 2),
                                                                                 yz(r["kullanici_ici_ardisik_cift_ayni_float32_orani"]["deger"], 2))),
        ("float32 bağı içinde ham saniyesi azalan çift", yz(r["float32_bag_ici_ham_saniye_azalan_orani"]["deger"])),
        ("Ham saniyeyle doğrulama hedefi farklı olacak kullanıcı", "{:,} / 6,040 ({})".format(r["ham_saniye_LOO_valid_hedefi_farkli_kullanici"]["deger"],
                                                                                         yz(r["ham_saniye_LOO_valid_hedefi_farkli_kullanici"]["deger"] / 6040.0))),
        ("Ham saniyeyle test hedefi farklı olacak kullanıcı", "{:,} / 6,040 ({})".format(r["ham_saniye_LOO_test_hedefi_farkli_kullanici"]["deger"],
                                                                                        yz(r["ham_saniye_LOO_test_hedefi_farkli_kullanici"]["deger"] / 6040.0))),
        ("P2 doğrulama/test sınırında yanlış taraftaki doğrulama hedefi", "%d / 99,416" % r["P2_valid_test_siniri_yanlis_taraf_valid_hedefi"]["deger"]),
    ]
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{RecBole 1.2.1'in zaman damgasını float32'ye çevirmesinin ML-1M'de ölçülen sonuçları.}\\label{tab:float32}",
         "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X c@{}}", "\\toprule", "Ölçüm & Değer \\\\", "\\midrule"]
    for a, b in satir:
        L.append("%s & %s \\\\" % (a, b))
    L += ["\\botrule", "\\end{tabularx}", "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 8: deney kaydı
def tab_deney_kaydi():
    ad = "tab_deney_kaydi"

    def grup(ad_):
        return kullan(ad, bul("KAY", metrik="kosum_sayisi", yontem=ad_))

    h02 = [kullan(ad, bul("H02", metrik="egitim", yontem="H02_P2_tam_s%s" % s)) for s in ["42", "1234", "2020"]]
    h03 = [kullan(ad, bul("KAY", metrik="egitim_sure_sn", yontem=r)) for r in
           ["baseline_L50_tam_s42", "baseline_L50_tam_s1234", "baseline_L50_tam_s2020", "H03_len200_tam_s42", "H03_len200_tam_s1234", "H03_len200_tam_s2020"]]
    gh03 = kullan(ad, bul("KAY", metrik="gpu_saat_H03"))
    bh02 = kullan(ad, bul("H02", metrik="butce_gpu_saat"))
    top = kullan(ad, bul("KAY", metrik="gpu_saat_toplam_yaklasik"))
    eb = kullan(ad, bul("KAY", metrik="gpu_saat_ebeveyn_tahmin"))
    k5 = kullan(ad, bul("KAY", metrik="k5_test_toplam_sure_sn"))
    ilk = kullan(ad, bul("KAY", metrik="kosum_sayisi_toplam"))
    kesit13 = kullan(ad, bul("KAY", metrik="kosum_sayisi_toplam_guncel"))
    kesit14 = kullan(ad, bul("KAY", metrik="kosum_sayisi_toplam_hakem_dahil"))   # 2026-10-14 kesiti: hakem ek kontrolleri dahil (118)
    guncel = kullan(ad, bul("KAY", metrik="kosum_sayisi_toplam_sinir_h04_dahil"))   # 2026-10-15: A1–A3 + H04 dahil
    hk = grup("Hakem ek kontrolleri (test sonrası, 12 çıkarım; R9/R11/R12/R14)")
    r13 = kullan(ad, bul("HKM", metrik="r13_kimlik_ve_koken"))
    if kesit14["deger"] != kesit13["deger"] + hk["deger"]:
        raise SystemExit("KAY toplamı tutarsız: %s != %s + %s" % (kesit14["deger"], kesit13["deger"], hk["deger"]))
    sn_ = grup("Sınırlılık kontrolleri A1–A3 (makale sonrası; 9 çıkarım, yerel CPU)")
    hd_ = grup("H04 duman (aşama 1, yerel CPU; GRU4Rec + SASRec ref)")
    he_ = grup("H04 ön-uçuş + tam eğitim (Colab A100-40GB; KIRMIZI kart)")
    hb_ = grup("H04 betimsel merdiven (yerel CPU; KIRMIZI kart, betimsel)")
    gh04 = kullan(ad, bul("KAY", metrik="gpu_saat_H04"))
    h04t = [kullan(ad, r) for r in EV if r["id"].startswith("G4R-") and r["metrik"] == "egitim_sure_sn"]
    if guncel["deger"] != kesit14["deger"] + sn_["deger"] + hd_["deger"] + he_["deger"] + hb_["deger"]:
        raise SystemExit("KAY güncel toplamı tutarsız")
    h2t = grup("H02 test (ikinci açılış)")
    d2 = grup("D2 teşhis (test sonrası, 3 çıkarım)")
    uyku = kullan(ad, bul("KAY", metrik="kosum_sure_sn", yontem="H02_P2-test_uni100_s2020"))
    dv = lambda lst: "%d--%d" % (min(r["devam_sayisi"] for r in lst), max(r["devam_sayisi"] for r in lst))
    sn = lambda x: "{:,}".format(int(round(x)))
    sat = [
        ("İçe aktarım + replikasyon", str(grup("K3 içe aktarım (3)")["rc0"]), "CPU", "%s sn" % sn(grup("K3 içe aktarım (3)")["toplam_done_sure_sn"]), "--"),
        ("H01 değerlendirme modu (aşama 1--3)", str(grup("H01 değerlendirme modu (21 çıkarım)")["rc0"]), "CPU",
         "%s sn" % sn(grup("H01 değerlendirme modu (21 çıkarım)")["toplam_done_sure_sn"]), "--"),
        ("H02 tam eğitim (P2)", str(grup("H02 tam eğitim (3)")["rc0"]), "T4 / T4$\\to$A100-40GB",
         "$\\approx$%s sa (bütçe)" % sayi(bh02["deger"], 2), ", ".join(str(r["devam_sayisi"]) for r in h02)),
        ("H03 tam eğitim (L50 + L200, eşzamanlı)", str(grup("H03 tam eğitim (6, aynı A100'de eşzamanlı)")["rc0"]), "A100-80GB",
         "$\\approx$%s sa (duvar)" % sayi(gh03["deger"], 1), dv(h03)),
        ("Duman / ön-uçuş", str(grup("duman / ön-uçuş")["rc0"]), "CPU / T4 / A100", "%s sn" % sn(grup("duman / ön-uçuş")["toplam_done_sure_sn"]), "--"),
        ("H03 ikincil uni100 + pop100", str(grup("H03 ikincil uni100 (6 çıkarım)")["rc0"] + grup("Faz 1.5 G1 pop100 (6 çıkarım)")["rc0"]), "CPU",
         "%s sn" % sn(grup("H03 ikincil uni100 (6 çıkarım)")["toplam_done_sure_sn"] + grup("Faz 1.5 G1 pop100 (6 çıkarım)")["toplam_done_sure_sn"]), "--"),
        ("Test, ilk açılış", str(grup("K5 test (36 çıkarım)")["rc0"]), "CPU", "{:,} sn".format(k5["deger"]), "--"),
        ("Test, ikinci açılış (yalnız P2)", str(h2t["rc0"]), "CPU", "%s / %s sn/koşum$^{a}$" % (sn(h2t["medyan_sure_full_maskeli_sn"]), sn(h2t["medyan_sure_pop100_uni100_sn"])), "--"),
        ("Dizi uzunluğu teşhisi%s (doğrulama)" % ON_TS, str(d2["rc0"]), "CPU", "%s sn" % sn(d2["toplam_done_sure_sn"]), "--"),
        ("Hakem ek kontrolleri%s (i)--(iii), (v)" % ON_TS, str(hk["rc0"]), "CPU", "%s sn" % sn(hk["toplam_done_sure_sn"]), "--"),
        ("Sınırlılık kontrolleri%s (çekiliş varyansı, alt grup, float32)" % ON_TS, str(sn_["rc0"]), "CPU", "%s sn" % sn(sn_["toplam_done_sure_sn"]), "--"),
        ("İkinci model (GRU4Rec; SASRec ref.)$^{c}$: duman, ön-uçuş, tam", str(hd_["rc0"] + he_["rc0"]), "CPU / A100-40GB",
         "$\\approx$%s sa (A100)" % sayi(gh04["deger"], 2), "%d" % max(r["devam_sayisi"] for r in h04t)),
        ("İkinci model, betimsel merdiven$^{c}$ (doğrulama)", str(hb_["rc0"]), "CPU", "%s sn" % sn(hb_["toplam_done_sure_sn"]), "--"),
    ]
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Deney kaydı: koşum grupları, rc$=$0 koşum sayısı, donanım, süre ve devam sayıları. "
         "H02 $+$ H03 GPU: $\\approx$%s sa / %d sa bütçe; H04: $\\approx$%s sa.}\\label{tab:deney-kaydi}" % (sayi(top["deger"], 1), top["butce"], sayi(gh04["deger"], 2)),
         "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X c c c c@{}}", "\\toprule",
         "Koşum grubu & Koşum & Donanım & Süre & Devam \\\\", "\\midrule",
         "\\multicolumn{5}{@{}l}{\\textit{Damgalı koşumlar (kosum.py)}} \\\\"]
    for s_ in sat:
        L.append(" & ".join(s_) + " \\\\")
    L += ["\\cmidrule{1-2}",
          "Toplam damgalı$^{b}$ & %d & & & \\\\" % guncel["deger"],
          "\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Damgasız, sayıma dahil değil}} \\\\",
          "Ebeveyn eğitimi (önceki çalışma; içe aktarıldı) & 3 & T4 & $\\approx$%s sa (tahmin) & -- \\\\" % eb["deger"].replace("–", "--"),
          "Aynı-saniye analizi, ek kontrol (iv)%s ($%d$ girdi sha256'sıyla) & 1 & CPU & -- & -- \\\\" % (ON_TS, r13["deger"]),
          "\\botrule", "\\end{tabularx}",
          "\\footnotetext{$^{a}$Koşum başına medyan: full ve maskeli / pop100 ve uni100. Bir koşum (uni100, seed 2020) bilgisayar uykusu nedeniyle %s sn sürdü; bu açılışın toplam süresi "
          "hesaplama maliyeti olarak raporlanmaz. $^{b}$İlk test açılışı sonuna kadar %d, hakem ek kontrollerinden önce %d, sınırlılık kontrolleri ve ikinci modelden önce %d; tamamı rc$=$0. "
          "$^{c}$Replikasyon kapısı KIRMIZI; yalnız betimsel, test açılmadı (Ek~\\ref{sec:ek-gru4rec}). %s}" % (
              "{:,}".format(uyku["deger"]), ilk["deger"], kesit13["deger"], kesit14["deger"], LEJANT_ONKAYIT),
          "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 8b: hakem ek kontrolleri (R9, R11, R12, R13, R14; HKM)
def tab_ek_kontroller():
    ad = "tab_ek_kontroller"
    H = lambda **f: kullan(ad, bul("HKM", **f))
    aralik = lambda a, b: "%s--%s" % (sayi(a, 3), sayi(b, 3))
    # (i) R9
    o9 = {p: H(metrik="onkayitli_okuma", yontem="HAKEM_R9 %s (6 birincil kova, NDCG@10)" % p) for p in ["uni100", "pop100"]}
    t9 = {p: H(metrik="r9_toplam_gozlenen_eksi_beklenen", protokol=p) for p in ["uni100", "pop100"]}
    for p in o9:
        for i_ in o9[p]["birincil_kayitlar"]:
            kullan(ad, [r for r in EV if r["id"] == i_][0])
    # (ii) R11
    r11 = {}
    for p in ["uni100", "pop100"]:
        for m in ["ndcg@10", "hit@10"]:
            r11[(p, m)] = (H(metrik="r11_sd_neg_%s" % m, protokol=p), H(metrik="r11_sd_model_ana_%s" % m, protokol=p),
                           H(metrik="r11_oran_sd_neg_sd_model_ana_%s" % m, protokol=p))
        H(metrik="onkayitli_okuma", yontem="HAKEM_R11 %s (negatif çekiliş varyansı)" % p)
    # (iii) R12
    kf = H(metrik="r12_kang_eksi_recbole_uni100_ndcg@10", yontem="ebeveyn (T4, L=50), 3 seed ort.")
    H(metrik="onkayitli_okuma", yontem="HAKEM_R12 (Kang basamağı)")
    # (iv) R13
    d1 = H(metrik="r13_D_ndcg@10", yontem="HAKEM_R13 D = Δ(aynı saniye) − Δ(diğer), L200 − L50 (tüm kullanıcılar)")
    d2 = H(metrik="r13_D_ndcg@10", yontem="HAKEM_R13 D = Δ(aynı saniye) − Δ(diğer), L200 − L50 (geçmiş > 50)")
    H(metrik="onkayitli_okuma", yontem="HAKEM_R13 (aynı-saniye patlama × L200−L50)")
    H(metrik="r13_kimlik_ve_koken")
    # (v) R14
    H(metrik="onkayitli_okuma", yontem="HAKEM_R14 (son-sorgu konumu kaydırma; M-RB sınaması)")
    KOVA_AD = {"gecmis_gt50": "$>$50", "gecmis_51_200": "51--200", "gecmis_gt200": "$>$200"}
    c14 = []
    # Satır adları okura açık (iç kodlar C1–C4/K50@199/V0 yalnız kanıt defterinde): konumlar 0 tabanlı,
    # "kaydırmasız" = L200'ün varsayılan (sağdan dolgulu) girdisi.
    for kod, et in [("C1", "Sorgu 49$\\to$199, son 50 öğe"), ("C2", "Sorgu 50--198$\\to$199, tüm geçmiş"),
                    ("C3", "Kaydırılmış L200 $-$ L50, son 50 öğe"),
                    ("C4", "Kaydırılmış son 50 $-$ kaydırmasız 200"), ("doz", "Doz: sorgu 49$\\to$99, son 50 öğe")]:
        r = H(metrik="r14_fark_ndcg@10", karsilastirma_kodu=kod)
        hucre = renkli(sayi(r["deger"], 4, True), r["deger"], r["ga95"], r["p_seed_esli_t"], YON["ndcg@10"]) + " " + ga(r["ga95"])
        sinif = r["sinif"] + {"C3": "; ağırlık okuması korunur", "C4": " (betimsel)", "doz": " (betimsel)"}.get(kod, "")
        c14.append("\\quad %s; %s (%s) & %s & %s & %s \\\\" % (et, KOVA_AD[r["kova"]], "{:,}".format(r["n_kullanici"]), hucre,
                                                              sayi(r["p_seed_esli_t"], 3), sinif))
    sdh = lambda t: "%s / %s ($\\times$%s)" % (sayi(t[0]["deger"]), sayi(t[1]["deger"]), sayi(t[2]["deger"], 2))
    mp = lambda p: aralik(o9[p]["mekanik_pay_min"], o9[p]["mekanik_pay_max"])
    G = lambda t: "\\multicolumn{4}{@{}l}{\\textit{%s}} \\\\" % t
    kd = pm(kf["deger"], kf["std"]).replace(sayi(kf["deger"]), sayi(kf["deger"], 4, True), 1)
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Hakem sonrası ek kontroller%s (yalnız doğrulama, mevcut checkpoint'ler): ölçülen nicelikler ve ön-kayıtlı okumalar. "
         "Köşeli: \\%%95 kullanıcı GA; renk kuralı Tablo~\\ref{tab:kol-farklari} ile aynı.}\\label{tab:ek-kontroller}" % ON_TS,
         "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash\\hangindent=2em\\hangafter=1}X "
         ">{\\centering\\arraybackslash}p{4.1cm} c >{\\raggedright\\arraybackslash}p{2.6cm}@{}}",
         "\\toprule", "Kontrol ve nicelik & Değer & $p$ & Ön-kayıtlı okuma \\\\", "\\midrule",
         G("(i) Analitik beklenti, ebeveyn NDCG@10, 6 birincil kova: uni100 / pop100"),
         "\\quad Mekanik pay & %s / %s & & M1 (her ikisi) \\\\" % (mp("uni100"), mp("pop100")),
         "\\quad En büyük $|z|$ & %s / %s & & \\\\" % (sayi(o9["uni100"]["maks_abs_z"], 2), sayi(o9["pop100"]["maks_abs_z"], 2)),
         "\\quad Toplam: gözlenen $-$ beklenen & %s / %s & & \\\\" % (sayi(t9["uni100"]["deger"], 4, True), sayi(t9["pop100"]["deger"], 4, True)),
         G("(ii) Negatif çekiliş varyansı, ebeveyn, 5 negatif seed: $\\mathrm{sd}_{\\mathrm{neg}}$ / $\\mathrm{sd}_{\\mathrm{model}}$ (oran)"),
         "\\quad uni100, NDCG@10 & %s & & N1 (her ikisi) \\\\" % sdh(r11[("uni100", "ndcg@10")]),
         "\\quad uni100, HR@10 & %s & & \\\\" % sdh(r11[("uni100", "hit@10")]),
         "\\quad pop100, NDCG@10 & %s & & \\\\" % sdh(r11[("pop100", "ndcg@10")]),
         "\\quad pop100, HR@10 & %s & & \\\\" % sdh(r11[("pop100", "hit@10")]),
         G("(iii) Özgün SASRec protokolü, ebeveyn NDCG@10"),
         "\\quad Kang $-$ RecBole uni100 (%d/3 seed $>0$) & %s & & K1 \\\\" % (kf["pozitif_seed"], kd),
         G("(iv) Aynı-saniye yapısı: $D$, L200 $-$ L50, NDCG@10"),
         "\\quad Tüm kullanıcılar (%s / %s) & %s %s & & P$-$ \\\\" % (
             "{:,}".format(d1["n_grup"]), "{:,}".format(d1["n_diger"]),
             renkli(sayi(d1["deger"], 4, True), d1["deger"], d1["ga95"], None, YON["ndcg@10"]), ga(d1["ga95"])),
         "\\quad Geçmiş $>$50 & %s %s & & ayrıştırılamadı \\\\" % (
             renkli(sayi(d2["deger"], 4, True), d2["deger"], d2["ga95"], None, YON["ndcg@10"]), ga(d2["ga95"])),
         G("(v) Son-sorgu konumu kaydırma (L200), NDCG@10 $\\Delta$"),
         ] + c14 + [
         "\\botrule", "\\end{tabularx}",
         dipnot("Mekanik pay $=$ (beklenen $-$ full) / (gözlenen $-$ full); $z$ yalnız negatif çekiliş varyansını içerir. "
                "$\\mathrm{sd}_{\\mathrm{neg}}$: model başına beş çekilişin sd'sinin üç modeldeki karesel ortalaması; $\\mathrm{sd}_{\\mathrm{model}}$: "
                "ana çekilişle üç model seed'inin sd'si (pop100 HR@10'da çok küçük olduğundan oran büyür). Kang değeri beş çekilişin, "
                "RecBole uni100 tek çekilişin değeridir. $D=\\Delta_{\\text{aynı saniye}}-\\Delta_{\\text{diğer}}$; (iv) damgasız analizdir. "
                "(v) sorgu konumu 0 tabanlı; kaydırmasız: L200'ün varsayılan, sağdan dolgulu girdisi; ön-kayıtlı okuma: kaydırma iyileşme vermezse konum varsayımı desteklenmez; kova: geçmiş uzunluğu ($n$); GA'ları $B=10{,}000$ (rng 20261014); $p$ seed-eşli, yuvarlanmamış kullanıcı sıralarından.", LEJANT_RENK, LEJANT_ONKAYIT),
         "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 1: protokol farkları
def tab_protokol_farklari():
    ad = "tab_protokol_farklari"
    c = lambda m, y: kullan(ad, bul("CFG", metrik=m, yontem=y))
    rb, kg = "RecBole 1.2.1 SASRec varsayılanı", "SASRec orijinal (Kang & McAuley 2018, ML-1M)"
    ac = kullan(ad, bul("CFG", metrik="aday_sayisi_full"))
    au = kullan(ad, bul("CFG", metrik="ort_aday_sayisi", protokol="uni100"))
    ap = kullan(ad, bul("CFG", metrik="ort_aday_sayisi", protokol="pop100"))
    fmt = lambda r: ("%g" % r["deger"])
    sat = [
        ("Kayıp", "BCE, adım başına 1 negatif", "CE (tam katalog softmax)"),
        ("$d$ / blok / başlık", "%s / %s / %s" % (fmt(c("gizli_boyut_d", kg)), fmt(c("blok_sayisi", kg)), fmt(c("baslik_sayisi", kg))),
         "%s / %s / %s" % (fmt(c("gizli_boyut_d", rb)), fmt(c("blok_sayisi", rb)), fmt(c("baslik_sayisi", rb)))),
        ("Dropout / maks.\\ uzunluk $L$", "%s / %s" % (fmt(c("dropout", kg)), fmt(c("max_dizi_uzunlugu", kg))),
         "%s / %s" % (fmt(c("dropout", rb)), fmt(c("max_dizi_uzunlugu", rb)))),
        ("Öğrenme oranı / batch", "%s / %s" % (fmt(c("ogrenme_orani", kg)), fmt(c("batch", kg))), "%s / %s" % (fmt(c("ogrenme_orani", rb)), fmt(c("batch", rb)))),
        ("Model seçimi", "sabit epoch, en iyi model seçimi yok", "doğrulama NDCG@10, erken durdurma (10)"),
        ("Değerlendirme", "uni100; eğitim öğeleri aday dışı", "full: {:,} aday, geçmiş maskelenmez".format(ac["deger"])),
        ("Örneklenmiş modlar", "--", "uni100/pop100: yerine koyarak, yalnız hedef dışlanır; ort.\\ aday %s / %s" % (sayi(au["deger"], 1), sayi(ap["deger"], 1))),
        ("Bölme / sıralama", "LOO", "LOO, TO; zaman damgası float32, bağlar dosya sırasıyla"),
    ]
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Orijinal SASRec~\\cite{kang_2018_sasrec} ile RecBole 1.2.1 varsayılanı arasındaki yapısal ve protokol farkları.}\\label{tab:protokol-farklari}",
         "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{3.1cm} >{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}X@{}}",
         "\\toprule", "Boyut & Orijinal (Kang \\& McAuley) & RecBole 1.2.1 (bu çalışma) \\\\", "\\midrule"]
    for s in sat:
        L.append(" & ".join(s) + " \\\\")
    L += ["\\botrule", "\\end{tabularx}", "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 9: başarısız denemeler
# Ön-kayıtlı D-2 okuma kodu → gövdedeki ad (results: "ön-kayıtlı ağırlık okuması"); bilinmeyen kod KeyError ile durur.
OKUMA_AD = {"O1": "ağırlık kaynaklı okuma"}


def tab_basarisiz():
    ad = "tab_basarisiz"
    v = kullan(ad, bul("FRK", metrik="fark_ndcg@10", yontem="L200 − L50", bolum="valid", protokol="full"))
    vm = kullan(ad, bul("FRK", metrik="fark_ndcg@10", yontem="L200 − L50", bolum="valid", protokol="maskeli"))
    vu = kullan(ad, bul("FRK", metrik="fark_ndcg@10", yontem="L200 − L50", bolum="valid", protokol="uni100"))
    t = kullan(ad, bul("FRK", metrik="fark_ndcg@10", yontem="L200 − L50", bolum="test", protokol="full"))
    lk = kullan(ad, bul("LIT", metrik="fark_ndcg@10_L200_L50_uni100"))
    g = [r for r in EV if r["metrik"] == "test_ndcg@10_gecersiz_zaman_kesiti"]
    for r in g:
        kullan(ad, r)
    sz = kullan(ad, bul("REP", metrik="zaman_kesiti_test_ciftlerinin_trainde_orani"))
    h2 = kullan(ad, bul("H02", metrik="fark_ndcg@10_ornek_ort", bolum="valid", protokol="full"))
    ok_ = kullan(ad, bul("D2T", metrik="onkayitli_okuma"))
    ar = kullan(ad, bul("D2T", metrik="konum_padding_yolu_ARIZA"))
    sat = [
        ("H03: $L$ 50$\\to$200 (CE, dropout 0.5), ön-kayıtlı",
         "doğrulama $\\Delta$ %s (maskeli %s, uni100 %s); test %s. Literatür beklentisi pozitif~\\cite{%s,klenitskiy_2023_dross}" % (
             sayi(v["deger"], 4, True), sayi(vm["deger"], 4, True), sayi(vu["deger"], 4, True), sayi(t["deger"], 4, True),
             lk["atif"]),
         "ÖLDÜR (kural 1); kayıp 51--200 kovasında; test sonrası teşhis%s: %s, %s" % (ON_TS, "arıza yok" if ar["deger"] is False else "ARIZA", OKUMA_AD[ok_["deger"]])),
        ("Önceki çalışmanın zaman kesiti değerlendirmesi",
         "test NDCG@10 %s; test çiftlerinin \\%%%s'sı eğitimde" % (" / ".join(sayi(r["deger"]) for r in g), "%.1f" % (100 * sz["deger"])),
         "GEÇERSİZ (sızıntı); içe aktarılmadı"),
        # R8: GA hem 0'ı hem +0.01'i kapsıyorsa iddia 'çürüdü' değil 'desteklenmedi'
        ("H02 ön-kayıtlı $|\\Delta|\\ge0.01$ iddiası", "örnek-ort.\\ $\\Delta$ %s, GA %s" % (
            sayi(h2["deger"], 4, True), "hem 0'ı hem $+0.01$'i kapsıyor" if (h2["ga95"][0] <= 0 <= h2["ga95"][1] and h2["ga95"][0] <= 0.01 <= h2["ga95"][1])
            else ("sıfırı kapsıyor" if h2["ga95"][0] <= 0 <= h2["ga95"][1] else "sıfırı dışlıyor")),
         ("Desteklenmedi" if h2["ga95"][0] <= 0.01 <= h2["ga95"][1] else "Çürüdü") + "; nokta kestirimi küçük etki bandında (kural 5)"),
        ("Süreç arızası: H02 seed 1234 için elle yazılmış rc$=$0 damgası", "koşum tamamlanmamıştı; değer başka seed'in ara skoru", "Karantina; koşum yeniden tamamlandı"),
    ]
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Başarısız ya da geçersiz sayılan denemeler ve karar.}\\label{tab:basarisiz}",
         "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{3.4cm} >{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}p{3.0cm}@{}}",
         "\\toprule", "Deneme & Ölçülen & Karar \\\\", "\\midrule"]
    for s in sat:
        L.append(" & ".join(s) + " \\\\")
    L += ["\\botrule", "\\end{tabularx}", dipnot(LEJANT_ONKAYIT), "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Tablo 8c: makale sonrası sınırlılık kontrolleri (A1, A3; SNR)
def tab_sinir_kontroller():
    """A1 (eşli kol farkının negatif çekiliş varyansı) ve A3 (float32 → ham saniye, yaklaşık). A2 tab:altgrup dipnotunda.
    Renk kuralı tab:kol-farklari ile aynı (p yok → GA dışlasa bile yalnız hançer); tüm GA'lar sıfırı kapsıyor → düz."""
    ad = "tab_sinir_kontroller"
    S = lambda **f: kullan(ad, bul("SNR", **f))
    a1o = S(metrik="onkayitli_okuma")
    for i_ in a1o["kaynak_kayitlar"]:
        kullan(ad, [r for r in EV if r["id"] == i_][0])
    a1n = S(metrik="a1_fark_ndcg@10_ort5", protokol="uni100", karsilastirma="L200-L50")
    a1h = S(metrik="a1_fark_hit@10_ort5", protokol="uni100", karsilastirma="L200-L50")
    a3f = S(metrik="a3_delta_ndcg@10", kume="S2_tumu_sizintisiz", protokol="full")
    a3m = S(metrik="a3_delta_ndcg@10", kume="S2_tumu_sizintisiz", protokol="maskeli")
    a3s = S(metrik="a3_sayim_sizintili")
    a3d = S(metrik="a3_sayim_degisen")
    for k in ("A1", "A3"):
        S(metrik="onkayit_sha256", kontrol=k)
    AYR = {"tek çekiliş gürültüsünden ayırt edilemez": "ayırt edilemez", "ayırt edilebilir": "ayırt edilebilir"}
    G = lambda t: "\\multicolumn{3}{@{}l}{\\textit{%s}} \\\\" % t
    hc = lambda r, m: "%s %s" % (renkli(sayi(r["deger"], 4, True), r["deger"], r["ga95"], None, YON[m]), ga(r["ga95"]))
    L = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Makale sonrası sınırlılık kontrolleri%s (yalnız doğrulama, mevcut checkpoint'ler, eğitimsiz): ölçülen nicelikler ve ön-kayıtlı okumalar. "
         "Köşeli: \\%%95 kullanıcı GA.}\\label{tab:sinir-kontroller}" % ON_TS,
         "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash\\hangindent=2em\\hangafter=1}X >{\\centering\\arraybackslash}p{4.4cm} >{\\raggedright\\arraybackslash}p{3.0cm}@{}}",
         "\\toprule", "Kontrol ve nicelik & Değer & Ön-kayıtlı okuma \\\\", "\\midrule",
         G("Negatif çekiliş (beş çekiliş $\\times$ 3 model): L50, L200 ve ebeveyn"),
         "\\quad Eşli fark çekiliş sd'si / düzey $\\mathrm{sd}_{\\mathrm{neg}}$ (12 hücre) & $\\times$%s--$\\times$%s & çekilişe dayanıksız (%d/12) \\\\" % (
             sayi(a1o["oran_fark_duzey_min"], 2), sayi(a1o["oran_fark_duzey_maks"], 2), a1o["deger"]),
         "\\quad pop100 / uni100: ayırt edilebilir fark & %d/%d / %d/%d & \\\\" % (a1o["ayirt_edilebilir_pop100"], a1o["n_pop100"],
                                                                               a1o["ayirt_edilebilir_uni100"], a1o["n_uni100"]),
         "\\quad uni100 L200 $-$ L50, NDCG@10, $\\bar\\Delta_5$ & %s & %s \\\\" % (hc(a1n, "ndcg@10"), AYR[a1n["ayirt"]]),
         "\\quad uni100 L200 $-$ L50, HR@10, $\\bar\\Delta_5$ & %s & %s \\\\" % (hc(a1h, "hit@10"), AYR[a1h["ayirt"]]),
         G("float32 $\\to$ ham saniye (yaklaşık): ebeveyn, doğrulama hedefi, NDCG@10 (ham $-$ float32)"),
         "\\quad Hedefi değişen / bunlardan sızıntılı kullanıcı & %s / %s & \\\\" % ("{:,}".format(a3d["deger"]), "{:,}".format(a3s["deger"])),
         "\\quad Sızıntısız (%s), full & %s & %s \\\\" % ("{:,}".format(a3f["n_kullanici"]), hc(a3f, "ndcg@10"), a3f["okuma"].replace("F3 ", "")),
         "\\quad Sızıntısız (%s), maskeli & %s & %s \\\\" % ("{:,}".format(a3m["n_kullanici"]), hc(a3m, "ndcg@10"), a3m["okuma"].replace("F3 ", "")),
         "\\botrule", "\\end{tabularx}",
         dipnot("$\\bar\\Delta_5$: beş negatif çekiliş ve üç model seed'i üzerinden ortalanmış kol farkı; oran: eşli farkın çekilişler arası sd'si / "
                "ebeveynin düzey $\\mathrm{sd}_{\\mathrm{neg}}$'i (oran $\\ge0.5$ ise eşli fark çekilişe dayanıksız); $2\\,\\mathrm{sd}\\ge|\\Delta_{\\text{ana}}|$ ise fark tek çekiliş "
                "gürültüsünden ayırt edilemez. float32 kontrolü eğitimsizdir: model float32 sırasıyla eğitildi, yalnız doğrulama hedefi ve girdisi ham saniyeyle "
                "kuruldu; hedefi eğitimde görülmüş kullanıcılar (sızıntılı) dışlandı; kesin ölçüm yeniden eğitim ister. Belirsiz: GA ne "
                "$(-0.003, +0.003)$ içinde ne sıfırı dışlıyor. GA'lar $B=10{,}000$, seed varyansı hariç.", LEJANT_ONKAYIT),
         "\\end{table}", ""]
    yaz(ad, "\n".join(L))


# ------------------------------------------------------------------ Ek tablo: ikinci model (H04 GRU4Rec; KIRMIZI kapı, betimsel)
def tab_ek_gru4rec():
    """Renk/sınıf YOK: H04 kartı KIRMIZI kapandı (KK-6), iddia kurulmaz. Hücreler G4R betimsel kayıtlarından (H04_betimsel.csv)."""
    ad = "tab_ek_gru4rec"
    G = lambda **f: kullan(ad, bul("G4R", **f))
    PR = [("full", "full"), ("maskeli", "maskeli"), ("pop100", "pop100"), ("uni100", "uni100"), ("kang", "Kang")]
    L = ["\\begin{table}[!htbp]", "\\centering\\small", 
         "\\caption{İkinci model: GRU4Rec (RecBole varsayılanı) ve SASRec L50 doğrulama merdiveni, ort.\\,$\\pm$\\,std (3 seed); "
         "G$-$S köşelide \\%95 kullanıcı GA. KIRMIZI replikasyon kapısı, betimsel, test yok.}\\label{tab:ek-gru4rec}",
         "\\begin{tabularx}{\\textwidth}{@{}l c c Y c@{}}", "\\toprule",
         "Protokol & GRU4Rec (G) & SASRec L50 (S) & G $-$ S [\\%95 GA] & Oran$^{a}$ G / S \\\\", "\\midrule"]
    for mi, (met, mad) in enumerate([("ndcg@10", "NDCG@10"), ("hit@10", "HR@10")]):
        L.append("\\multicolumn{5}{@{}l}{\\textit{%s}} \\\\" % mad)
        for p, pad in PR:
            g = G(metrik="betimsel_deger_%s" % met, kol="GRU4Rec", protokol=p)
            sa = G(metrik="betimsel_deger_%s" % met, kol="SASRec_L50", protokol=p)
            f = G(metrik="betimsel_fark_G-S_%s" % met, kol="G-S", protokol=p)
            if p == "full":
                og = os_ = "1"
            else:
                rg = G(metrik="betimsel_oran_%s" % met, kol="GRU4Rec", protokol="%s/full" % p)
                rs = G(metrik="betimsel_oran_%s" % met, kol="SASRec_L50", protokol="%s/full" % p)
                og = sayi(rg["deger"], 2)    # seed sd'leri G4R kayıtlarında (genişlik için tabloda yok)
                os_ = sayi(rs["deger"], 2)
            L.append("\\quad %s & %s & %s & %s\\newline %s & $\\times$%s / $\\times$%s \\\\" % (pad, pm(g["deger"], g["std"]), pm(sa["deger"], sa["std"]),
                                                                    sayi(f["deger"], 4, True), ga(f["ga95"]), og, os_))
        if mi == 0:
            L.append("\\midrule")
    # teşhis ve kapı (dipnot)
    kapi = G(metrik="replikasyon_kapisi_karar")
    sari = G(metrik="replikasyon_sari_ust")
    alt_ = G(metrik="replikasyon_band_alt")
    ust_ = G(metrik="replikasyon_band_ust")
    giris = G(metrik="hedef_girdide_veya_gecmiste_n")
    k2 = G(metrik="config_k2_gecen_seed")
    kim = G(metrik="kimlik_gecen_seed")
    test = G(metrik="test_acilisi")
    nd = G(metrik="ndcg@10", protokol="full")   # .done (Colab) değeri, kapı ölçümü
    G(metrik="onkayit_sha256")
    for r in EV:
        if r["id"].startswith("G4R-") and r["metrik"] == "egitim_sure_sn":
            kullan(ad, r)
    if kapi["deger"] != "KIRMIZI" or test["deger"] != 0 or giris["deger"] != 0:
        raise SystemExit("tab_ek_gru4rec: kapı/test/sızıntı kaydı beklenmedik")
    dip = ("$^{a}$Protokol değerinin full'e oranı, seed ortalaması. Aynı veri, P1 bölmesi, $L=50$ ve eğitim döngüsü (CE, erken durdurma); GRU4Rec Colab A100-40GB'de eğitildi (gömme 64, gizli 128, "
           "1 katman, dropout 0.3); SASRec L50, merdivenin (Tablo~\\ref{tab:merdiven}) L50 (A100) koludur. pop100 ve uni100 ana negatif çekilişi "
           "(iki kol aynı negatifler), Kang beş çekiliş ortalamasıdır. GA kullanıcı düzeyi yüzdelik bootstrap, seed varyansı hariç. "
           "Replikasyon kapısı: GRU4Rec %s $>$ kartın üst sınırı %s (literatür bandı %s--%s, test değerlerinden). "
           "Teşhis: hedefin model girdisinde ya da geçmişinde görülmesi %d (3 seed $\\times$ 6,040), model dışı yapılandırma farkı yok (%d/3), "
           "doğrulama değerleri CPU'da 4 hanede yeniden üretildi (%d/3). Ön-kayıtlı karar kuralları uygulanmadı; renk ve sınıf yoktur, "
           "test kümesi bu kol için açılmadı." % (sayi(nd["deger"]), sayi(sari["deger"]), sayi(alt_["deger"]), sayi(ust_["deger"]),
                                                 giris["deger"], k2["deger"], kim["deger"]))
    L += ["\\botrule", "\\end{tabularx}", dipnot(dip), "\\end{table}", ""]
    yaz(ad, "\n".join(L))


if __name__ == "__main__":
    tab_protokol_farklari()
    tab_merdiven(["ndcg@10"], "tab_merdiven",
                 "Aynı ağırlıklarla protokol merdiveni: NDCG@10 ort.\\,$\\pm$\\,std (3 seed) ve full'e oranı; doğrulama ve test ayrı. "
                 "Renk yok: protokoller arası en iyi anlamsız.", "tab:merdiven")
    tab_merdiven(["hit@10", "mrr@10"], "tab_merdiven_hr_mrr",
                 "Merdivenin (Tablo~\\ref{tab:merdiven}) HR@10 ve MRR@10 karşılığı: ort.\\,$\\pm$\\,std (3 seed), doğrulama ve test.", "tab:merdiven-hr-mrr")
    tab_replikasyon()
    tab_kol_farklari()
    tab_kol_farklari_test()
    tab_altgrup()
    tab_h02()
    tab_h02_protokol()
    tab_d2()
    tab_float32()
    tab_deney_kaydi()
    tab_ek_kontroller()
    tab_sinir_kontroller()
    tab_basarisiz()
    tab_ek_gru4rec()
    json.dump(KULLANILAN, open(os.path.join(OUT, "_kanit_idleri.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
