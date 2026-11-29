# -*- coding: utf-8 -*-
"""
hakem_tur1.py — hakem tur 1 (notes/hakem-tur1.md) kanıt maddeleri. build_evidence.py içinden, tüm kayıtlar
oluşturulduktan SONRA çağrılır (yeni kayıtlar her önekin sonuna eklenir; mevcut id'ler kaymaz).

  R2  : LIT-021 (DuoRec ± payı 0.0032 — SASRec seed std'si DEĞİL); REP-004/005/006 ve LIT-011/012 etiket düzeltmesi (audit §5)
  R5  : KAY-043 — ebeveyn test full'ü K3 içe aktarımında test_kilitli.json olarak hesaplandı (replikasyon-kapisi.md §2, §4)
  R15 : seed-eşli t p değerleri YUVARLANMAMIŞ seed değerlerinden (kullanıcı CSV ortalamaları) yeniden; Welch p ek alan
  R4  : D2T fark kayıtlarına seed-eşli p (renk kuralı: GA sıfırı dışlar VE p<0.05)
  R16 : H02 ayrıştırmasının ters uygulama sırası (önce bölme, sonra ağırlık) + iki sıranın ortalaması (Shapley)

DWS yalnız okunur. Her yeni/değişen kayıtta 'degisiklik' alanı vardır.
"""
import csv
import math
import os

import numpy as np
from scipy import stats

DEGH = "2026-10-14 kanit-cikarici (hakem tur 1)"
COL = {"ndcg@10": "ndcg@10", "hit@10": "hit@10", "mrr@10": "rr@10"}
TEST_ON = {"ebeveyn": "baseline_ithal", "L50": "baseline_L50", "L200": "H03_len200"}
VALID_RUN = {
    ("ebeveyn", "full"): "h01a3_full_s%s", ("L50", "full"): "baseline_L50_tam_s%s", ("L200", "full"): "H03_len200_tam_s%s",
    ("ebeveyn", "pop100"): "h01a3_pop100_s%s", ("L50", "pop100"): "baseline_L50_pop100_s%s", ("L200", "pop100"): "H03_len200_pop100_s%s",
    ("ebeveyn", "uni100"): "h01a3_uni100_s%s", ("L50", "uni100"): "baseline_L50_uni100_s%s", ("L200", "uni100"): "H03_len200_uni100_s%s",
}
CIFT = {"L200 − L50": ("L200", "L50"), "L200 − ebeveyn": ("L200", "ebeveyn"), "L50 − ebeveyn": ("L50", "ebeveyn")}
P_KAYNAK = ("seed değeri = kullanıcı CSV'sinin (preds_*.csv / maskeli CSV) yuvarlanmamış ortalaması; scipy.stats.ttest_rel, "
            "n=3, iki kuyruklu; eşleme = aynı seed numarası (tanım ve gerekçe: notes/derivations.md §5)")
WELCH_UY = "Welch (eşlemesiz) p yalnız eşleme duyarlılığı içindir; renk kuralı ve metin seed-eşli p'ye dayanır; n=3'te iki test de güçsüz"


def _ort(path, col):
    t, n = 0.0, 0
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            t += float(r[col])
            n += 1
    return t / n, n


def _nd(r):
    return 1.0 / math.log2(r + 2) if r < 10 else 0.0


def _p(a, b):
    d = [x - y for x, y in zip(a, b)]
    if max(abs(x) for x in d) < 1e-15:
        return None, None, d
    return float(stats.ttest_rel(a, b).pvalue), float(stats.ttest_ind(a, b, equal_var=False).pvalue), d


def _bul(B, onek, **f):
    s = [r for r in B.KAYITLAR if r["id"].startswith(onek + "-") and all(r.get(k) == v for k, v in f.items())]
    B.denetle(len(s) == 1, "hakem_tur1: kayıt yok/çoklu %s %s (%d)" % (onek, f, len(s)))
    return s[0] if s else None


def _deg(r, metin):
    r["degisiklik"] = (r["degisiklik"] + " | " if r.get("degisiklik") else "") + DEGH + ": " + metin


def _satir_bul(yol, *parcalar):
    for i, ln in enumerate(open(yol, encoding="utf-8").read().splitlines(), start=1):
        if all(p in ln for p in parcalar):
            return i
    return None


# ------------------------------------------------------------------ R2 / R21: literatür etiketleri ve LIT-021
def r2_literatur(B):
    cipa = os.path.join(B.DWS, "notlar", "literatur-cipa.md")
    s_tol = _satir_bul(cipa, "Tolerans gerekçesi", "0.007")
    s_tol2 = _satir_bul(cipa, "DuoRec T2 (aynı veri, aynı protokol", "0.0032")
    s_f1 = _satir_bul(cipa, "| F1 |", "0.0032")
    s_duo = _satir_bul(cipa, "DuoRec 0.1680")
    B.denetle(None not in (s_tol, s_tol2, s_f1, s_duo), "literatur-cipa.md satırları bulunamadı (R2)")
    r = B.kayit("LIT", "ndcg@10_pm_payi", "DuoRec (Qiu vd. 2022 T2) — DuoRec modelinin kendi ± payı; SASRec DEĞİL", 0.0032,
                "DWS/notlar/literatur-cipa.md", "§2a F1 satır %s ('Aynı tabloda DuoRec NDCG@10 ±0.0032'); §3.1 satır %s–%s (tolerans gerekçesi)" % (s_f1, s_tol, s_tol2),
                kaynak="literatur", atif="qiu_2022_duorec", bolum="test", protokol="full",
                veri_seti="MovieLens-1M (Qiu vd. 2022 ön-işlemesi: 5-core/<5 etkileşim filtresi; bu çalışma filtresiz)",
                aciklama=("Qiu vd. T2'de DuoRec'in NDCG@10 değeri (0.1680; literatur-cipa.md satır %s) ±0.0032 ile verilir. ±'nın ne olduğu "
                          "(seed std, GA, başka) kaynakta TANIMLANMAMIŞTIR; SASRec satırında (0.0910, REP-004) yayılım yoktur "
                          "(citation-audit §3 setup:36, §4 D1). Replikasyon toleransı ±0.007 (REP-006) bu sayının ~2 katı olarak koşumdan "
                          "ÖNCE sabitlendi (literatur-cipa.md §3.1; deney-sözleşmesi R4)." % s_duo),
                uyari=("DuoRec ± payı, SASRec seed std'si DEĞİL; kaynakta tanımı belirsiz. Metinde 'seed standart sapması' ya da "
                       "'aynı veri, aynı protokol' denmez (kaynak 5-core, biz filtresiz). Kendi seed std'mizle (REP-001) yan yana "
                       "sayısal kıyas tablosuna konmaz; yalnız ön-kayıtlı tolerans gerekçesi olarak anılır"),
                degisiklik=DEGH + ": yeni kayıt (R2; audit D1)")
    # REP-004 / 005 / 006
    alt = _bul(B, "REP", metrik="lit_aralik_alt")
    if alt:
        alt["yontem"] = ("SASRec (Qiu vd. 2022 DuoRec T2; max_len 50, <5 etkileşim filtresi; makalede çerçeve adı geçmez, "
                         "kod deposu README'si RecBole tabanlı)")
        alt["veri_seti"] = "MovieLens-1M (5-core / <5 etkileşim filtresi; kaynakta 6,041 kullanıcı / 3,417 öğe; kaynağın ön-işlemesi)"
        _deg(alt, "yontem etiketi audit §5'e göre düzeltildi (önceki 'RecBole tabanlı' makalede geçmiyor; dayanak kod deposu README, "
                  "literatur-cipa.md §2a F1); veri_seti'ne kaynağın 6,041 / 3,417 istatistiği eklendi (audit §5)")
    ust = _bul(B, "REP", metrik="lit_aralik_ust")
    if ust:
        ust["yontem"] = "SASRec (Liu vd. 2024 Mamba4Rec T1; RecBole, max_len 200, <5 filtresi; kayıp ve dropout makalede açık değil)"
        _deg(ust, "yontem etiketinden 'CE' ve 'dropout 0.2' çıkarıldı (audit §5: makalede açık değil; softmax tahmin katmanı var, kayıp adı yok)")
    tol = _bul(B, "REP", metrik="tolerans")
    if tol:
        tol["gerekce"] = ("DuoRec T2'de DuoRec modelinin NDCG@10 ± payının (0.0032; kaynakta tanımı verilmemiş; SASRec'in seed std'si "
                          "DEĞİL; %s) ~2 katı; koşumdan önce sabitlendi (literatur-cipa.md §3.1; deney-sözleşmesi R4)" % r["id"])
        tol["kaynak_lit"] = r["id"]
        tol["uyari"] = ("Çıpa notundaki 'seed std' ve 'aynı veri, aynı protokol' nitelemeleri yanlıştır (audit D1; kaynak 5-core, biz "
                        "filtresiz). Ebeveynin kendi seed std'si REP-001.std; bu karşılaştırma koşum sonrasıdır, ön-kayıtlı gerekçenin yerine konmaz (hakem R2)")
        _deg(tol, "gerekce düzeltildi ('DuoRec T2 std ±0.0032' → DuoRec ± payı, tanımsız, SASRec değil; %s)" % r["id"])
    # LIT-011 / 012 (Petrov & Macdonald 2022 T5a): 'BCE' doğrulanmadı
    for metrik in ["ndcg@10_pop100", "ndcg@10_full"]:
        x = _bul(B, "LIT", metrik=metrik, atif="petrov_2022_bert4rec")
        if x:
            x["yontem"] = "SASRec (Petrov & Macdonald 2022 T5a; L=50; kayıp kaynakta adlandırılmamış)"
            if metrik == "ndcg@10_full":
                x["not"] = "pop100/full ≈ ×3.7 TÜRETİLMİŞ (0.4033 / 0.1078 = 3.74); oran kaynakta yazılı değil (audit D3)"
            _deg(x, "yontem etiketinden doğrulanmamış 'BCE' çıkarıldı (audit §5)" + ("; not: ×3.7'nin türetilmiş olduğu yazıldı" if metrik == "ndcg@10_full" else ""))
    return r


# ------------------------------------------------------------------ R5: K3'te test hesaplandı
def r5_test_gorulmesi(B, ta):
    rk = os.path.join(B.DWS, "sonuclar", "replikasyon-kapisi.md")
    s1 = _satir_bul(rk, "Test (full, **kilitli**")
    s2 = _satir_bul(rk, "0.1333 / 0.1368 / 0.1329")
    s3 = _satir_bul(rk, "Kilitli test (0.1343)")
    B.denetle(None not in (s1, s2, s3), "replikasyon-kapisi.md test satırları bulunamadı (R5)")
    tk, zaman = {}, {}
    for s in B.SEEDS:
        p = os.path.join(B.DWS, "runs", "baseline_ithal_s%s" % s, "test_kilitli.json")
        tk[s] = B.jload(p)["test_full"]["ndcg@10"]
        from datetime import datetime
        zaman[s] = datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="seconds")
    oc = ta["onceki_calisma"]
    for s in B.SEEDS:
        B.denetle(abs(oc[s]["full"][0] - oc[s]["full"][1]) < 1e-12, "K5 full test != test_kilitli s%s" % s)
        B.denetle(abs(oc[s]["full"][1] - tk[s]) < 1e-12, "test-acilis onceki_calisma full != test_kilitli s%s" % s)
    o = sum(tk.values()) / 3.0
    return B.kayit(
        "KAY", "k3_test_full_hesaplama", "K3 içe aktarım (ithal_et.py): ebeveyn test full NDCG@10, test_kilitli.json", o,
        ["DWS/runs/baseline_ithal_s%s/test_kilitli.json" % s for s in B.SEEDS] + ["DWS/sonuclar/replikasyon-kapisi.md", "DWS/sonuclar/test-acilis.json"],
        "test_kilitli.json → test_full.ndcg@10 (3 seed); replikasyon-kapisi.md §2 satır %d–%d, §4 satır %d; test-acilis.json onceki_calisma[s]" % (s1, s2, s3),
        bolum="test", protokol="full", n=3, seed_degerleri=tk, dosya_zamani=zaman, tarih="2026-10-09 (K3)",
        kullanim=("Yalnız önceki raporla (RAPOR.md §1) tutarlılık için hesaplandı; kartlar ve kapı okumadı (§2). §4 'Kilitli test (0.1343) da "
                  "YEŞİL aralıkta, karar değişmiyor' diye okundu. Hiçbir karar girdisi olmadı (ağırlıklar sabit, seçim yok)"),
        uni100_test=("Ebeveyn uni100 test K3'te HESAPLANMADI; önceki çalışmanın sonuç dosyasından biliniyordu "
                     "(sonuclar/muhurlu/kaynak/onceki_sampled100_3seed.json; test-acilis.json onceki_calisma[s]['uni100'][1])"),
        uni100_onceki_seed={s: oc[s]["uni100"][1] for s in B.SEEDS},
        aciklama=("Test kilidinin K5'ten önce ebeveyn için tam kapalı olmadığını belgeleyen beyan kaydı: ebeveyn full ve uni100 test değerleri "
                  "önceki çalışmadan biliniyordu; full test K3 içe aktarımında (2026-10-09) bir kez daha hesaplandı. K5 açılışı altı değeri "
                  "4 ondalıkta yeniden üretti (REP-002). Test sonrası eklenenler: D-2 dizi uzunluğu teşhisi (D2T), K4(b) daraltması (KK-1)"),
        uyari="Tablo/metin 'ebeveynin testi bir kez açıldı' DEMEZ (hakem R5)",
        degisiklik=DEGH + ": yeni kayıt (R5)")


# ------------------------------------------------------------------ R15: ham seed değerlerinden p
def r15_p_yeniden(B):
    ham_t, ham_v = {}, {}
    maks_t = maks_v = 0.0
    for kol, on in TEST_ON.items():
        for prot in B.PROTOKOLLER:
            for s in B.SEEDS:
                run = "%s-test_%s_s%s" % (on, prot, s)
                d = B.done(run)[1]["metrics"]
                for m, c in COL.items():
                    v, n = _ort(os.path.join(B.DWS, "runs", run, "preds_test.csv"), c)
                    B.denetle(n == 6040, "preds_test.csv satır sayısı %s" % run)
                    tol = 1e-9 if prot == "maskeli" else 5.0001e-5   # .done: maskeli yuvarlanmamış, diğerleri RecBole 4 ondalık
                    B.denetle(abs(v - d["test_" + m]) <= tol, "ham test ort != .done %s %s: %s vs %s" % (run, m, v, d["test_" + m]))
                    maks_t = max(maks_t, abs(v - d["test_" + m]))
                    ham_t[(kol, prot, m, s)] = v
    for kol in TEST_ON:
        for prot in B.PROTOKOLLER:
            for s in B.SEEDS:
                if prot == "maskeli":
                    v = B.maskeli_valid(kol, s)[1]["ndcg@10"]
                else:
                    run = VALID_RUN[(kol, prot)] % s
                    v, n = _ort(os.path.join(B.DWS, "runs", run, "preds_valid.csv"), "ndcg@10")
                    B.denetle(n == 6040, "preds_valid.csv satır sayısı %s" % run)
                    dv = B.done(run)[1]["metrics"]["val_ndcg@10"]
                    B.denetle(abs(v - dv) <= 5.0001e-5, "ham valid ort != .done %s: %s vs %s" % (run, v, dv))
                    maks_v = max(maks_v, abs(v - dv))
                ham_v[(kol, prot, s)] = v
    degisen = []
    for r in B.KAYITLAR:
        if not r["id"].startswith("FRK-") or r["yontem"] not in CIFT or not r["metrik"].startswith("fark_"):
            continue
        m = r["metrik"][5:]
        if m not in COL:
            continue
        a, b = CIFT[r["yontem"]]
        if r["bolum"] == "test":
            A = [ham_t[(a, r["protokol"], m, s)] for s in B.SEEDS]
            Bb = [ham_t[(b, r["protokol"], m, s)] for s in B.SEEDS]
        elif r["bolum"] == "valid" and m == "ndcg@10":
            A = [ham_v[(a, r["protokol"], s)] for s in B.SEEDS]
            Bb = [ham_v[(b, r["protokol"], s)] for s in B.SEEDS]
        else:
            continue
        pr, pw, d = _p(A, Bb)
        r["seed_farklari_ham"] = dict(zip(B.SEEDS, d))
        r["seed_degerleri_ham"] = {"a": dict(zip(B.SEEDS, A)), "b": dict(zip(B.SEEDS, Bb)), "a_kol": a, "b_kol": b}
        ort_d = sum(d) / 3.0
        if r["bolum"] == "test":
            B.denetle(abs(ort_d - r["deger"]) < 1e-9, "%s: ham seed farkı ortalaması != Δ (%s vs %s)" % (r["id"], ort_d, r["deger"]))
        elif r.get("fark_yuvarlanmamis") is not None:
            B.denetle(abs(ort_d - r["fark_yuvarlanmamis"]) < 2e-6, "%s: ham seed farkı ortalaması != fark_yuvarlanmamis" % r["id"])
        if r.get("p_seed_esli_t") is not None:
            eski = r["p_seed_esli_t"]
            r["p_seed_esli_t_yuvarlanmis"] = eski
            r["p_seed_esli_t"] = pr
            r["p_welch_t"] = pw
            r["p_kaynak"] = P_KAYNAK
            r["p_welch_uyari"] = WELCH_UY
            _deg(r, "p yuvarlanmamış seed değerlerinden yeniden hesaplandı (%.4f → %.4f; 3 ondalıkta %s); Welch p eklendi (%.4f)" % (
                eski, pr, "değişmedi" if round(eski, 3) == round(pr, 3) else "%.3f → %.3f" % (eski, pr), pw))
            yeni_uy = ("Seed-eşli t, n=3 (ham değerlerden): 'anlamlı' dili kullanılmaz (karar.md I-6)" if pr >= 0.05 else
                       "Tek p<0.05 istisnası (karar.md I-6), ham değerlerle de p<0.05; n=3, düzeltmesiz")
            u = r.get("uyari") or ""
            if u.startswith("Seed-eşli t") or u.startswith("Tek p<0.05") or not u:
                r["uyari"] = yeni_uy
            else:
                r["uyari"] = u + " | " + yeni_uy
            degisen.append((r["id"], eski, pr, pw))
        else:
            # valid maskeli/pop100/uni100: önceden p yoktu (derivations §4) → tabloya girmez, orkestratör kararı
            r["p_seed_esli_t_hakem_sonrasi"] = pr
            r["p_welch_t_hakem_sonrasi"] = pw
            r["p_kaynak"] = P_KAYNAK
            r["uyari"] = ((r.get("uyari") or "") + " | " if r.get("uyari") else "") + (
                "Seed-eşli p hakem tur 1 sonrası ham değerlerden hesaplandı (p_seed_esli_t_hakem_sonrasi); ön-kayıtlı raporlamada yoktu, "
                "tabloda '--' kalır (orkestratör kararı)")
            _deg(r, "ham seed farkları ve hakem-sonrası seed-eşli/Welch p alanları eklendi (tabloda gösterilmez)")
    return degisen, maks_t, maks_v


# ------------------------------------------------------------------ R4: D2T seed-eşli p (ham sıralardan)
def r4_d2_p(B):
    kol_sira = {"U": "sira_kesiksiz", "T": "sira_kirpik50_w200", "B": "sira_L50"}
    kovalar = {"gecmis_le50": ["gecmis_le50"], "gecmis_51_200": ["gecmis_51_200"], "gecmis_gt200": ["gecmis_gt200"],
               "gecmis_gt50": ["gecmis_51_200", "gecmis_gt200"], "tumu": None}
    ham = {}
    for s in B.SEEDS:
        rows = list(csv.DictReader(open(os.path.join(B.DWS, "runs", "D2_teshis_s%s" % s, "teshis_kullanici.csv"), encoding="utf-8")))
        B.denetle(len(rows) == 6040, "D2 teshis_kullanici.csv satır sayısı s%s" % s)
        for kv, uye in kovalar.items():
            sec = [x for x in rows if uye is None or x["kova"] in uye]
            for kol, c in kol_sira.items():
                ham[(kv, kol, s)] = sum(_nd(int(x[c])) for x in sec) / len(sec)
    ad = {"T − U": ("T", "U"), "T − B": ("T", "B"), "U − B": ("U", "B")}
    for r in B.KAYITLAR:
        if not r["id"].startswith("D2T-") or r["metrik"] != "fark_ndcg@10":
            continue
        a, b = ad[r["yontem"]]
        A = [ham[(r["kova"], a, s)] for s in B.SEEDS]
        Bb = [ham[(r["kova"], b, s)] for s in B.SEEDS]
        pr, pw, d = _p(A, Bb)
        for s, x in zip(B.SEEDS, d):
            B.denetle(abs(x - r["seed_farklari"][s]) < 1.5e-6, "%s ham seed farkı != kayıt (%s vs %s)" % (r["id"], x, r["seed_farklari"][s]))
        r["seed_farklari_ham"] = dict(zip(B.SEEDS, d))
        r["p_seed_esli_t"] = pr
        r["p_welch_t"] = pw
        r["p_kaynak"] = P_KAYNAK.replace("preds_*.csv / maskeli CSV", "runs/D2_teshis_s*/teshis_kullanici.csv sıralarından NDCG@10")
        if pr is None:
            r["p_not"] = "üç seed'de bit düzeyinde özdeş (fark 0) → p tanımsız, nötr"
        r["uyari"] = ((r.get("uyari") or "") + " | " if r.get("uyari") else "") + (
            "Test sonrası teşhis (D-2); p betimsel, düzeltmesiz, n=3; yalnız tablo renk kuralı (hakem R4) için")
        _deg(r, "seed-eşli p eklendi (ham sıralardan; hakem R4 renk kuralı)")


# ------------------------------------------------------------------ R16: H02 ayrıştırmasının ters sırası
def _p1_kullanici(B, prot, faz):
    tum = {}
    for s in B.SEEDS:
        if faz == "test":
            p, c = os.path.join(B.DWS, "runs", "baseline_ithal-test_%s_s%s" % (prot, s), "preds_test.csv"), "sira_0"
        elif prot == "full":
            p, c = os.path.join(B.DWS, "runs", "baseline_ithal_s%s" % s, "preds_valid.csv"), "sira_0"
        elif prot == "maskeli":
            p, c = os.path.join(B.DWS, "sonuclar", "hata-analizi-betik", "cikti", "maskeli_baseline_ithal_s%s.csv" % s), "sira_maskeli"
        else:
            p, c = os.path.join(B.DWS, "runs", "h01a3_%s_s%s" % (prot, s), "preds_valid.csv"), "sira_0"
        for x in csv.DictReader(open(p, encoding="utf-8")):
            tum.setdefault(x["user_id"], []).append(_nd(int(x[c])))
    B.denetle(all(len(v) == 3 for v in tum.values()), "P1 kullanıcı başına 3 seed değil (%s %s)" % (prot, faz))
    return {u: sum(v) / 3.0 for u, v in tum.items()}


def _p2_ornek(B, prot, faz):
    anah, vals = None, []
    for s in B.SEEDS:
        rows = list(csv.DictReader(open(os.path.join(B.DWS, "runs", "H02_P2-test_%s_s%s" % (prot, s), "preds_%s.csv" % faz), encoding="utf-8")))
        k = [(x["user_id"], x["hedef_item_id"]) for x in rows]
        if anah is None:
            anah = k
            B.denetle(len(set(k)) == len(k), "P2 örnek anahtarı tekil değil %s %s" % (prot, faz))
        B.denetle(k == anah, "P2 seed'ler arası örnek sırası farklı %s %s s%s" % (prot, faz, s))
        vals.append(np.array([float(x["ndcg@10"]) for x in rows]))
    return [u for u, _ in anah], np.mean(vals, axis=0)


def r16_h02_ters(B):
    sonuc = []
    for faz, onek in [("valid", "val"), ("test", "test")]:
        for prot in B.PROTOKOLLER:
            users, x = _p2_ornek(B, prot, faz)
            p1 = _p1_kullanici(B, prot, faz)
            uid = sorted(set(users), key=int)
            ix = {u: i for i, u in enumerate(uid)}
            ui = np.array([ix[u] for u in users])
            U = len(uid)
            u_sum = np.bincount(ui, weights=x, minlength=U)
            u_cnt = np.bincount(ui, minlength=U).astype(float)
            p1v = np.array([p1[u] for u in uid])
            p1_hepsi = np.array(list(p1.values()))
            p2o = float(u_sum.sum() / u_cnt.sum())
            p2k = float((u_sum / u_cnt).mean())
            p1m = float(p1_hepsi.mean())
            p1alt = float(p1v.mean())
            p1w = float((u_cnt * p1v).sum() / u_cnt.sum())
            ag = _bul(B, "H02", metrik="ayristirma_agirlik_ornek_vs_kullanici", bolum=faz, protokol=prot)
            sb = _bul(B, "H02", metrik="ayristirma_bolme_sabit_populasyon", bolum=faz, protokol=prot)
            po = _bul(B, "H02", metrik="ayristirma_populasyon", bolum=faz, protokol=prot)
            to = _bul(B, "H02", metrik="ayristirma_toplam", bolum=faz, protokol=prot)
            for kay, yeni, ad in [(ag, p2o - p2k, "ağırlık"), (sb, p2k - p1alt, "sabit popülasyon"), (po, p1alt - p1m, "popülasyon"), (to, p2o - p1m, "toplam")]:
                B.denetle(abs(kay["deger"] - yeni) < 2e-6, "R16 ileri ayrıştırma yeniden üretilemedi %s %s %s: %s vs %s" % (faz, prot, ad, kay["deger"], yeni))
            # eşli (aynı kullanıcılar) bootstrap: örnek ağırlıklı sabit-popülasyon bileşeni
            fark_u = u_sum - u_cnt * p1v
            rng = np.random.default_rng(20261012)
            bs = np.empty(10000)
            for a in range(0, 10000, 1000):
                idx = rng.integers(0, U, (1000, U))
                bs[a:a + 1000] = fark_u[idx].sum(1) / u_cnt[idx].sum(1)
            ga = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            dos = (["DWS/runs/H02_P2-test_%s_s%s/preds_%s.csv" % (prot, s, faz) for s in B.SEEDS] +
                   ["P1: " + ("DWS/runs/baseline_ithal-test_%s_s*/preds_test.csv" % prot if faz == "test" else
                              {"full": "DWS/runs/baseline_ithal_s*/preds_valid.csv",
                               "maskeli": "DWS/sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s*.csv (sira_maskeli)"}.get(
                                  prot, "DWS/runs/h01a3_%s_s*/preds_valid.csv" % prot))])
            ortak = dict(bolum=faz, protokol=prot, veri_seti=B.VERI_P2P1, degisiklik=DEGH + ": yeni kayıt (R16)",
                         aciklama="post-hoc betimsel ayrıştırma, ters uygulama sırası (önce bölme örnek ağırlığıyla, sonra ağırlık P1 üzerinde); "
                                  "formül notes/derivations.md §6. Popülasyon bileşeni iki sırada da aynıdır")
            r1 = B.kayit("H02", "%s_ndcg@10_P1_P2kitlesi_ornek_agirlikli" % onek,
                         "P1 LOO (ebeveyn), P2 kitlesi, kullanıcı başına P2 örnek sayısıyla ağırlıklı", p1w, dos,
                         "Σ_u n_u·M_P1(u) / Σ_u n_u, u ∈ P2 %s kitlesi (n_u = P2 örnek sayısı; M_P1(u) 3 seed ortalaması)" % faz,
                         n_kullanici=U, n_ornek=int(u_cnt.sum()), **ortak)
            r2 = B.kayit("H02", "ayristirma_ters_bolme_sabit_populasyon_ornek_agirlikli",
                         "bölme/zaman/train, sabit popülasyon, örnek ağırlıklı (ters sıra)", p2o - p1w, dos,
                         "M_P2^örn − M_P1^w(U_P2); GA: aynı kullanıcılar üzerinde eşli yüzdelik bootstrap, B=10000, rng 20261012",
                         ga95=ga, ga_kapsar_sifir=(ga[0] <= 0 <= ga[1]), ileri_kayit=sb["id"],
                         shapley_bolme=((p2o - p1w) + sb["deger"]) / 2.0, P1_agirlikli_kayit=r1["id"], **ortak)
            r3 = B.kayit("H02", "ayristirma_ters_agirlik_P1", "ağırlık (örnek → kullanıcı), P1 üzerinde (ters sıra)", p1w - p1alt, dos,
                         "M_P1^w(U_P2) − M_P1(U_P2)", ileri_kayit=ag["id"], shapley_agirlik=((p1w - p1alt) + ag["deger"]) / 2.0,
                         P1_agirlikli_kayit=r1["id"], **ortak)
            B.denetle(abs((r2["deger"] + r3["deger"] + po["deger"]) - to["deger"]) < 2e-6, "R16 ters sıra toplamı != toplam %s %s" % (faz, prot))
            sonuc.append((faz, prot, ag["deger"], sb["deger"], r3["deger"], r2["deger"], po["deger"], ga, r1["id"], r2["id"], r3["id"]))
    return sonuc


def uygula(B, ta):
    lit = r2_literatur(B)
    kay = r5_test_gorulmesi(B, ta)
    degisen, maks_t, maks_v = r15_p_yeniden(B)
    r4_d2_p(B)
    h02 = r16_h02_ters(B)
    print("hakem_tur1: %s, %s; p yeniden: %d kayıt (maks |ham−.done| test %.1e, valid %.1e); H02 ters sıra: %d hücre" % (
        lit["id"], kay["id"], len(degisen), maks_t, maks_v, len(h02)))
    for i, e, y, w in degisen:
        if round(e, 3) != round(y, 3):
            print("  p değişti (3 ondalık): %s %.3f → %.3f (Welch %.3f)" % (i, e, y, w))
    return {"lit": lit["id"], "kay": kay["id"], "p": degisen, "h02": h02}
