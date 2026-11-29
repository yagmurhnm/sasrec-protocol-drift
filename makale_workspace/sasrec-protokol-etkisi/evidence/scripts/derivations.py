#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Türetilmiş değerler (evidence-contract kural 3): yalnız evidence.json kayıtlarından, formülüyle.
Çıktı: notes/derivations.md (yeniden üretilebilir; elle düzenlemeyin)."""
import json
import os

MWS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EV = json.load(open(os.path.join(MWS, "evidence", "evidence.json"), encoding="utf-8"))["kayitlar"]


def bul(onek, **f):
    s = [r for r in EV if r["id"].startswith(onek + "-") and all(r.get(k) == v for k, v in f.items())]
    assert len(s) == 1, (onek, f, len(s))
    return s[0]


E = "ebeveyn (T4, L=50)"
L = ["# Türetilmiş Değerler (Faz 2, kanit-cikarici)", "",
     "*Otomatik: `evidence/scripts/derivations.py`. Her satır: ifade · formül · kaynak id'ler · sonuç. "
     "Yuvarlama yalnız sonda; ara değerler yuvarlanmamış kayıtlardan.*", ""]


def satir(ad, formul, ids, deger, bicim):
    L.append("| %s | `%s` | %s | **%s** |" % (ad, formul, ", ".join(ids), bicim % deger))


L += ["## 1. Tez ve merdiven", "", "| ifade | formül | kaynak id | sonuç |", "|---|---|---|---|"]
tf = bul("MRD", metrik="ndcg@10", yontem=E, bolum="test", protokol="full")
tm = bul("MRD", metrik="ndcg@10", yontem=E, bolum="test", protokol="maskeli")
tu = bul("MRD", metrik="ndcg@10", yontem=E, bolum="test", protokol="uni100")
tp = bul("MRD", metrik="ndcg@10", yontem=E, bolum="test", protokol="pop100")
d = bul("FRK", metrik="fark_ndcg@10", yontem="L200 − L50", bolum="test", protokol="full")
satir("L200−L50 farkının merdiven aralığına oranı (test, 'yaklaşık yüzde biri')", "|Δ| / (uni100 − full)", [d["id"], tu["id"], tf["id"]],
      100 * abs(d["deger"]) / (tu["deger"] - tf["deger"]), "%%%.2f")
satir("maske basamağı / |L200−L50| (test)", "(maskeli − full) / |Δ|", [tm["id"], tf["id"], d["id"]], (tm["deger"] - tf["deger"]) / abs(d["deger"]), "×%.1f")
satir("uni100 basamağı / |L200−L50| (test)", "(uni100 − full) / |Δ|", [tu["id"], tf["id"], d["id"]], (tu["deger"] - tf["deger"]) / abs(d["deger"]), "×%.1f")
satir("maske basamağı mutlak (test, ebeveyn)", "maskeli − full", [tm["id"], tf["id"]], tm["deger"] - tf["deger"], "%+.4f")
satir("uni100 basamağı mutlak (test, ebeveyn)", "uni100 − full", [tu["id"], tf["id"]], tu["deger"] - tf["deger"], "%+.4f")
satir("pop100 basamağı mutlak (test, ebeveyn)", "pop100 − full", [tp["id"], tf["id"]], tp["deger"] - tf["deger"], "%+.4f")
vf = bul("MRD", metrik="ndcg@10", yontem=E, bolum="valid", protokol="full")
vm = bul("MRD", metrik="ndcg@10", yontem=E, bolum="valid", protokol="maskeli")
vu = bul("MRD", metrik="ndcg@10", yontem=E, bolum="valid", protokol="uni100")
satir("valid tez aralığı: full → uni100 (0.14 → 0.61)", "vf, vu", [vf["id"], vu["id"]], vu["deger"], "%.4f")
L.append("")
L.append("Not: merdiven oranları (×1.32/×3.39/×4.28 valid; ×1.346/×3.388/×4.303 test) DOĞRUDAN `test-acilis.json` → ORN-* kayıtlarıdır "
         "(seed başına oran, sonra ort.±std); oran-of-means ile karıştırılmamalı (ör. test maskeli/full oran-of-means = %.3f)." % (tm["deger"] / tf["deger"]))
L.append("")

L += ["## 2. Valid ↔ test (karar.md §2.3)", "", "| hücre | formül | kaynak id | test/valid |", "|---|---|---|---|"]
oranlar = []
for kol in [E, "L50 (A100)", "L200 (A100)"]:
    for p in ["full", "maskeli", "pop100", "uni100"]:
        v = bul("MRD", metrik="ndcg@10", yontem=kol, bolum="valid", protokol=p)
        t = bul("MRD", metrik="ndcg@10", yontem=kol, bolum="test", protokol=p)
        oranlar.append(t["deger"] / v["deger"])
        satir("%s · %s" % (kol, p), "test / valid", [t["id"], v["id"]], t["deger"] / v["deger"], "%.3f")
L.append("")
L.append("Aralık: %.3f – %.3f (12 hücre)." % (min(oranlar), max(oranlar)))
L.append("")

L += ["## 3. float32, H02, H03, seed", "", "| ifade | formül | kaynak id | sonuç |", "|---|---|---|---|"]
f1 = bul("F32", metrik="ham_saniye_LOO_valid_hedefi_farkli_kullanici")
f2 = bul("F32", metrik="ham_saniye_LOO_test_hedefi_farkli_kullanici")
satir("valid hedefi ham saniyede farklı kullanıcı oranı", "1978 / 6040", [f1["id"]], 100.0 * f1["deger"] / 6040, "%%%.1f")
satir("test hedefi ham saniyede farklı kullanıcı oranı", "1191 / 6040", [f2["id"]], 100.0 * f2["deger"] / 6040, "%%%.1f")
p2 = bul("H02", metrik="val_ndcg@10_ornek_ort", bolum="valid", protokol="full")
p1 = bul("H02", metrik="val_ndcg@10", bolum="valid", protokol="full")
satir("H02 Δ örnek-ort (kural 5)", "P2 − P1 (3 seed ort.)", [p2["id"], p1["id"]], p2["deger"] - p1["deger"], "%+.4f")
c = [bul("H02", metrik=m, bolum="valid", protokol="full") for m in ["ayristirma_agirlik_ornek_vs_kullanici", "ayristirma_bolme_sabit_populasyon", "ayristirma_populasyon"]]
satir("H02 ayrıştırma bileşen toplamı (= ayristirma_toplam)", "ağırlık + bölme + popülasyon", [x["id"] for x in c], sum(x["deger"] for x in c), "%+.4f")
h = bul("FRK", metrik="fark_ndcg@10", yontem="L200 − L50", bolum="valid", protokol="full")
l50 = bul("MRD", metrik="ndcg@10", yontem="L50 (A100)", bolum="valid", protokol="full")
satir("H03 göreli değişim (valid, L200 vs L50)", "Δ / L50", [h["id"], l50["id"]], 100 * h["deger"] / l50["deger"], "%%%+.1f")
eb = bul("MRD", metrik="ndcg@10", yontem=E, bolum="valid", protokol="full")
satir("seed std oranı A100 L50 / T4 ebeveyn (valid full)", "std_L50 / std_eb", [l50["id"], eb["id"]], l50["std"] / eb["std"], "×%.2f")
vfm = bul("AFK", metrik="fark_ndcg@10", yontem="full_maskeli - full_maskesiz", eksen="k_tum", kova="tum")
satir("maske kazancı valid (GA [%.4f, %.4f])" % tuple(vfm["ga95"]), "maskeli − maskesiz (kullanıcı-eşli)", [vfm["id"]], vfm["deger"], "%+.4f")
L.append("")

L += ["## 3b. H02 ikinci test açılışı ve valid (8 hücre: 2 faz × 4 protokol, full NDCG@10 ayrıştırması)", "",
      "| ifade | formül | kaynak id | sonuç |", "|---|---|---|---|"]
hucre = [(f, p) for f in ["valid", "test"] for p in ["full", "maskeli", "pop100", "uni100"]]
AY = {k: [bul("H02", metrik=k, bolum=f, protokol=p) for f, p in hucre] for k in
      ["ayristirma_agirlik_ornek_vs_kullanici", "ayristirma_bolme_sabit_populasyon", "ayristirma_populasyon", "ayristirma_toplam"]}
ag, sb, po, tp_ = AY["ayristirma_agirlik_ornek_vs_kullanici"], AY["ayristirma_bolme_sabit_populasyon"], AY["ayristirma_populasyon"], AY["ayristirma_toplam"]
satir("ağırlık bileşeni pozitif hücre sayısı", "#(ağırlık > 0) / 8", [r["id"] for r in ag], sum(r["deger"] > 0 for r in ag), "%d/8")
L.append("| ağırlık bileşeni aralığı (min … maks) | `min, maks` | %s | **%+.4f … %+.4f** |" % (", ".join(r["id"] for r in ag), min(r["deger"] for r in ag), max(r["deger"] for r in ag)))
satir("sabit popülasyon bileşeni pozitif hücre sayısı", "#(sabit > 0) / 8", [r["id"] for r in sb], sum(r["deger"] > 0 for r in sb), "%d/8")
satir("sabit popülasyon GA'sı sıfırı dışlayan hücre", "#(GA alt > 0) / 8", [r["id"] for r in sb], sum(r["ga95"][0] > 0 for r in sb), "%d/8")
satir("popülasyon bileşeni negatif hücre sayısı", "#(popülasyon < 0) / 8", [r["id"] for r in po], sum(r["deger"] < 0 for r in po), "%d/8")
tst = [(p_, t_) for (f, _), p_, t_ in zip(hucre, po, tp_) if f == "test"]
satir("testte |popülasyon| > |toplam| olan protokol", "#(|pop| > |toplam|) / 4", [x["id"] for pr in tst for x in pr], sum(abs(a["deger"]) > abs(b["deger"]) for a, b in tst), "%d/4")
pv = bul("H02", metrik="ayristirma_populasyon", bolum="valid", protokol="full")
pt = bul("H02", metrik="ayristirma_populasyon", bolum="test", protokol="full")
satir("popülasyon bileşeni test / valid (full)", "pop_test / pop_valid", [pt["id"], pv["id"]], pt["deger"] / pv["deger"], "×%.2f")
kv = {k: bul("H02", metrik="val_ndcg@10_ornek_ort_kova", kova=k) for k in ["gecmis_le50", "gecmis_51_200", "gecmis_gt200"]}
kt = {k: bul("H02", metrik="test_ndcg@10_ornek_ort_kova", kova=k) for k in ["gecmis_le50", "gecmis_51_200", "gecmis_gt200"]}
satir(">200 kovasının örnek payı, valid", "n_gt200 / 99,416", [kv["gecmis_gt200"]["id"]], 100.0 * kv["gecmis_gt200"]["n_ornek"] / sum(r["n_ornek"] for r in kv.values()), "%%%.1f")
satir(">200 kovasının örnek payı, test", "n_gt200 / 99,416", [kt["gecmis_gt200"]["id"]], 100.0 * kt["gecmis_gt200"]["n_ornek"] / sum(r["n_ornek"] for r in kt.values()), "%%%.1f")
d1v = bul("H02", metrik="fark_ndcg@10_ornek_ort", bolum="valid", protokol="full")
d2t = bul("H02", metrik="fark_ndcg@10_kullanici_ort", bolum="test", protokol="full")
L.append("| P2−P1 full farkının faz/birim aralığı | `Δ_örnek valid … Δ_kullanıcı test` | %s, %s | **%+.4f … %+.4f** |" % (d1v["id"], d2t["id"], d1v["deger"], d2t["deger"]))
L.append("")
L += ["## 3c. D-2 teşhisi (test sonrası, valid)", "", "| ifade | formül | kaynak id | sonuç |", "|---|---|---|---|"]
tb = bul("D2T", metrik="fark_ndcg@10", yontem="T − B", kova="gecmis_gt50")
satir(">50 havuzunda T−B negatif seed sayısı", "#(seed farkı < 0) / 3", [tb["id"]], sum(v < 0 for v in tb["seed_farklari"].values()), "%d/3")
u = bul("D2T", metrik="ndcg@10", yontem="U: L200 kesiksiz", kova="gecmis_gt50")
b = bul("D2T", metrik="ndcg@10", yontem="B: L50 (A100)", kova="gecmis_gt50")
tu = bul("D2T", metrik="fark_ndcg@10", yontem="T − U", kova="gecmis_gt50")
ub = bul("D2T", metrik="fark_ndcg@10", yontem="U − B", kova="gecmis_gt50")
b49 = bul("D2T", metrik="b9_son_sorgu_konum_sayisi", yontem="L50, son-sorgu konumu 49")
c49 = bul("D2T", metrik="b9_son_sorgu_konum_sayisi", yontem="L200, son-sorgu konumu 49")
satir("son-sorgu konumu 49 denetim sayısı oranı L50 / L200", "720,169 / 4,166", [b49["id"], c49["id"]], b49["deger"] / c49["deger"], "×%.0f")
L.append("")

L += ["## 4. Eksik hücreler (`--`) ve nedenleri", "",
      "- **Valid seed-eşli p** yalnız full için raporlanır (H03.md; FRK-037..039; hakem tur 1'de ham değerlerden yeniden hesaplandı, §5). maskeli/pop100/uni100 valid p ön-kayıtlı raporlamada yoktu → Tablo `tab_kol_farklari` `--` ve renk yok. Hakem tur 1 sonrası ham değerlerden hesaplanan değerler FRK-040..048 `p_seed_esli_t_hakem_sonrasi` alanında durur (tabloya girmez; orkestratör kararı, §5c).",
      "- **Valid kullanıcı-düzeyi GA**: maskeli L200−ebeveyn, maskeli L50−ebeveyn ve uni100 L50−ebeveyn için DWS'de yok (hata-analizi-fark.csv yalnız L200_A100_maskeli − L50_A100_maskeli; H03_ikincil uni100 yalnız L200−L50 ve L200−ithal) → `--`.",
      "- **H02 test** (4 protokol): 2026-10-13 ikinci açılışla dolduruldu (H02-017…020 + H02-021…246). Seed-eşli P2−P1 p yok: P1 bu kartın ebeveyni değil, iki farklı değerlendirme kümesi → yalnız bağımsız kullanıcı bootstrap GA (betimsel).",
      "- **H02 valid HR/MRR ayrıştırması**: test-acilis-h02.json'da var, deftere yalnız NDCG@10 ayrıştırması alındı (makale NDCG@10 üzerine kurulu).",
      "- **D2 teşhisinin test karşılığı**: tasarım gereği yok (yalnız valid + sentetik; test sonrası teşhis).",
      "- **Test alt-grup kırılımı** (Şekil 2/3'ün test karşılığı): K5'te `hata_kirilim.py` muadili test için koşulmadı → şekiller yalnız valid (başlıkta yazılı).",
      "- **Ebeveyn T4 eğitim süresi**: makine ölçümü yok (metrics.json null) → yalnız tahmin '5–5.5 sa' (KAY-032), ölçüm gibi sunulmaz.",
      "- **Maskeli valid MRR@10**: maskeli_ozet.json'da yok; build_evidence.py CSV `sira_maskeli`'den hesapladı (NDCG/HR özetle birebir; MRR oranı test-acilis.json merdiven_ek valid ile tutarlı).",
      ""]

# ====================================================================== HAKEM TUR 1
L += ["## 5. Seed-eşli $t$ testi: eşleme tanımı ve ham değerlerle yeniden hesap (hakem R15)", "",
      "**Tanım.** Kol $a$ ve $b$ için seed $s\\in\\{42, 1234, 2020\\}$ başına metrik $M_a(s)$, o seed'in kullanıcı başına sonuç dosyasının "
      "(`preds_test.csv`, `preds_valid.csv`, maskeli için K3.5 maskeli CSV'si) **yuvarlanmamış** ortalamasıdır (6,040 kullanıcı). "
      "Eşli fark $d_s = M_a(s) - M_b(s)$; $t = \\bar d / (s_d/\\sqrt{3})$, serbestlik derecesi 2, iki kuyruklu (`scipy.stats.ttest_rel`). "
      "Eşleme = **aynı seed numarası**. Welch (eşlemesiz) $p$ yalnız eşleme duyarlılığı için ek alan (`p_welch_t`).", "",
      "**Eşlemenin gerekçesi ve sınırı.** (i) Örneklenmiş protokollerde (pop100/uni100) aynı seed üç kolda **aynı negatif çekilişini** verir "
      "(`test-acilis.json` → `negatif[*].test_ayni/valid_ayni` = true, sha256 eşit); bu protokollerde eşleme ortak bir rastgelelik kaynağını "
      "gerçekten paylaştırır. (ii) full/maskeli'de rastgele çekiliş yoktur; eşleme yalnız eğitim seed'ini paylaştırır. RecBole 1.2.1 `SASRec.__init__` "
      "sırası `item_embedding` → `position_embedding` → kodlayıcı katmanları olduğundan, L50 ile L200'de konum tablosunun boyutu farklıdır "
      "(50×64 / 200×64) ve bu noktadan sonraki tüm başlatma çekilişleri ile eğitim akışı ayrışır (kod okuması; koşturularak doğrulanmadı). "
      "Ebeveyn (T4; torch 2.11+cu130) ile L50 (A100) arasında donanım ve yazılım yığını da farklıdır. Bu yüzden full/maskeli'de eşleme "
      "nominaldir; Welch $p$ bu durumda eşit derecede savunulabilir bir alternatiftir. İkisi de $n=3$'te güçsüzdür. "
      "Tablolar ve renk kuralı seed-eşli $p$'yi kullanır (ön-kayıtlı yöntem, karar.md I-6).", "",
      "**Neden değişti.** Önceki $p$ değerleri `.done` damgalarındaki RecBole metriklerinden hesaplanmıştı; RecBole bu metrikleri 4 ondalığa "
      "yuvarlar (|ham − .done| ≤ 5·10⁻⁵). maskeli değerleri zaten yuvarlanmamıştı ve değişmedi.", "",
      "| kayıt | bölüm · protokol · fark · metrik | p (yuvarlanmış) | p (ham) | 3 ondalıkta | Welch p (ham) |", "|---|---|---|---|---|---|"]
pd_ = [r for r in EV if r["id"].startswith("FRK-") and r.get("p_seed_esli_t_yuvarlanmis") is not None]
nd3 = 0
for r in pd_:
    e, y = r["p_seed_esli_t_yuvarlanmis"], r["p_seed_esli_t"]
    deg = round(e, 3) != round(y, 3)
    nd3 += deg
    L.append("| %s | %s · %s · %s · %s | %.4f | %.4f | %s | %.4f |" % (r["id"], r["bolum"], r["protokol"], r["yontem"], r["metrik"][5:], e, y,
                                                                   "**%.3f → %.3f**" % (e, y) if deg else "aynı", r["p_welch_t"]))
kes = [r for r in pd_ if (r["p_seed_esli_t_yuvarlanmis"] < 0.05) != (r["p_seed_esli_t"] < 0.05)]
L += ["", "Özet: %d kayıt yeniden hesaplandı; %d kayıtta $p$ 3 ondalıkta değişti; 0.05 eşiğinin bir yanından öbürüne geçen kayıt: **%d**%s. "
      "Tek seed-eşli $p<0.05$ kaydı yine %s'tür. Welch $p<0.05$ olan kayıtlar (yalnız duyarlılık; metne 'anlamlı' diye girmez): %s." % (
          len(pd_), nd3, len(kes), (" (" + ", ".join(r["id"] for r in kes) + ")") if kes else "",
          ", ".join("%s (%.3f)" % (r["id"], r["p_seed_esli_t"]) for r in pd_ if r["p_seed_esli_t"] < 0.05),
          ", ".join("%s (%.3f)" % (r["id"], r["p_welch_t"]) for r in pd_ if r["p_welch_t"] < 0.05) or "yok"), ""]
L += ["### 5b. D-2 teşhisi (tab_d2) seed-eşli $p$ (yeni, test sonrası, betimsel)", "",
      "| kayıt | fark · kova | Δ | GA | p (seed-eşli) | renk |", "|---|---|---|---|---|---|"]
for r in [r for r in EV if r["id"].startswith("D2T-") and r["metrik"] == "fark_ndcg@10"]:
    g = r["ga95"]
    p = r.get("p_seed_esli_t")
    renk = "nötr (özdeş)" if p is None else ("renkli" if (not (g[0] <= 0 <= g[1]) and p < 0.05) else ("† (yalnız GA)" if not (g[0] <= 0 <= g[1]) else "düz"))
    L.append("| %s | %s · %s | %+.4f | [%+.5f, %+.5f] | %s | %s |" % (r["id"], r["yontem"], r["kova"], r["deger"], g[0], g[1], "--" if p is None else "%.3f" % p, renk))
L += ["", "### 5c. Hakem sonrası hesaplanan, tabloya GİRMEYEN valid $p$ (orkestratör kararı bekliyor)", "",
      "| kayıt | protokol · fark | p (seed-eşli, ham) | Welch p | GA sıfırı dışlıyor mu |", "|---|---|---|---|---|"]
for r in [r for r in EV if r["id"].startswith("FRK-") and "p_seed_esli_t_hakem_sonrasi" in r]:
    g = r.get("ga95")
    L.append("| %s | %s · %s | %.3f | %.3f | %s |" % (r["id"], r["protokol"], r["yontem"], r["p_seed_esli_t_hakem_sonrasi"], r["p_welch_t_hakem_sonrasi"],
                                                 "--" if not g else ("evet" if not (g[0] <= 0 <= g[1]) else "hayır")))
L.append("")

L += ["## 6. H02 ayrıştırması: tanım, uygulama sırası ve ters sıra (hakem R16)", "",
      "**Gösterim.** $\\mathcal U$: P1'in 6,040 kullanıcısı; $\\mathcal U_{P2}\\subset\\mathcal U$: P2 değerlendirme kitlesi (doğrulama 1,135, test 1,206 kullanıcı); "
      "$n_u$: kullanıcı $u$'nun P2'deki örnek sayısı; $m_{P2}(u,i)$: P2 örneği başına metrik (3 seed ortalaması); $M_{P1}(u)$: P1'de kullanıcı başına "
      "metrik (tek hedef, 3 seed ortalaması).", "",
      "- $\\bar M^{\\text{örn}}_{P2} = \\sum_{u}\\sum_{i} m_{P2}(u,i) / \\sum_u n_u$ (RecBole'un resmî değeri)",
      "- $\\bar M^{\\text{kul}}_{P2} = |\\mathcal U_{P2}|^{-1}\\sum_u \\big(n_u^{-1}\\sum_i m_{P2}(u,i)\\big)$",
      "- $\\bar M_{P1}(\\mathcal U_{P2}) = |\\mathcal U_{P2}|^{-1}\\sum_{u\\in\\mathcal U_{P2}} M_{P1}(u)$; "
      "$\\bar M^{w}_{P1}(\\mathcal U_{P2}) = \\sum_{u\\in\\mathcal U_{P2}} n_u M_{P1}(u) / \\sum_u n_u$; $\\bar M_{P1}(\\mathcal U)$ = P1 ana değeri", "",
      "**Sıra 1 (raporlanan, önce ağırlık):** $\\Delta = \\underbrace{(\\bar M^{\\text{örn}}_{P2}-\\bar M^{\\text{kul}}_{P2})}_{\\text{ağırlık}}"
      "+\\underbrace{(\\bar M^{\\text{kul}}_{P2}-\\bar M_{P1}(\\mathcal U_{P2}))}_{\\text{bölme, sabit popülasyon}}"
      "+\\underbrace{(\\bar M_{P1}(\\mathcal U_{P2})-\\bar M_{P1}(\\mathcal U))}_{\\text{popülasyon}}$", "",
      "**Sıra 2 (ters, önce bölme):** $\\Delta = (\\bar M^{\\text{örn}}_{P2}-\\bar M^{w}_{P1}(\\mathcal U_{P2})) + (\\bar M^{w}_{P1}(\\mathcal U_{P2})-\\bar M_{P1}(\\mathcal U_{P2})) "
      "+ (\\bar M_{P1}(\\mathcal U_{P2})-\\bar M_{P1}(\\mathcal U))$", "",
      "Popülasyon bileşeni iki sırada da aynıdır (P2 yalnız $\\mathcal U_{P2}$'de tanımlı olduğundan popülasyon adımı zorunlu olarak son adımdır); "
      "sıraya bağımlılık yalnız ağırlık ile bölme arasındadır. İki sıranın ortalaması (iki etmenli Shapley değeri) ağırlık ve bölme için "
      "`shapley_agirlik` / `shapley_bolme` alanlarındadır. Sabit-popülasyon GA'ları aynı kullanıcılar üzerinde eşli yüzdelik bootstrap "
      "(B=10,000, rng 20261012; sıra 2'de kullanıcı başına $\\sum_i m_{P2} - n_u M_{P1}(u)$ yeniden örneklenir). $\\Delta$'nın kendi GA'sı "
      "bağımsız bootstrap'tır; 1,135 / 1,206 kullanıcının iki kümede ortak olduğu yok sayıldığından ihtiyatlıdır (geniştir). "
      "Sıra 1 değerleri DWS `analiz.py` ile 2·10⁻⁶ içinde yeniden üretildi (`hakem_tur1.py` çapraz denetimi).", "",
      "| faz · protokol | ağırlık (sıra 1) | bölme (sıra 1) [GA] | bölme (sıra 2) [GA] | ağırlık (sıra 2) | Shapley ağırlık / bölme | popülasyon | kayıtlar |",
      "|---|---|---|---|---|---|---|---|"]
ag_ters_neg = ag_isaret_doner = 0
for f in ["valid", "test"]:
    for p in ["full", "maskeli", "pop100", "uni100"]:
        a1 = bul("H02", metrik="ayristirma_agirlik_ornek_vs_kullanici", bolum=f, protokol=p)
        s1 = bul("H02", metrik="ayristirma_bolme_sabit_populasyon", bolum=f, protokol=p)
        s2 = bul("H02", metrik="ayristirma_ters_bolme_sabit_populasyon_ornek_agirlikli", bolum=f, protokol=p)
        a2 = bul("H02", metrik="ayristirma_ters_agirlik_P1", bolum=f, protokol=p)
        po_ = bul("H02", metrik="ayristirma_populasyon", bolum=f, protokol=p)
        ag_ters_neg += a2["deger"] < 0
        ag_isaret_doner += (a1["deger"] > 0) != (a2["deger"] > 0)
        L.append("| %s · %s | %+.4f | %+.4f [%+.4f, %+.4f] | %+.4f [%+.4f, %+.4f] | %+.4f | %+.4f / %+.4f | %+.4f | %s |" % (
            f, p, a1["deger"], s1["deger"], s1["ga95"][0], s1["ga95"][1], s2["deger"], s2["ga95"][0], s2["ga95"][1], a2["deger"],
            a2["shapley_agirlik"], s2["shapley_bolme"], po_["deger"], ", ".join(x["id"] for x in [a1, s1, s2, a2, po_])))
s2l = [bul("H02", metrik="ayristirma_ters_bolme_sabit_populasyon_ornek_agirlikli", bolum=f, protokol=p) for f, p in hucre]
L += ["", "Özet: ağırlık bileşeni sıra 1'de 8/8 hücrede pozitif (§3b), sıra 2'de %d/8 hücrede negatif; işareti sıraya göre dönen hücre **%d/8**. "
      "Sabit-popülasyon (bölme) bileşeni iki sırada da 8/8 pozitif; sıra 2'de GA'sı sıfırı dışlayan hücre %d/8. Yorum: 'ağırlık bileşeni' "
      "ve 'bölme bileşeni' büyüklükleri tek başına raporlanırsa uygulama sırası yazılmalıdır; sıradan bağımsız olan yalnız popülasyon bileşeni "
      "ve toplamdır." % (ag_ters_neg, ag_isaret_doner, sum(r["ga95"][0] > 0 for r in s2l)), ""]

L += ["## 7. Hakem tur 1 için ek türetmeler (R1, R20)", "", "| ifade | formül | kaynak id | sonuç |", "|---|---|---|---|"]
d = bul("FRK", metrik="fark_ndcg@10", yontem="L200 − L50", bolum="test", protokol="full")
tf = bul("MRD", metrik="ndcg@10", yontem=E, bolum="test", protokol="full")      # §3c 'tu' adını D2T için yeniden kullandı → yeniden bağla
tm = bul("MRD", metrik="ndcg@10", yontem=E, bolum="test", protokol="maskeli")
tu = bul("MRD", metrik="ndcg@10", yontem=E, bolum="test", protokol="uni100")
mb = tm["deger"] - tf["deger"]
ub_ = tu["deger"] - tf["deger"]
L.append("| maske basamağı / |Δ_L|, payda kullanıcı GA uçlarında (test) | `(maskeli − full) / |GA uç|` | %s, %s, %s | **×%.1f … ×%.1f** |" % (
    tm["id"], tf["id"], d["id"], mb / abs(d["ga95"][0]), mb / abs(d["ga95"][1])))
L.append("| uni100 basamağı / |Δ_L|, payda kullanıcı GA uçlarında (test) | `(uni100 − full) / |GA uç|` | %s, %s, %s | **×%.0f … ×%.0f** |" % (
    tu["id"], tf["id"], d["id"], ub_ / abs(d["ga95"][0]), ub_ / abs(d["ga95"][1])))
sf = d["seed_farklari_ham"]
L.append("| seed başına |Δ_L| aralığı (test, ham) | `min/maks |d_s|` | %s | **%.4f … %.4f** |" % (d["id"], min(abs(v) for v in sf.values()), max(abs(v) for v in sf.values())))
l6 = bul("LIT", metrik="ndcg@10_full_L200", atif="klenitskiy_2023_dross")
l8 = bul("LIT", metrik="ndcg@10_full_CE_L200", atif="klenitskiy_2023_dross")
satir("literatürde BCE→CE kaybı farkı (Klenitskiy, L=200, full)", "CE − BCE", [l8["id"], l6["id"]], l8["deger"] - l6["deger"], "%+.4f")
l9 = bul("LIT", metrik="ndcg@10_full_sampledCE3000", atif="klenitskiy_2023_dross")
r4 = bul("REP", metrik="lit_aralik_alt")
gen = l9["deger"] - r4["deger"]
satir("tam sıralama literatür aralığının genişliği (0.091–0.1857)", "üst − alt", [l9["id"], r4["id"]], gen, "%.4f")
satir("maske basamağının bu genişliğe oranı (test, ebeveyn)", "(maskeli − full) / genişlik", [tm["id"], tf["id"], l9["id"], r4["id"]], 100 * mb / gen, "%%%.0f")
lt = bul("LIT", metrik="ndcg@10_pm_payi")
tol = bul("REP", metrik="tolerans")
r1 = bul("REP", metrik="val_ndcg@10")
satir("replikasyon toleransı / DuoRec ± payı (ön-kayıtlı gerekçe)", "0.007 / 0.0032", [tol["id"], lt["id"]], tol["deger"] / lt["deger"], "×%.2f")
satir("replikasyon toleransı / ebeveyn seed std (koşum sonrası, yalnız bağlam)", "0.007 / std", [tol["id"], r1["id"]], tol["deger"] / r1["std"], "×%.1f")
L.append("")

# ------------------------------------------------------------------ §8 hakem ek kontrolleri (HKM; hakem sonrası, test sonrası, yalnız valid)
L += ["## 8. Hakem ek kontrolleri (HKM-*; hakem sonrası, test sonrası ek kontrol, yalnız valid)", "",
      "*Kaynak: `evidence/scripts/hakem_ek.py` (DWS `sonuclar/HAKEM_R*.json|csv`, `runs/HAKEM_R*_s*/`). R11, R12, R14 yerel CPU'da "
      "(Colab yerine kullanıcı kararıyla), R9 yerel CPU (ön-kayıtlı), R13 damgasız analiz.*", "",
      "| ifade | formül | kaynak id | sonuç |", "|---|---|---|---|"]
for p_ in ["uni100", "pop100"]:
    o = bul("HKM", metrik="onkayitli_okuma", yontem="HAKEM_R9 %s (6 birincil kova, NDCG@10)" % p_)
    satir("R9 %s mekanik pay aralığı (6 birincil kova)" % p_, "min/maks (beklenen − full)/(gözlenen − full)", [o["id"]] + o["birincil_kayitlar"],
          (o["mekanik_pay_min"], o["mekanik_pay_max"]), "%.3f – %.3f")
    satir("R9 %s en büyük |z| (6 birincil kova)" % p_, "maks |gözlenen − beklenen| / SE", [o["id"]], o["maks_abs_z"], "%.2f")
k = bul("HKM", metrik="r12_kang_ndcg@10")
f = bul("HKM", metrik="r12_kang_eksi_recbole_uni100_ndcg@10", yontem="ebeveyn (T4, L=50), 3 seed ort.")
o = bul("HKM", metrik="r12_oran_kang/full_ndcg@10")
satir("R12 Kang − RecBole uni100 (valid, ebeveyn)", "ort_s(Kang_ort5,s − uni100_ana,s) ± sd", [f["id"]], (f["deger"], f["std"]), "%+.4f ± %.4f")
satir("R12 Kang − RecBole uni100, analitik (iki taraf beklenti)", "ort_s(E_Kang,s − E_uni100,s)", [f["id"]], f["analitik_fark_ort"], "%+.4f")
satir("R12 Kang / full (valid, ebeveyn)", "ort_s(Kang_ort5,s / full_s) ± sd", [o["id"]], (o["deger"], o["std"]), "×%.2f ± %.2f")
mu = bul("MRD", metrik="ndcg@10", yontem=E, bolum="valid", protokol="uni100")
satir("R12 Kang basamağının RecBole uni100'e göre göreli farkı (valid)", "(Kang − uni100) / uni100", [k["id"], mu["id"]],
      100 * (k["deger"] - mu["deger"]) / mu["deger"], "%%%.1f")
for p_ in ["uni100", "pop100"]:
    for m_ in ["ndcg@10", "hit@10"]:
        a_ = bul("HKM", metrik="r11_sd_neg_%s" % m_, protokol=p_)
        b_ = bul("HKM", metrik="r11_sd_model_ana_%s" % m_, protokol=p_)
        c_ = bul("HKM", metrik="r11_oran_sd_neg_sd_model_ana_%s" % m_, protokol=p_)
        satir("R11 %s %s: sd_neg / sd_model_ana" % (p_, m_), "sd_neg / sd_model_ana (N1: ≥ 0.5)", [a_["id"], b_["id"], c_["id"]], c_["deger"], "×%.2f")
d1 = bul("HKM", metrik="r13_D_ndcg@10", yontem="HAKEM_R13 D = Δ(aynı saniye) − Δ(diğer), L200 − L50 (tüm kullanıcılar)")
satir("R13 D (birincil; P−)", "d_aynı saniye − d_diğer; GA bağımsız bootstrap", [d1["id"]], (d1["deger"], d1["ga95"][0], d1["ga95"][1]), "%+.4f [%+.4f, %+.4f]")
L += ["", "**R14 seed-eşli $p$ (kanit-cikarici türetmesi; DWS çıktısında yok).** Her seed $s$ ve kol $x$ için kova ortalaması "
      "$\\bar m_{x,s}=n^{-1}\\sum_u \\mathrm{NDCG@10}(r_{u,x,s})$, $r$ = `runs/HAKEM_R14_s*/r14_kullanici.csv` `sira_<kol>` (yuvarlanmamış). "
      "$p$ = `scipy.stats.ttest_rel` ($\\bar m_{x,\\cdot}$, $\\bar m_{y,\\cdot}$), $n=3$, iki kuyruklu; hakem R15 ile aynı yöntem. "
      "Denetim: seed farkları JSON `seed` listesiyle 6e-7, ortalaması JSON `fark` ile 1e-9 içinde. Renk kuralı (GA sıfırı dışlar ∧ $p<0.05$) "
      "yalnız bu $p$ ile uygulanır; GA'lar DWS'nin kendi bootstrap'ıdır (B=10,000, rng 20261014).", "",
      "| kayıt | karşılaştırma · kova | Δ | GA | p | sınıf (ön-kayıtlı) | renk |", "|---|---|---|---|---|---|---|"]
for r in [r for r in EV if r["id"].startswith("HKM-") and r["metrik"] == "r14_fark_ndcg@10" and r.get("karsilastirma_kodu")]:
    g = r["ga95"]
    p = r["p_seed_esli_t"]
    renk = "renkli" if (not (g[0] <= 0 <= g[1]) and p is not None and p < 0.05) else ("† (yalnız GA)" if not (g[0] <= 0 <= g[1]) else "düz")
    L.append("| %s | %s: %s − %s · %s | %+.4f | [%+.4f, %+.4f] | %s | %s | %s |" % (r["id"], r["karsilastirma_kodu"], r["kol_x"], r["kol_y"], r["kova"],
                                                                              r["deger"], g[0], g[1], "--" if p is None else "%.3f" % p, r["sinif"], renk))
L.append("")
open(os.path.join(MWS, "notes", "derivations.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("yazıldı: notes/derivations.md")
