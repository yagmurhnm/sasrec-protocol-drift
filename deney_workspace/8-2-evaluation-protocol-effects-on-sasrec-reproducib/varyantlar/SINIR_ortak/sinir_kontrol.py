#!/usr/bin/env python3
"""SINIR A1 / A2 / A3: makale sonrası sınırlılık kontrolleri (kullanıcı onayı 2026-10-14). Yerel CPU, EĞİTİM YOK.

Ön-kayıtlar: varyantlar/SINIR_A{1,2,3}/BEKLENTI.md (mühür varyantlar/SINIR_ortak/ONKAYIT_MUHUR.txt, koşumdan önce).
Ortak yardımcılar varyantlar/HAKEM_ortak/ortak.py'den DEĞİŞTİRİLMEDEN içe aktarılır (mühür, izin listeli unpickler,
config denetimi, test_data oluşturulduğu anda silinir). Bu dosya yalnız L50 kolunu KOL sözlüğüne çalışma anında ekler.

  a1 --seed S : ebeveyn + L50 + L200, pop100 + uni100 VALID, negatif seed {S,101,202,303,404} (R11 tanımı).
                Hızlı skor yolu: valid yükleyicisi aynen dolaşılır (negatifler collate'te çekilir), forward kullanıcı
                başına bir kez, skor = mul(seq_output, item_emb).sum(1) (SASRec.predict ile aynı işlem).
                Kimlik: ebeveyn 5 çekilişte R11 kullanıcı sırasıyla birebir; L50/L200 ana çekiliş preds_valid ile birebir;
                negatif parmak izi üç kolda ve R11'de aynı.
  a2 --seed S : TEST alt grup kırılımı, YALNIZ mevcut runs/*-test_*/preds_test.csv okunur (yeni test çağrısı yok,
                model yüklenmez); valid yan yana. KEŞİFSEL, TEST SONRASI.
  a3 --seed S : ebeveyn, full + maskeli VALID; P1-f32 (RecBole) ve P1-ham (ham saniye, eşitlikte dosya sırası) valid
                hedefleri/girdileri. Kimlik: P1-f32 girdi = RecBole girdisi, sıra = preds_valid / maskeli csv birebir.
  birlestir --kontrol A1|A2|A3 : runs/SINIR_* → sonuclar/SINIR_A*.json + csv (ön-kayıtlı okuma).
Ortak bayraklar: --cihaz cpu, --duman N (ilk N kullanıcı; 4-hane kimliği atlanır; duman çıktısı runs/'a YAZILMAZ).
Çıkış: 0 · 3 mühür · 4 pickle · 5 cihaz · 6 config · 8 tanım/girdi uyuşmazlığı · 9 kimlik tutmadı.
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gzip  # noqa: F401
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

_BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(_BURASI.parent / "HAKEM_ortak"))
import ortak  # noqa: E402
from ortak import WS, REF, SEEDLER, Dur, ndcg_v, sha256  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

# L50 kolu (H03 A100 L=50 yeniden eğitimi): ortak.py'ye dokunmadan çalışma anında eklenir.
ortak.KOL["L50"] = (lambda s: f"ckpt/baseline_L50_tam_s{s}/SASRec-best.pth", "sonuclar/muhurlu/H03_MUHUR.json",
                    lambda s: f"ckpt/baseline_L50_tam_s{s}/SASRec-best.pth",
                    lambda s: ("json", f"runs/baseline_L50_tam_s{s}/h03_ayrinti.json", None))

NEG_EK = (101, 202, 303, 404)
KOLLAR = ("ebeveyn", "L50", "L200")
KARS = (("L200", "L50"), ("L200", "ebeveyn"), ("L50", "ebeveyn"))
PROT_ORN = ("pop100", "uni100")
ETIKET = "makale sonrası sınırlılık kontrolü"
B_BOOT = 10000


def neg_seedleri(s):
    return (s,) + NEG_EK


def onkayit(k):
    p = WS / f"varyantlar/SINIR_{k}/BEKLENTI.md"
    muhur = (WS / "varyantlar/SINIR_ortak/ONKAYIT_MUHUR.txt").read_text(encoding="utf-8")
    g = sha256(p)
    return {"dosya": str(p.relative_to(WS)), "sha256": g, "muhurle_esit": g in muhur}


def baslik(k, a):
    return {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kontrol": f"SINIR_{k}",
            "seed": a.seed, "etiket": ETIKET, "duman": a.duman, "cihaz_istenen": a.cihaz, "onkayit": onkayit(k),
            "betik_sha256": sha256(Path(__file__).resolve()), "ortak_sha256": sha256(Path(ortak.__file__).resolve())}


def yaz_json(p, d):
    Path(p).write_text(json.dumps(ortak.jsonable(d), ensure_ascii=False, indent=2), encoding="utf-8")


def std_metrik(cihaz_not, param, sure, ek):
    m = {"egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
         "cihaz": f"{ortak.cihaz_adi()} — yalnız çıkarım ({cihaz_not})", "param_sayisi": param,
         "degerlendirme_sure_sn": round(sure, 2)}
    m.update(ek)
    return m


def kova3(n):
    n = np.asarray(n)
    return np.select([n <= 50, n <= 200], ["gecmis_le50", "gecmis_51_200"], "gecmis_gt200")


# ============================================================================================================ A1
def a1_gecis(ctx, n_sinir):
    """Valid örneklenmiş geçiş, hızlı skor yolu. Dönüş: [(u, sıra, eşit, aday)], negatif sha256 (R11 tanımı)."""
    iid, uid = ctx.iid_f, ctx.uid_f
    emb = ctx.model.item_embedding
    kayit = []
    h = hashlib.sha256()
    with torch.no_grad():
        for batch in ctx.valid_data:
            inter, row_idx, pos_u, pos_i = batch
            n_u = int(pos_u[-1]) + 1
            idx = torch.arange(len(row_idx))
            ilk = torch.stack([idx[row_idx == j][0] for j in range(n_u)])
            so = ctx.model.forward(inter[ctx.SEQ][ilk], inter[ctx.SEQL][ilk])
            items = inter[iid]
            satir = torch.mul(so[row_idx], emb(items)).sum(dim=1)
            scores = torch.full((n_u, ctx.item_num), -np.inf)
            scores[row_idx, items] = satir
            sc = scores[pos_u]
            hd = sc[torch.arange(len(pos_u)), pos_i]
            ust = (sc > hd.unsqueeze(1)).sum(1)
            esit = (sc == hd.unsqueeze(1)).sum(1) - 1
            aday = torch.isfinite(sc).sum(1)
            uids = inter[uid][ilk]
            for j in range(len(pos_u)):
                blok = items[row_idx == j].numpy()
                if int(blok[0]) != int(pos_i[j]):
                    raise Dur(8, "pozitif blok başında değil")
                h.update(blok[1:].astype(np.int64).tobytes())
                kayit.append((int(uids[j]), int(ust[j]), int(esit[j]), int(aday[j])))
            if n_sinir and len(kayit) >= n_sinir:
                break
    if n_sinir:
        kayit = kayit[:n_sinir]
    return kayit, h.hexdigest()


def cmd_a1(a):
    from recbole.utils import init_seed
    t_bas = time.time()
    rd = Path(a.out).resolve().parent
    kayit = baslik("A1", a)
    if not kayit["onkayit"]["muhurle_esit"]:
        print("[a1] DUR: BEKLENTI.md sha256 mühürle eşleşmiyor", flush=True)
        return 9
    hucre, kim, param, muhur, tablar = [], {}, {}, {}, {}
    r11h = pd.read_csv(REF / f"runs/HAKEM_R11_s{a.seed}/r11_hucre.csv")
    try:
        for prot in PROT_ORN:
            r11k = pd.read_csv(REF / f"runs/HAKEM_R11_s{a.seed}/r11_kullanici_{prot}.csv.gz",
                               dtype={"user_id": str}).set_index("user_id")
            tab = None
            for kol in KOLLAR:
                ctx = ortak.kur(kol, a.seed, prot, rd / f"_{kol}_{prot}", a.cihaz)
                muhur[kol] = ctx.muhur
                param[kol] = int(sum(p.numel() for p in ctx.model.parameters()))
                kayit[f"config_farki_{kol}_{prot}"] = ctx.config_farki
                kayit[f"L_{kol}"] = ctx.L
                for sn in neg_seedleri(a.seed):
                    init_seed(sn, True)
                    t0 = time.time()
                    kay, neg_sha = a1_gecis(ctx, a.duman)
                    sure = time.time() - t0
                    arr = np.array([k[1:] for k in kay], dtype=np.int64)
                    tok = [ctx.dataset.id2token(ctx.uid_f, k[0]) for k in kay]
                    if tab is None:
                        tab = pd.DataFrame({"user_id": tok})
                    elif list(tab["user_id"]) != tok:
                        raise Dur(8, f"kullanıcı sırası kollar arasında farklı ({kol}, n{sn})")
                    r = arr[:, 0]
                    tab[f"sira_{kol}_n{sn}"] = r
                    c = {"kol": kol, "protokol": prot, "neg_seed": sn, "ana": sn == a.seed, "n": len(r),
                         "ndcg@10": float(ndcg_v(r).mean()), "hit@10": float((r < 10).mean()),
                         "aday_ort": float(arr[:, 2].mean()), "esitli_kullanici": int((arr[:, 1] > 0).sum()),
                         "neg_sha256": neg_sha, "sure_sn": round(sure, 2)}
                    hucre.append(c)
                    print(f"[a1] s{a.seed} {prot} {kol:<7} n{sn}: NDCG {c['ndcg@10']:.4f} HR {c['hit@10']:.4f} "
                          f"({sure:.1f}s, n={len(r)})", flush=True)
                del ctx
                shutil.rmtree(rd / f"_{kol}_{prot}", ignore_errors=True)
            # ---------------- kimlik
            k = {}
            # K1: ebeveyn 5 çekilişte R11 ile birebir
            rr = r11k.loc[tab["user_id"]]
            k1 = {f"n{sn}": int((rr[f"sira_n{sn}"].values != tab[f"sira_ebeveyn_n{sn}"].values).sum())
                  for sn in neg_seedleri(a.seed)}
            k["K1_ebeveyn_R11_sira_farkli"] = k1
            ana_ref = ortak.ref_metrics(f"h01a3_{prot}_s{a.seed}")
            e_ana = [c for c in hucre if c["kol"] == "ebeveyn" and c["protokol"] == prot and c["ana"]][0]
            k1_ok = all(v == 0 for v in k1.values())
            if not a.duman:
                k["K1_ebeveyn_4hane"] = [round(e_ana["ndcg@10"], 4) == ana_ref["val_ndcg@10"],
                                         round(e_ana["hit@10"], 4) == ana_ref["val_hit@10"]]
                k1_ok = k1_ok and all(k["K1_ebeveyn_4hane"])
            # K2: L50 / L200 ana çekiliş preds_valid ile birebir
            k2_ok = True
            for kol, run in (("L50", f"baseline_L50_{prot}_s{a.seed}"), ("L200", f"H03_len200_{prot}_s{a.seed}")):
                ref = ortak.ref_preds(run)
                fark = int((ref.loc[tab["user_id"], "sira_0"].values != tab[f"sira_{kol}_n{a.seed}"].values).sum())
                d = {"sira_farkli": fark}
                ok = fark == 0
                if not a.duman:
                    rm = ortak.ref_metrics(run)
                    c = [c for c in hucre if c["kol"] == kol and c["protokol"] == prot and c["ana"]][0]
                    d["4hane"] = [round(c["ndcg@10"], 4) == rm["val_ndcg@10"], round(c["hit@10"], 4) == rm["val_hit@10"]]
                    d["ref"] = [rm["val_ndcg@10"], rm["val_hit@10"]]
                    ok = ok and all(d["4hane"])
                d["gecti"] = ok
                k[f"K2_{kol}"] = d
                k2_ok = k2_ok and ok
            # K3: negatif parmak izi üç kolda aynı ve R11 ile aynı (duman'da R11 karşılaştırması atlanır: alt küme)
            k3 = {}
            for sn in neg_seedleri(a.seed):
                sh = {c["kol"]: c["neg_sha256"] for c in hucre if c["protokol"] == prot and c["neg_seed"] == sn}
                r11s = r11h[(r11h.protokol == prot) & (r11h.neg_seed == sn)]["neg_sha256"].iloc[0]
                k3[f"n{sn}"] = {"kollar_ayni": len(set(sh.values())) == 1,
                                "R11_ile_ayni": (sh["ebeveyn"] == r11s) if not a.duman else None}
            k["K3_negatif"] = k3
            k3_ok = all(v["kollar_ayni"] and (v["R11_ile_ayni"] in (True, None)) for v in k3.values())
            k["gecti"] = bool(k1_ok and k2_ok and k3_ok)
            kim[prot] = k
            print(f"[a1] kimlik {prot}: K1 {k1_ok} (R11 sıra farkı {sum(k1.values())}), K2 {k2_ok}, K3 {k3_ok} → "
                  f"{'GEÇTİ' if k['gecti'] else 'TUTMADI'}", flush=True)
            if not (k1_ok and k2_ok):
                kayit.update({"kimlik": kim, "hucre": hucre})
                yaz_json(rd / "a1_tani.json", kayit)
                return 9
            if not k3_ok:
                kayit.update({"kimlik": kim, "hucre": hucre})
                yaz_json(rd / "a1_tani.json", kayit)
                return 8
            gl = ortak.ref_preds(f"baseline_L50_tam_s{a.seed}").loc[tab["user_id"], "gecmis_uzunlugu"].values
            tab.insert(1, "gecmis_uzunlugu", gl)
            tab.to_csv(rd / f"a1_kullanici_{prot}.csv.gz", index=False, compression="gzip")
            tablar[prot] = tab
    except Dur as e:
        print(f"[a1] DUR rc={e.rc}: {e}", flush=True)
        return e.rc
    pd.DataFrame(hucre).to_csv(rd / "a1_hucre.csv", index=False, float_format="%.8f")
    kayit.update({"kimlik": kim, "muhur": muhur, "param_sayisi": param, "hucre": hucre, "ortam": ortak.ortam(),
                  "skor_yolu": "hızlı: yükleyici aynen dolaşılır; forward kullanıcı başına bir kez; mul(seq_output, item_emb).sum(1)",
                  "toplam_sn": round(time.time() - t_bas, 1)})
    yaz_json(rd / "a1_tani.json", kayit)
    ek = {"sinir_a1_kimlik_gecti": 1, "duman_n": a.duman, "param_sayisi_kol": param}
    H = pd.DataFrame(hucre)
    alt = {}
    for prot in PROT_ORN:
        tab = tablar[prot]
        kv = kova3(tab["gecmis_uzunlugu"].values)
        for met in ("ndcg@10", "hit@10"):
            for kol in KOLLAR:
                v = H[(H.protokol == prot) & (H.kol == kol)][met].values
                ek[f"sinir_a1_{prot}_{kol}_{met}_ort5"] = float(v.mean())
                ek[f"sinir_a1_{prot}_{kol}_{met}_sd5"] = float(v.std(ddof=1))
            for x, y in KARS:
                dx = H[(H.protokol == prot) & (H.kol == x)][met].values - H[(H.protokol == prot) & (H.kol == y)][met].values
                ek[f"sinir_a1_{prot}_{x}-{y}_{met}_ort5"] = float(dx.mean())
                ek[f"sinir_a1_{prot}_{x}-{y}_{met}_sd5"] = float(dx.std(ddof=1))
                ek[f"sinir_a1_{prot}_{x}-{y}_{met}_ana"] = float(dx[0])
        for kol in KOLLAR:
            nd = np.mean([ndcg_v(tab[f"sira_{kol}_n{sn}"].values) for sn in neg_seedleri(a.seed)], 0)
            for g in ("gecmis_le50", "gecmis_51_200", "gecmis_gt200"):
                alt[f"{prot}_{kol}_ndcg@10_ort5_{g}"] = round(float(nd[kv == g].mean()), 6)
    for g in ("gecmis_le50", "gecmis_51_200", "gecmis_gt200"):
        alt[f"n_{g}"] = int((kova3(tablar["uni100"]["gecmis_uzunlugu"].values) == g).sum())
    ek["alt_grup"] = alt
    yaz_json(a.out, std_metrik("SINIR A1", param["ebeveyn"], float(H["sure_sn"].sum()), ek))
    return 0


# ============================================================================================================ A2
TEST_KOL = {"ebeveyn": "baseline_ithal", "L50": "baseline_L50", "L200": "H03_len200"}
PROT4 = ("full", "maskeli", "pop100", "uni100")
GRUPLAR = ("tumu", "head", "torso", "tail", "gecmis_le50", "gecmis_51_200", "gecmis_gt200")


def k35_veri():
    """K3.5 tanımı (hata_kirilim.py veri()/kademe_esik() ile aynı): P1 float32 sırası, train = son 2 hariç."""
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t")
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    df["konum"] = df.groupby("user_id").cumcount()
    df["n"] = df.groupby("user_id")["item_id"].transform("size")
    tr = df[df["konum"] < df["n"] - 2]
    va = df[df["konum"] == df["n"] - 2].set_index("user_id")
    te = df[df["konum"] == df["n"] - 1].set_index("user_id")
    pop = tr["item_id"].value_counts()
    s = pop.sort_values(ascending=False)
    n = len(s)
    head = set(s.index[: int(round(0.2 * n))])
    torso = set(s.index[int(round(0.2 * n)): int(round(0.5 * n))])
    glen = tr.groupby("user_id").size()
    return va, te, pop, head, torso, glen


def kademe(i, head, torso):
    return "head" if i in head else ("torso" if i in torso else "tail")


def valid_kaynak(kol, prot, s):
    run = {"ebeveyn": {"full": f"baseline_ithal_s{s}", "pop100": f"h01a3_pop100_s{s}", "uni100": f"h01a3_uni100_s{s}"},
           "L50": {"full": f"baseline_L50_tam_s{s}", "pop100": f"baseline_L50_pop100_s{s}", "uni100": f"baseline_L50_uni100_s{s}"},
           "L200": {"full": f"H03_len200_tam_s{s}", "pop100": f"H03_len200_pop100_s{s}", "uni100": f"H03_len200_uni100_s{s}"}}
    mrun = {"ebeveyn": f"baseline_ithal_s{s}", "L50": f"baseline_L50_tam_s{s}", "L200": f"H03_len200_tam_s{s}"}[kol]
    if prot == "maskeli":
        return "maskeli", mrun
    return "preds", run[kol][prot]


def cmd_a2(a):
    t_bas = time.time()
    rd = Path(a.out).resolve().parent
    kayit = baslik("A2", a)
    kayit["etiket"] = ETIKET + "; KEŞİFSEL, TEST SONRASI; yeni test çağrısı yok, yalnız mevcut preds_test.csv"
    if not kayit["onkayit"]["muhurle_esit"]:
        print("[a2] DUR: BEKLENTI.md sha256 mühürle eşleşmiyor", flush=True)
        return 9
    va, te, pop, head, torso, glen = k35_veri()
    users = va.index.sort_values()
    U = pd.DataFrame(index=users)
    U["valid_hedef"] = va.loc[users, "item_id"].values
    U["test_hedef"] = te.loc[users, "item_id"].values
    U["gecmis_uzunlugu"] = glen.loc[users].values
    U["kademe_valid"] = [kademe(i, head, torso) for i in U["valid_hedef"]]
    U["kademe_test"] = [kademe(i, head, torso) for i in U["test_hedef"]]
    U["kova"] = kova3(U["gecmis_uzunlugu"].values)
    kim = {"kademe_kume": [len(head), len(torso), int(len(pop) - len(head) - len(torso))],
           "valid_kademe_dagilim": U["kademe_valid"].value_counts().reindex(["head", "torso", "tail"]).tolist(),
           "test_kademe_dagilim": U["kademe_test"].value_counts().reindex(["head", "torso", "tail"]).tolist(),
           "kova_dagilim": U["kova"].value_counts().reindex(["gecmis_le50", "gecmis_51_200", "gecmis_gt200"]).tolist(),
           "test_train_disi_hedef": int((~U["test_hedef"].isin(pop.index)).sum())}
    ok = (kim["kademe_kume"] == [741, 1111, 1853] and kim["valid_kademe_dagilim"] == [3738, 1699, 603]
          and kim["kova_dagilim"] == [1874, 2605, 1561])
    dosya_kim = {}
    sira = {}
    for kol, tk in TEST_KOL.items():
        for prot in PROT4:
            # ---------- test
            run = f"{tk}-test_{prot}_s{a.seed}"
            p = pd.read_csv(REF / "runs" / run / "preds_test.csv").set_index("user_id").loc[users]
            m = ortak.ref_metrics(run)
            r = p["sira_0"].values
            nd = ndcg_v(r)
            d = {"hedef_esit": bool((p["hedef_item_id"].values == U["test_hedef"].values).all()),
                 "gecmis_esit": bool((p["train_gecmis_uzunlugu"].values == U["gecmis_uzunlugu"].values).all()),
                 "ndcg_kb": abs(float(nd.mean()) - m["test_ndcg@10_kullanici_bazli"]) <= 1e-6,
                 "alt_grup": all(abs(float(nd[U["kova"].values == g].mean()) - m["alt_grup"][f"test_ndcg@10_{g}"]) <= 1e-6
                                 for g in ("gecmis_le50", "gecmis_51_200", "gecmis_gt200"))}
            d["gecti"] = all(d.values())
            dosya_kim[run] = d
            sira[(kol, prot, "test")] = r
            # ---------- valid
            tur, vrun = valid_kaynak(kol, prot, a.seed)
            if tur == "maskeli":
                q = pd.read_csv(REF / f"sonuclar/hata-analizi-betik/cikti/maskeli_{vrun}.csv").set_index("user_id").loc[users]
                rv = q["sira_maskeli"].values
                mo = json.loads((REF / "sonuclar/hata-analizi-betik/cikti/maskeli_ozet.json").read_text(encoding="utf-8"))[vrun]
                dv = {"hedef_esit": bool((q["hedef_item_id"].values == U["valid_hedef"].values).all()),
                      "ndcg": abs(float(ndcg_v(rv).mean()) - mo["ndcg_maskeli"]) <= 1e-9}
            else:
                q = pd.read_csv(REF / "runs" / vrun / "preds_valid.csv").set_index("user_id").loc[users]
                rv = q["sira_0"].values
                mv = ortak.ref_metrics(vrun)
                dv = {"hedef_esit": bool((q["hedef_item_id"].values == U["valid_hedef"].values).all()),
                      "ndcg_4hane": round(float(ndcg_v(rv).mean()), 4) == mv["val_ndcg@10"]}
            dv["gecti"] = all(dv.values())
            dosya_kim[f"valid:{vrun}:{prot}"] = dv
            sira[(kol, prot, "valid")] = rv
    ok = ok and all(v["gecti"] for v in dosya_kim.values())
    kim["dosya"] = dosya_kim
    kim["gecti"] = bool(ok)
    kayit["kimlik"] = kim
    print(f"[a2] kimlik: kademe {kim['kademe_kume']} valid {kim['valid_kademe_dagilim']} test {kim['test_kademe_dagilim']} "
          f"kova {kim['kova_dagilim']}; dosya {sum(v['gecti'] for v in dosya_kim.values())}/{len(dosya_kim)} → "
          f"{'GEÇTİ' if ok else 'TUTMADI'}", flush=True)
    if not ok:
        yaz_json(rd / "a2_tani.json", kayit)
        return 9
    out = U.reset_index().rename(columns={"index": "user_id"})
    for (kol, prot, bol), r in sira.items():
        out[f"sira_{kol}_{prot}_{bol}"] = r
    out.to_csv(rd / "a2_kullanici.csv.gz", index=False, compression="gzip")
    ek = {"sinir_a2_kimlik_gecti": 1, "duman_n": 0}
    alt = {}
    for (kol, prot, bol), r in sira.items():
        nd = ndcg_v(r)
        kad = U[f"kademe_{bol}"].values
        for g in GRUPLAR:
            msk = np.ones(len(r), bool) if g == "tumu" else (kad == g if g in ("head", "torso", "tail") else U["kova"].values == g)
            alt[f"{bol}_{kol}_{prot}_ndcg@10_{g}"] = round(float(nd[msk].mean()), 6)
            alt[f"{bol}_{kol}_{prot}_hit@10_{g}"] = round(float((r[msk] < 10).mean()), 6)
            if kol == "ebeveyn" and prot == "full":
                alt[f"n_{bol}_{g}"] = int(msk.sum())
    ek["alt_grup"] = alt
    kayit.update({"ortam": ortak.ortam(), "toplam_sn": round(time.time() - t_bas, 1)})
    yaz_json(rd / "a2_tani.json", kayit)
    yaz_json(a.out, std_metrik("SINIR A2, model yüklenmedi; mevcut preds_test.csv okundu", None, time.time() - t_bas, ek))
    return 0


# ============================================================================================================ A3
def siralar(ctx):
    """user iç id -> (f32 sırası, ham sırası) iç öğe kimlikleri."""
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", dtype={0: str, 1: str, 3: np.int64})
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["ts32"] = df["timestamp"].astype(np.float32)
    df["sira"] = np.arange(len(df))
    df["iid"] = np.asarray(ctx.dataset.token2id(ctx.iid_f, df["item_id"].tolist()), dtype=np.int64)
    f32 = df.sort_values(["user_id", "ts32", "sira"], kind="mergesort")
    ham = df.sort_values(["user_id", "timestamp", "sira"], kind="mergesort")
    o32 = {u: g["iid"].values for u, g in f32.groupby("user_id", sort=False)}
    oh = {u: g["iid"].values for u, g in ham.groupby("user_id", sort=False)}
    out = {}
    for u in o32:
        out[int(ctx.dataset.token2id(ctx.uid_f, u))] = (o32[u], oh[u])
    return out


def cmd_a3(a):
    from recbole.data.interaction import Interaction
    t_bas = time.time()
    rd = Path(a.out).resolve().parent
    kayit = baslik("A3", a)
    if not kayit["onkayit"]["muhurle_esit"]:
        print("[a3] DUR: BEKLENTI.md sha256 mühürle eşleşmiyor", flush=True)
        return 9
    try:
        ctx = ortak.kur("ebeveyn", a.seed, "full", rd, a.cihaz)
    except Dur as e:
        print(f"[a3] DUR rc={e.rc}: {e}", flush=True)
        return e.rc
    kayit.update({"muhur": ctx.muhur, "config_farki": ctx.config_farki})
    L, SEQ, SEQL = ctx.L, ctx.SEQ, ctx.SEQL
    S = siralar(ctx)
    satir = []
    girdi_hata = []
    t0 = time.time()
    with torch.no_grad():
        for batch in ctx.valid_data:
            inter, hist, pos_u, pos_i = batch
            if hist is not None:
                raise Dur(8, "history_index None değil (maskesiz config bekleniyordu)")
            uids = inter[ctx.uid_f][pos_u].tolist()
            seqs, lens = inter[SEQ][pos_u], inter[SEQL][pos_u]
            W = seqs.size(1)
            s_ham = torch.zeros_like(seqs)
            l_ham = torch.zeros_like(lens)
            t_ham = torch.zeros_like(pos_i)
            bilgi = []
            for j, u in enumerate(uids):
                o32, oh = S[u]
                g32, gh = o32[:-2], oh[:-2]
                i32, ih = g32[-L:], gh[-L:]
                # kimlik: kurulan P1-f32 girdisi ve hedefi = RecBole
                if not (int(lens[j]) == len(i32) and np.array_equal(seqs[j][:len(i32)].numpy(), i32)
                        and bool((seqs[j][len(i32):] == 0).all()) and int(pos_i[j]) == int(o32[-2])):
                    girdi_hata.append(u)
                s_ham[j, :len(ih)] = torch.as_tensor(ih)
                l_ham[j] = len(ih)
                t_ham[j] = int(oh[-2])
                set32 = set(g32.tolist())
                bilgi.append({"u": u, "h32": int(o32[-2]), "hh": int(oh[-2]), "test32": int(o32[-1]),
                              "sizintili": int(oh[-2] != o32[-2] and int(oh[-2]) in set32),
                              "girdi_degisen": int(not np.array_equal(i32, ih)), "gecmis_uzunlugu": len(g32),
                              "g32": g32, "gh": gh})
            _, sc32, _, _ = ctx.trainer._full_sort_batch_eval(batch)
            i2 = Interaction({k: inter[k] for k in inter.columns})
            i2[SEQ] = s_ham
            i2[SEQL] = l_ham
            _, sch, _, _ = ctx.trainer._full_sort_batch_eval((i2, None, pos_u, t_ham))
            sc32, sch = sc32[pos_u].float().numpy(), sch[pos_u].float().numpy()
            for j, b in enumerate(bilgi):
                for ad, sc, t, g in (("f32", sc32[j], b["h32"], b["g32"]), ("ham", sch[j], b["hh"], b["gh"])):
                    hd = sc[t]
                    ust = sc > hd
                    b[f"sira_full_{ad}"] = int(ust.sum())
                    m = np.zeros(ctx.item_num, dtype=bool)
                    m[g] = True
                    m[0] = True
                    m[t] = False
                    b[f"sira_maskeli_{ad}"] = int((ust & ~m).sum())
                del b["g32"], b["gh"]
                satir.append(b)
            if a.duman and len(satir) >= a.duman:
                break
    gecis = time.time() - t0
    if girdi_hata:
        print(f"[a3] DUR: {len(girdi_hata)} kullanıcıda kurulan P1-f32 girdisi RecBole'dan farklı, ilk {girdi_hata[:5]}", flush=True)
        kayit["girdi_hata"] = girdi_hata[:50]
        yaz_json(rd / "a3_tani.json", kayit)
        return 9
    n = a.duman or len(satir)
    T = pd.DataFrame(satir[:n])
    T.insert(0, "user_id", [ctx.dataset.id2token(ctx.uid_f, u) for u in T["u"]])
    for c in ("h32", "hh", "test32"):
        T[c] = [ctx.dataset.id2token(ctx.iid_f, i) for i in T[c]]
    T = T.drop(columns=["u"]).rename(columns={"h32": "hedef_f32", "hh": "hedef_ham", "test32": "test_hedef_f32"})
    T["degisen"] = (T["hedef_f32"] != T["hedef_ham"]).astype(int)
    T["hedef_ham_test_f32"] = (T["hedef_ham"] == T["test_hedef_f32"]).astype(int)
    # ---------------- kimlik
    ref = ortak.ref_preds(f"baseline_ithal_s{a.seed}").loc[T["user_id"]]
    mk = pd.read_csv(REF / f"sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s{a.seed}.csv",
                     dtype={"user_id": str}).set_index("user_id").loc[T["user_id"]]
    kim = {"girdi_f32_recbole_ile_ayni": True,
           "hedef_f32_preds_ile_ayni": bool((ref["hedef_item_id"].astype(str).values == T["hedef_f32"].values).all()),
           "full_sira_farkli": int((ref["sira_0"].values != T["sira_full_f32"].values).sum()),
           "maskeli_sira_farkli": int((mk["sira_maskeli"].values != T["sira_maskeli_f32"].values).sum())}
    if not a.duman:
        rm = ortak.ref_metrics(f"baseline_ithal_s{a.seed}")
        kim["full_4hane"] = round(float(ndcg_v(T["sira_full_f32"].values).mean()), 4) == rm["val_ndcg@10"]
        mo = json.loads((REF / "sonuclar/hata-analizi-betik/cikti/maskeli_ozet.json").read_text(encoding="utf-8"))[f"baseline_ithal_s{a.seed}"]
        kim["maskeli_ndcg_esit"] = abs(float(ndcg_v(T["sira_maskeli_f32"].values).mean()) - mo["ndcg_maskeli"]) <= 1e-9
    kim["gecti"] = bool(kim["hedef_f32_preds_ile_ayni"] and kim["full_sira_farkli"] == 0 and kim["maskeli_sira_farkli"] == 0
                        and kim.get("full_4hane", True) and kim.get("maskeli_ndcg_esit", True))
    kim["degisen_n"] = int(T["degisen"].sum())
    kim["degisen_1978"] = (kim["degisen_n"] == 1978) if not a.duman else None
    kayit["kimlik"] = kim
    print(f"[a3] kimlik: full sıra farkı {kim['full_sira_farkli']}, maskeli sıra farkı {kim['maskeli_sira_farkli']}, "
          f"değişen {kim['degisen_n']} → {'GEÇTİ' if kim['gecti'] else 'TUTMADI'}", flush=True)
    if not kim["gecti"]:
        yaz_json(rd / "a3_tani.json", kayit)
        return 9
    if kim["degisen_1978"] is False:
        yaz_json(rd / "a3_tani.json", kayit)
        return 8
    T.to_csv(rd / "a3_kullanici.csv.gz", index=False, compression="gzip")
    kumeler = a3_kumeler(T)
    ek = {"sinir_a3_kimlik_gecti": 1, "duman_n": a.duman, "sinir_a3_degisen_n": kim["degisen_n"],
          "sinir_a3_sizintili_n": int(T["sizintili"].sum()), "sinir_a3_hedef_ham_test_f32_n": int(T["hedef_ham_test_f32"].sum()),
          "sinir_a3_girdi_degisen_hedef_ayni_n": int(((T["degisen"] == 0) & (T["girdi_degisen"] == 1)).sum())}
    for kume, msk in kumeler.items():
        ek[f"sinir_a3_n_{kume}"] = int(msk.sum())
        for prot in ("full", "maskeli"):
            for ad in ("f32", "ham"):
                r = T[f"sira_{prot}_{ad}"].values[msk]
                ek[f"sinir_a3_{kume}_{prot}_{ad}_ndcg@10"] = float(ndcg_v(r).mean()) if len(r) else None
                ek[f"sinir_a3_{kume}_{prot}_{ad}_hit@10"] = float((r < 10).mean()) if len(r) else None
    alt = {}
    kv = kova3(T["gecmis_uzunlugu"].values)
    for g in ("gecmis_le50", "gecmis_51_200", "gecmis_gt200"):
        for ad in ("f32", "ham"):
            alt[f"full_{ad}_ndcg@10_{g}"] = round(float(ndcg_v(T[f"sira_full_{ad}"].values[kv == g]).mean()), 6)
        alt[f"n_{g}"] = int((kv == g).sum())
    ek["alt_grup"] = alt
    kayit.update({"ortam": ortak.ortam(), "sure": {"veri_sn": ctx.veri_sn, "gecis_sn": round(gecis, 1),
                                                   "toplam_sn": round(time.time() - t_bas, 1)}})
    yaz_json(rd / "a3_tani.json", kayit)
    yaz_json(a.out, std_metrik("SINIR A3", int(sum(p.numel() for p in ctx.model.parameters())), gecis, ek))
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    return 0


def a3_kumeler(T):
    d, s = T["degisen"].values == 1, T["sizintili"].values == 1
    return {"S1_tumu": np.ones(len(T), bool), "S2_tumu_sizintisiz": ~s, "S3_degisen": d, "S4_degisen_sizintisiz": d & ~s,
            "S5_degisen_sizintili": d & s, "S6_hedef_ayni": ~d}


# ============================================================================================================ birleştir
def biten(run_ad):
    out = []
    for s in SEEDLER:
        d = WS / "runs" / run_ad.format(s=s) / ".done"
        if d.exists() and json.loads(d.read_text(encoding="utf-8")).get("rc") == 0:
            out.append(s)
    return out


def sinif(dd, g):
    if abs(dd) >= 0.003 and (g[0] > 0 or g[1] < 0):
        return "belirgin"
    if g[0] > -0.003 and g[1] < 0.003:
        return "fark yok"
    return "belirsiz"


def iki_yonlu(E):
    r_, c_ = E.shape
    gm = E.mean()
    ms_m = c_ * ((E.mean(1) - gm) ** 2).sum() / (r_ - 1)
    ms_n = r_ * ((E.mean(0) - gm) ** 2).sum() / (c_ - 1)
    res = E - E.mean(1, keepdims=True) - E.mean(0, keepdims=True) + gm
    ms_r = (res ** 2).sum() / ((r_ - 1) * (c_ - 1))
    return {"MS_model": float(ms_m), "MS_cekilis": float(ms_n), "MS_kalinti": float(ms_r),
            "var_model": float(max((ms_m - ms_r) / c_, 0)), "var_cekilis_ortak": float(max((ms_n - ms_r) / r_, 0)),
            "var_kalinti(model×cekilis)": float(ms_r)}


def birlestir_a1(seedler):
    r11 = json.loads((REF / "sonuclar/HAKEM_R11.json").read_text(encoding="utf-8"))
    tabs = {(s, p): pd.read_csv(WS / f"runs/SINIR_A1_s{s}/a1_kullanici_{p}.csv.gz", dtype={"user_id": str}).set_index("user_id")
            for s in seedler for p in PROT_ORN}
    users = tabs[(seedler[0], "uni100")].index
    for k, t in tabs.items():
        assert set(t.index) == set(users), k
    out = {"seedler": seedler, "protokol": {}}
    satirlar = []
    for prot in PROT_ORN:
        P = {"duzey": {}, "fark": {}}
        for met in ("ndcg@10", "hit@10"):
            f = (lambda r: ndcg_v(r)) if met == "ndcg@10" else (lambda r: (np.asarray(r) < 10).astype(float))
            # per-user metric arrays [kol][s] -> (5, n)
            M = {kol: {s: np.stack([f(tabs[(s, prot)].loc[users, f"sira_{kol}_n{sn}"].values) for sn in neg_seedleri(s)])
                       for s in seedler} for kol in KOLLAR}
            duz = {}
            for kol in KOLLAR:
                lv = np.array([M[kol][s].mean(1) for s in seedler])  # seed × 5
                sdn = lv.std(1, ddof=1)
                duz[kol] = {"hucre": [[round(float(x), 6) for x in row] for row in lv],
                            "sd_neg": float(np.sqrt(np.mean(sdn ** 2))), "ort5": float(lv.mean()),
                            "ana_ort": float(lv[:, 0].mean())}
            r11sd = r11["protokol"][prot][met]["sd_neg"]
            duz["ebeveyn"]["R11_sd_neg"] = r11sd
            duz["ebeveyn"]["K4_R11_ile_esit_1e-9"] = abs(duz["ebeveyn"]["sd_neg"] - r11sd) <= 1e-9
            P["duzey"][met] = duz
            sd_lvl = duz["ebeveyn"]["sd_neg"]
            for x, y in KARS:
                dU = {s: M[x][s] - M[y][s] for s in seedler}  # (5, n)
                D = np.array([dU[s].mean(1) for s in seedler])  # seed × 5
                E = D[:, 1:]
                d5 = float(D.mean())
                dana = float(D[:, 0].mean())
                sd_arasi = float(np.sqrt(np.mean(D.std(1, ddof=1) ** 2)))
                sd_ici = float(np.sqrt(np.mean(E.std(0, ddof=1) ** 2))) if len(seedler) > 1 else None
                se_u = float(np.sqrt(np.mean([[(dU[s][j].std(ddof=1) / np.sqrt(len(users))) ** 2 for j in range(5)]
                                              for s in seedler])))
                du_ort = np.mean([dU[s].mean(0) for s in seedler], 0)
                ga = ortak.boot_ga(du_ort, B=B_BOOT)
                isaret = int((np.sign(D) == np.sign(d5)).sum())
                seed_isaret = {str(s): bool(np.all(np.sign(D[i]) == np.sign(D[i, 0]))) for i, s in enumerate(seedler)}
                c = {"hucre": [[round(float(v), 6) for v in row] for row in D], "seed_ort5": [round(float(v), 6) for v in D.mean(1)],
                     "delta_ort5": d5, "ga95": ga, "delta_ana": dana, "ana_eksi_ort5": dana - d5,
                     "sd_cekilis_arasi": sd_arasi, "sd_cekilis_arasi_seed_ort": sd_arasi / np.sqrt(len(seedler)),
                     "sd_cekilis_ici(model)": sd_ici, "iki_yonlu": iki_yonlu(E) if len(seedler) > 1 else None,
                     "se_kullanici_tek_cekilis": se_u, "sd_neg_duzey_ebeveyn": sd_lvl, "oran_fark_duzey": sd_arasi / sd_lvl,
                     "isaret_ayni_hucre": f"{isaret}/{D.size}", "seed_ici_5_cekilis_isaret_ayni": seed_isaret,
                     "okuma_E": "E1 eşli fark çekilişe dayanıklı (sd_arasi < 0.5·sd_neg düzey)" if sd_arasi < 0.5 * sd_lvl
                     else "E2 eşli fark çekilişe dayanıklı değil (sd_arasi ≥ 0.5·sd_neg düzey)",
                     "ayirt": ("tek çekiliş gürültüsünden ayırt edilemez (2·sd_arasi ≥ |Δ_ana|)" if 2 * sd_arasi >= abs(dana)
                               else "ayırt edilebilir (2·sd_arasi < |Δ_ana|)"),
                     "sinif": sinif(d5, ga)}
                P["fark"][f"{x}-{y}|{met}"] = c
                satirlar.append({"protokol": prot, "metrik": met, "karsilastirma": f"{x}-{y}", "delta_ort5": d5,
                                 "ga95_alt": ga[0], "ga95_ust": ga[1], "delta_ana": dana, "sd_cekilis_arasi": sd_arasi,
                                 "sd_cekilis_ici_model": sd_ici, "se_kullanici": se_u, "sd_neg_duzey_ebeveyn": sd_lvl,
                                 "oran_fark_duzey": sd_arasi / sd_lvl, "isaret_ayni": c["isaret_ayni_hucre"],
                                 "okuma_E": c["okuma_E"][:2], "ayirt": c["ayirt"].split(" (")[0], "sinif": c["sinif"],
                                 "seed_ort5": json.dumps(c["seed_ort5"]), "hucre": json.dumps(c["hucre"])})
        out["protokol"][prot] = P
    oz = out["protokol"]["uni100"]["fark"]["L200-L50|ndcg@10"]
    out["ozet_uni100_ndcg_L200-L50"] = {k: oz[k] for k in ("delta_ort5", "ga95", "delta_ana", "sd_cekilis_arasi", "oran_fark_duzey",
                                                            "okuma_E", "ayirt", "sinif")}
    pd.DataFrame(satirlar).to_csv(WS / "sonuclar/SINIR_A1_fark.csv", index=False, float_format="%.6f")
    rows = []
    for s in seedler:
        rows.append(pd.read_csv(WS / f"runs/SINIR_A1_s{s}/a1_hucre.csv").assign(model_seed=s))
    pd.concat(rows).to_csv(WS / "sonuclar/SINIR_A1_hucre.csv", index=False, float_format="%.6f")
    return out


def birlestir_a2(seedler):
    T = {s: pd.read_csv(WS / f"runs/SINIR_A2-test_s{s}/a2_kullanici.csv.gz", dtype={"user_id": str}).set_index("user_id")
         for s in seedler}
    U = T[seedler[0]]
    for s in seedler:
        assert (T[s].index == U.index).all()
        for c in ("kademe_valid", "kademe_test", "kova"):
            assert (T[s][c].values == U[c].values).all()

    def maske(bol, g):
        if g == "tumu":
            return np.ones(len(U), bool)
        if g in ("head", "torso", "tail"):
            return U[f"kademe_{bol}"].values == g
        return U["kova"].values == g

    def per(kol, prot, bol, met):
        f = ndcg_v if met == "ndcg@10" else (lambda r: (np.asarray(r) < 10).astype(float))
        return {s: f(T[s][f"sira_{kol}_{prot}_{bol}"].values) for s in seedler}

    rows, tab = [], {}
    for bol in ("valid", "test"):
        for kol in KOLLAR:
            for prot in PROT4:
                for met in ("ndcg@10", "hit@10"):
                    pm = per(kol, prot, bol, met)
                    for g in GRUPLAR:
                        m = maske(bol, g)
                        sv = [float(pm[s][m].mean()) for s in seedler]
                        tab[(bol, kol, prot, met, g)] = float(np.mean(sv))
                        rows.append({"bolum": bol, "kol": kol, "protokol": prot, "metrik": met, "grup": g, "n": int(m.sum()),
                                     "ort": float(np.mean(sv)), "sd": float(np.std(sv, ddof=1)) if len(sv) > 1 else None,
                                     **{f"s{s}": v for s, v in zip(seedler, sv)}})
    kir = pd.DataFrame(rows)
    # şişme oranları
    for i, r in kir.iterrows():
        if r["metrik"] == "ndcg@10":
            kir.loc[i, "oran_full"] = r["ort"] / tab[(r["bolum"], r["kol"], "full", "ndcg@10", r["grup"])]
    kir.to_csv(WS / "sonuclar/SINIR_A2_kirilim.csv", index=False, float_format="%.6f")

    def oran(bol, kol, prot, g):
        return tab[(bol, kol, prot, "ndcg@10", g)] / tab[(bol, kol, "full", "ndcg@10", g)]

    T1 = {}
    for bol in ("valid", "test"):
        for kol in KOLLAR:
            d = {}
            for prot in ("uni100", "pop100", "maskeli"):
                o = {g: oran(bol, kol, prot, g) for g in GRUPLAR}
                d[prot] = {"oran": o, "kademe_tail>torso>head": bool(o["tail"] > o["torso"] > o["head"]),
                           "kova_gt200>51_200>le50": bool(o["gecmis_gt200"] > o["gecmis_51_200"] > o["gecmis_le50"])}
            say = sum(d[p][k] for p in ("uni100", "pop100") for k in ("kademe_tail>torso>head", "kova_gt200>51_200>le50"))
            d["sayi_4te"] = int(say)
            d["okuma"] = "korunuyor" if say == 4 else ("kısmen" if say > 0 else "korunmuyor")
            T1[f"{bol}|{kol}"] = d
    T2 = {}
    for bol in ("valid", "test"):
        v = {g: tab[(bol, "ebeveyn", "full", "ndcg@10", g)] for g in GRUPLAR}
        T2[bol] = {"deger": v, "head>torso>tail": bool(v["head"] > v["torso"] > v["tail"]),
                   "le50>51_200>gt200": bool(v["gecmis_le50"] > v["gecmis_51_200"] > v["gecmis_gt200"])}
    # T3 kol farkları
    frows, F = [], {}
    for bol in ("valid", "test"):
        for prot in PROT4:
            pmk = {kol: per(kol, prot, bol, "ndcg@10") for kol in KOLLAR}
            pmh = {kol: per(kol, prot, bol, "hit@10") for kol in KOLLAR}
            for x, y in KARS:
                du = np.mean([pmk[x][s] - pmk[y][s] for s in seedler], 0)
                dh = np.mean([pmh[x][s] - pmh[y][s] for s in seedler], 0)
                for g in GRUPLAR[1:]:
                    m = maske(bol, g)
                    ga = ortak.boot_ga(du[m], B=B_BOOT)
                    dd = float(du[m].mean())
                    F[(bol, prot, f"{x}-{y}", g)] = (dd, ga)
                    frows.append({"bolum": bol, "protokol": prot, "karsilastirma": f"{x}-{y}", "grup": g, "n": int(m.sum()),
                                  "fark_ndcg@10": dd, "ga95_alt": ga[0], "ga95_ust": ga[1], "fark_hit@10": float(dh[m].mean()),
                                  "seed": json.dumps([round(float((pmk[x][s] - pmk[y][s])[m].mean()), 6) for s in seedler])})
    pd.DataFrame(frows).to_csv(WS / "sonuclar/SINIR_A2_fark.csv", index=False, float_format="%.6f")
    uyum, n_h, ga_v, ga_v_uyum, ga_t, ga_t_uyum = 0, 0, 0, 0, 0, 0
    for prot in PROT4:
        for x, y in KARS:
            for g in GRUPLAR[1:]:
                (dv, gv), (dt, gt) = F[("valid", prot, f"{x}-{y}", g)], F[("test", prot, f"{x}-{y}", g)]
                n_h += 1
                ayni = np.sign(dv) == np.sign(dt)
                uyum += int(ayni)
                if gv[0] > 0 or gv[1] < 0:
                    ga_v += 1
                    ga_v_uyum += int(ayni)
                if gt[0] > 0 or gt[1] < 0:
                    ga_t += 1
                    ga_t_uyum += int(ayni)
    ozel = {b: {"fark": F[(b, "full", "L200-L50", "gecmis_51_200")][0], "ga95": F[(b, "full", "L200-L50", "gecmis_51_200")][1]}
            for b in ("valid", "test")}
    T3 = {"hucre": n_h, "isaret_uyumu": uyum, "valid_GA_sifiri_disliyor": ga_v, "bunlardan_testte_isaret_ayni": ga_v_uyum,
          "test_GA_sifiri_disliyor": ga_t, "bunlardan_validde_isaret_ayni": ga_t_uyum,
          "ozel_L200-L50_full_51_200": ozel}
    return {"seedler": seedler, "T1_sisme_sirasi": T1, "T2_zayiflik_sirasi": T2, "T3_kol_farki_isareti": T3,
            "okuma_T1_ebeveyn_test": T1["test|ebeveyn"]["okuma"], "okuma_T1_ebeveyn_valid": T1["valid|ebeveyn"]["okuma"],
            "uyari": "KEŞİFSEL, TEST SONRASI; karar değiştirmez; 72 hücrenin tamamı SINIR_A2_fark.csv'de"}


def birlestir_a3(seedler):
    T = {s: pd.read_csv(WS / f"runs/SINIR_A3_s{s}/a3_kullanici.csv.gz", dtype={"user_id": str}).set_index("user_id")
         for s in seedler}
    U = T[seedler[0]]
    for s in seedler:
        assert (T[s].index == U.index).all()
        for c in ("degisen", "sizintili", "hedef_ham", "girdi_degisen"):
            assert (T[s][c].values == U[c].values).all()
    K = a3_kumeler(U)
    out = {"seedler": seedler,
           "sayim": {"n": len(U), "degisen": int(U["degisen"].sum()), "sizintili": int(U["sizintili"].sum()),
                     "sizinti_orani_degisende": float(U["sizintili"].sum() / U["degisen"].sum()),
                     "sizinti_orani_tumunde": float(U["sizintili"].sum() / len(U)),
                     "hedef_ham_test_f32": int(U["hedef_ham_test_f32"].sum()),
                     "hedef_ayni_girdi_degisen": int(((U["degisen"] == 0) & (U["girdi_degisen"] == 1)).sum()),
                     "girdi_degisen_tumu": int(U["girdi_degisen"].sum())},
           "kume": {}}
    rows = []
    for kume, m in K.items():
        out["kume"][kume] = {"n": int(m.sum())}
        for prot in ("full", "maskeli"):
            for met in ("ndcg@10", "hit@10"):
                f = ndcg_v if met == "ndcg@10" else (lambda r: (np.asarray(r) < 10).astype(float))
                v32 = {s: f(T[s][f"sira_{prot}_f32"].values)[m] for s in seedler}
                vh = {s: f(T[s][f"sira_{prot}_ham"].values)[m] for s in seedler}
                du = np.mean([vh[s] - v32[s] for s in seedler], 0)
                ga = ortak.boot_ga(du, B=B_BOOT) if m.sum() > 1 else [None, None]
                d = {"f32_seed": [float(v32[s].mean()) for s in seedler], "ham_seed": [float(vh[s].mean()) for s in seedler],
                     "delta_seed": [float((vh[s] - v32[s]).mean()) for s in seedler], "delta": float(du.mean()), "ga95": ga}
                d["f32_ort"], d["ham_ort"] = float(np.mean(d["f32_seed"])), float(np.mean(d["ham_seed"]))
                if kume == "S2_tumu_sizintisiz" and met == "ndcg@10":
                    g = ga
                    d["okuma"] = ("F1 ihmal edilebilir (bu yaklaşık ölçümde)" if (g[0] > -0.003 and g[1] < 0.003)
                                  else ("F2 belirgin" if abs(d["delta"]) >= 0.003 and (g[0] > 0 or g[1] < 0) else "F3 belirsiz"))
                out["kume"][kume][f"{prot}|{met}"] = d
                rows.append({"kume": kume, "n": int(m.sum()), "protokol": prot, "metrik": met, "f32": d["f32_ort"],
                             "ham": d["ham_ort"], "delta": d["delta"], "ga95_alt": ga[0], "ga95_ust": ga[1],
                             "delta_seed": json.dumps([round(x, 6) for x in d["delta_seed"]]), "okuma": d.get("okuma")})
    pd.DataFrame(rows).to_csv(WS / "sonuclar/SINIR_A3_kume.csv", index=False, float_format="%.6f")
    out["okuma"] = {p: out["kume"]["S2_tumu_sizintisiz"][f"{p}|ndcg@10"]["okuma"] for p in ("full", "maskeli")}
    out["sinir"] = ("YAKLAŞIK: model float32 sırasıyla kurulmuş eğitim verisiyle eğitildi; yalnız valid hedefi/girdisi ham saniye "
                    "sırasıyla yeniden kuruldu (eğitimsiz yeniden puanlama). Gerçek P1-ham kolu yeniden eğitim ister.")
    return out


def cmd_birlestir(a):
    k = a.kontrol
    ad = {"A1": "SINIR_A1_s{s}", "A2": "SINIR_A2-test_s{s}", "A3": "SINIR_A3_s{s}"}[k]
    seedler = biten(ad)
    if not seedler:
        print(f"[birlestir] {k}: biten (rc=0) koşum yok", flush=True)
        return 2
    sonuc = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kontrol": f"SINIR_{k}",
             "etiket": ETIKET + ("; KEŞİFSEL, TEST SONRASI" if k == "A2" else "; yalnız valid"),
             "onkayit": onkayit(k), "eksik_seed": [s for s in SEEDLER if s not in seedler],
             "betik_sha256": sha256(Path(__file__).resolve())}
    tan = {}
    for s in seedler:
        t = json.loads((WS / "runs" / ad.format(s=s) / f"{k.lower()}_tani.json").read_text(encoding="utf-8"))
        tan[str(s)] = {"kimlik": t.get("kimlik"), "duman": t.get("duman"), "onkayit": t.get("onkayit")}
    sonuc["kosum"] = tan
    sonuc.update({"A1": birlestir_a1, "A2": birlestir_a2, "A3": birlestir_a3}[k](seedler))
    out = WS / "sonuclar" / f"SINIR_{k}.json"
    yaz_json(out, sonuc)
    print(f"[birlestir] {k} → {out}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    for ad in ("a1", "a2", "a3"):
        s = alt.add_parser(ad)
        s.add_argument("--seed", type=int, required=True, choices=SEEDLER)
        s.add_argument("--out", required=True)
        s.add_argument("--cihaz", default="cpu", choices=["cpu", "cuda"])
        s.add_argument("--duman", type=int, default=0)
    b = alt.add_parser("birlestir")
    b.add_argument("--kontrol", required=True, choices=["A1", "A2", "A3"])
    a = ap.parse_args()
    if a.komut != "birlestir" and a.cihaz == "cuda" and not torch.cuda.is_available():
        return 5
    return {"a1": cmd_a1, "a2": cmd_a2, "a3": cmd_a3, "birlestir": cmd_birlestir}[a.komut](a)


if __name__ == "__main__":
    sys.exit(main())
