#!/usr/bin/env python3
"""HAKEM R11 / R12 / R14 (hakem sonrası, test sonrası ek kontroller; kullanıcı onayı KK-5, 2026-10-13).

YALNIZ ÇIKARIM: eğitim yok. TEST YOK: test_data oluşturulduğu anda silinir, üzerinde hiç dönülmez; metrics.json'da
val_/test_ anahtarı yok (hakem_ önekli). Her checkpoint'in sha256'sı mühürle eşlenir, izin listeli unpickler.
Her koşum ÖNCE valid kimliğini (önceki koşumun metrics/preds'i) yeniden üretir; tutmazsa rc=9 ile durur.
Ön-kayıtlar: varyantlar/HAKEM_R{11,12,14}/BEKLENTI.md (mühür varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt).

Alt komutlar (kosum.py altında, seed başına):
  r11 --seed S : ebeveyn, pop100 + uni100 valid, negatif seed'leri {S,101,202,303,404} (init_seed(s_n) valid
                 döngüsünden hemen önce). s_n=S ana koşumu (runs/h01a3_*) birebir yeniden üretmeli.
  r12 --seed S : ebeveyn, full valid skorları → Kang & McAuley evaluate_valid protokolü (100 tekdüze negatif,
                 geçmiş dışlanır, hedef dışlanmaz, tekrar sayılır), RandomState(s_n), aynı 5 negatif seed'i +
                 analitik Binom beklentisi.
  r14 --seed S : L200 (H03_len200_tam), full valid, girdi sağa kaydırma kolları V0, K50@49, K50@99, K50@199,
                 K100@99, K200@199.
  birlestir --kontrol R11|R12|R14 : runs/HAKEM_R*_s*/ → sonuclar/HAKEM_R*.json (ön-kayıtlı okuma).
Ortak bayraklar: --cihaz cpu|cuda, --duman N (yalnız ilk N kullanıcı; metrik 4-hane kimliği atlanır, kullanıcı
kimliği alt kümede yapılır; DUMAN çıktısı runs/'a yazılmamalıdır — defter dumanı ayrı bir WS kopyasında koşar).
Çıkış: 0 · 3 mühür · 4 pickle · 5 cihaz · 6 config · 8 girdi uyuşmazlığı · 9 kimlik tutmadı.
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gzip
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak  # noqa: E402
from ortak import WS, REF, SEEDLER, G10, Dur, nd, ndcg_v, sha256  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

NEG_EK = (101, 202, 303, 404)
K_NEG = 100
R14_KOLLAR = {"V0": None, "K50@49": (50, 49), "K50@99": (50, 99), "K50@199": (50, 199), "K100@99": (100, 99),
              "K200@199": (200, 199)}


def neg_seedleri(s):
    return (s,) + NEG_EK


def onkayit(kontrol):
    p = WS / f"varyantlar/HAKEM_{kontrol}/BEKLENTI.md"
    return {"dosya": str(p.relative_to(WS)), "sha256": sha256(p) if p.exists() else None}


def baslik(kontrol, a):
    return {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kontrol": kontrol, "seed": a.seed,
            "etiket": f"hakem sonrası, test sonrası ek kontrol ({kontrol}); yalnız valid; eğitim yok, test yok",
            "duman": a.duman, "cihaz_istenen": a.cihaz, "onkayit": onkayit(kontrol),
            "betik_sha256": sha256(Path(__file__).resolve()), "ortak_sha256": sha256(Path(ortak.__file__).resolve())}


def standart(ctx, sure_sn, ek):
    m = {"egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
         "cihaz": f"{ortak.cihaz_adi()} — yalnız çıkarım (hakem kontrolü)",
         "param_sayisi": int(sum(p.numel() for p in ctx.model.parameters())), "en_iyi_epoch": ctx.epoch,
         "degerlendirme_sure_sn": round(sure_sn, 2)}
    if torch.cuda.is_available():
        m["tepe_bellek_mb"] = int(torch.cuda.max_memory_allocated() / 2 ** 20)
    m.update(ek)
    return m


def yaz_json(p, d):
    Path(p).write_text(json.dumps(ortak.jsonable(d), ensure_ascii=False, indent=2), encoding="utf-8")


# =========================================================================================================== R11
def r11_gecis(ctx, gec, n_sinir):
    """Valid örneklenmiş geçiş (RecBole _neg_sample_batch_eval). Kullanıcı başına sıra, eşit, aday, negatif tanısı."""
    uid_f, iid_f = ctx.uid_f, ctx.iid_f
    kayit = []
    h = hashlib.sha256()
    with torch.no_grad():
        for batch in ctx.valid_data:
            inter, scores, pos_u, pos_i = ctx.trainer._neg_sample_batch_eval(batch)
            row_idx = batch[1]
            sc = scores[pos_u].float().cpu()
            pi = pos_i.cpu()
            hd = sc[torch.arange(len(pos_u)), pi]
            ust = (sc > hd.unsqueeze(1)).sum(1)
            esit = (sc == hd.unsqueeze(1)).sum(1) - 1
            aday = torch.isfinite(sc).sum(1)
            items = inter[iid_f].cpu()
            uids = inter[uid_f].cpu()
            ri = row_idx.cpu()
            for j in range(len(pos_u)):
                blok = items[ri == j].numpy()
                if int(blok[0]) != int(pi[j]):
                    raise Dur(8, "pozitif blok başında değil")
                u = int(uids[ri == j][0])
                ng = blok[1:].astype(np.int64)
                h.update(ng.tobytes())
                g = gec[u]
                kayit.append((u, int(ust[j]), int(esit[j]), int(aday[j]), int(np.isin(ng, g).sum()),
                              int(len(np.unique(ng)))))
            if n_sinir and len(kayit) >= n_sinir:
                break
    if n_sinir:
        kayit = kayit[:n_sinir]
    return kayit, h.hexdigest()


def cmd_r11(a):
    from recbole.utils import init_seed
    t_bas = time.time()
    rd = Path(a.out).resolve().parent
    kayit = baslik("R11", a)
    hucre, kim_hepsi, kul_tab = [], {}, {}
    try:
        for prot in ("pop100", "uni100"):
            ctx = ortak.kur("ebeveyn", a.seed, prot, rd / f"_{prot}", a.cihaz)
            kayit.setdefault("muhur", ctx.muhur)
            param = int(sum(p.numel() for p in ctx.model.parameters()))
            kayit[f"config_farki_{prot}"] = ctx.config_farki
            gid = ortak.gecmis_id(ctx)
            gec = {u: v[:-2] for u, v in gid.items()}  # train geçmişi (valid ve test hedefi hariç)
            ref = ortak.ref_preds(f"h01a3_{prot}_s{a.seed}")
            ref_m = ortak.ref_metrics(f"h01a3_{prot}_s{a.seed}")
            tabs = {}
            for sn in neg_seedleri(a.seed):
                init_seed(sn, True)
                t0 = time.time()
                kay, neg_sha = r11_gecis(ctx, gec, a.duman)
                sure = time.time() - t0
                arr = np.array([k[1:] for k in kay], dtype=np.int64)
                tok = [ctx.dataset.id2token(ctx.uid_f, k[0]) for k in kay]
                r = arr[:, 0]
                tab = pd.DataFrame({"user_id": tok, "sira": r, "esit": arr[:, 1], "aday": arr[:, 2],
                                    "neg_gecmiste": arr[:, 3], "neg_benzersiz": arr[:, 4]})
                tabs[sn] = tab
                c = {"protokol": prot, "neg_seed": sn, "ana": sn == a.seed, "n": len(tab),
                     "ndcg@10": float(ndcg_v(r).mean()), "hit@10": float((r < 10).mean()),
                     "mrr@10": float(np.where(r < 10, 1.0 / (r + 1), 0).mean()),
                     "aday_ort": float(tab["aday"].mean()), "neg_gecmiste_oran": float(tab["neg_gecmiste"].sum() / (K_NEG * len(tab))),
                     "esitli_kullanici": int((tab["esit"] > 0).sum()), "neg_sha256": neg_sha, "sure_sn": round(sure, 1)}
                hucre.append(c)
                print(f"[r11] s{a.seed} {prot} neg_seed {sn}: NDCG {c['ndcg@10']:.4f} HR {c['hit@10']:.4f} "
                      f"({sure:.1f}s, n={len(tab)})", flush=True)
                if sn == a.seed:  # ---- kimlik: ana çekiliş H01'i yeniden üretmeli
                    rr = ref.loc[tab["user_id"]]
                    k = {"neg_gecmiste_birebir": bool((rr["neg_gecmiste"].values == tab["neg_gecmiste"].values).all()),
                         "neg_benzersiz_birebir": bool((rr["neg_benzersiz"].values == tab["neg_benzersiz"].values).all()),
                         "aday_birebir": bool((rr["aday_sayisi"].values == tab["aday"].values).all()),
                         "sira": ortak.sira_kimlik(dict(zip(tab["user_id"], tab["sira"])), rr["sira_0"].to_dict())}
                    if not a.duman:
                        k.update({"ndcg_4hane": round(c["ndcg@10"], 4) == ref_m["val_ndcg@10"],
                                  "hit_4hane": round(c["hit@10"], 4) == ref_m["val_hit@10"],
                                  "ref": [ref_m["val_ndcg@10"], ref_m["val_hit@10"]]})
                    k["gecti"] = all(v for kk, v in k.items() if kk in ("neg_gecmiste_birebir", "neg_benzersiz_birebir",
                                                                        "aday_birebir", "ndcg_4hane", "hit_4hane")) \
                        and k["sira"]["gecti"]
                    kim_hepsi[prot] = k
                    print(f"[r11] kimlik {prot}: {'GEÇTİ' if k['gecti'] else 'TUTMADI'} "
                          f"(sıra farkı {k['sira']['sira_farkli']}, negatif parmak izi "
                          f"{k['neg_gecmiste_birebir'] and k['neg_benzersiz_birebir']})", flush=True)
                    if not k["gecti"]:
                        kayit["kimlik"] = kim_hepsi
                        yaz_json(rd / "r11_tani.json", kayit)
                        return 9
            kt = pd.DataFrame({"user_id": tabs[a.seed]["user_id"]})
            for sn, t in tabs.items():
                assert (t["user_id"].values == kt["user_id"].values).all()
                kt[f"sira_n{sn}"] = t["sira"].values
            kt.to_csv(rd / f"r11_kullanici_{prot}.csv.gz", index=False, compression="gzip")
            del ctx
            shutil.rmtree(rd / f"_{prot}", ignore_errors=True)
    except Dur as e:
        print(f"[r11] DUR rc={e.rc}: {e}", flush=True)
        return e.rc
    pd.DataFrame(hucre).to_csv(rd / "r11_hucre.csv", index=False, float_format="%.8f")
    kayit.update({"kimlik": kim_hepsi, "hucre": hucre, "ortam": ortak.ortam(), "toplam_sn": round(time.time() - t_bas, 1)})
    yaz_json(rd / "r11_tani.json", kayit)
    ek = {"hakem_r11_kimlik_gecti": 1, "duman_n": a.duman}
    for prot in ("pop100", "uni100"):
        for met in ("ndcg@10", "hit@10"):
            v = [c[met] for c in hucre if c["protokol"] == prot]
            ek[f"hakem_r11_{prot}_{met}_ort5"] = float(np.mean(v))
            ek[f"hakem_r11_{prot}_{met}_sd5"] = float(np.std(v, ddof=1))
            ek[f"hakem_r11_{prot}_{met}_ana"] = [c[met] for c in hucre if c["protokol"] == prot and c["ana"]][0]
    sure = sum(c["sure_sn"] for c in hucre)
    yaz_json(a.out, _r11_metrics(sure, ek, param))
    return 0


def _r11_metrics(sure, ek, param):
    m = {"egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
         "cihaz": f"{ortak.cihaz_adi()} — yalnız çıkarım (hakem R11)", "param_sayisi": param,
         "degerlendirme_sure_sn": round(sure, 2)}
    if torch.cuda.is_available():
        m["tepe_bellek_mb"] = int(torch.cuda.max_memory_allocated() / 2 ** 20)
    m.update(ek)
    return m


# =========================================================================================================== R12
def full_skorlar(ctx, n_sinir):
    """RecBole _full_sort_batch_eval (maskesiz): kullanıcı başına tam skor satırı (CPU float32), hedef."""
    U, T, S = [], [], []
    with torch.no_grad():
        for batch in ctx.valid_data:
            inter, scores, pos_u, pos_i = ctx.trainer._full_sort_batch_eval(batch)
            S.append(scores[pos_u].float().cpu().numpy())
            U.extend(inter[ctx.uid_f][pos_u].cpu().tolist())
            T.extend(pos_i.cpu().tolist())
            if n_sinir and len(U) >= n_sinir:
                break
    S = np.concatenate(S)
    U, T = np.asarray(U, dtype=np.int64), np.asarray(T, dtype=np.int64)
    if n_sinir:
        S, U, T = S[:n_sinir], U[:n_sinir], T[:n_sinir]
    return U, T, S


def cmd_r12(a):
    t_bas = time.time()
    rd = Path(a.out).resolve().parent
    kayit = baslik("R12", a)
    try:
        ctx = ortak.kur("ebeveyn", a.seed, "full", rd, a.cihaz)
    except Dur as e:
        print(f"[r12] DUR rc={e.rc}: {e}", flush=True)
        return e.rc
    kayit.update({"muhur": ctx.muhur, "config_farki": ctx.config_farki})
    t0 = time.time()
    U, T, S = full_skorlar(ctx, a.duman)
    gecis = time.time() - t0
    tok = np.array([ctx.dataset.id2token(ctx.uid_f, int(u)) for u in U])
    hd = S[np.arange(len(U)), T]
    r_full = (S > hd[:, None]).sum(1)
    # kimlik 1: full sıra ve metrik
    ref = ortak.ref_preds(f"baseline_ithal_s{a.seed}")
    ref_m = ortak.ref_metrics(f"baseline_ithal_s{a.seed}")
    kim = {"full_sira": ortak.sira_kimlik(dict(zip(tok, r_full)), ref["sira_0"].to_dict())}
    if not a.duman:
        kim["full_ndcg_4hane"] = round(float(ndcg_v(r_full).mean()), 4) == ref_m["val_ndcg@10"]
        kim["full_hit_4hane"] = round(float((r_full < 10).mean()), 4) == ref_m["val_hit@10"]
    # geçmiş (train) ve maskeli sıra
    gid = ortak.gecmis_id(ctx)
    itemnum = ctx.item_num - 1  # Kang itemnum = en büyük öğe kimliği = 3,706
    a_u, esit_nh, M_u, gecmis_hedef = [], [], [], 0
    for j, u in enumerate(U):
        g = gid[int(u)][:-2]
        if gid[int(u)][-2] != T[j]:
            raise SystemExit(8)
        maske = np.zeros(ctx.item_num, dtype=bool)
        maske[g] = True
        maske[0] = True
        t = T[j]
        gecmis_hedef += int(maske[t])
        maske_h = maske.copy()
        maske_h[t] = False  # hedef maskelenmez (K3.5 tanımı)
        s = S[j]
        a_u.append(int(((s > hd[j]) & ~maske_h).sum()))
        esit_nh.append(int(((s == hd[j]) & ~maske_h).sum()) - 1)
        M_u.append(int(itemnum - len(np.unique(g))))
    a_u, esit_nh, M_u = np.array(a_u), np.array(esit_nh), np.array(M_u)
    mk = pd.read_csv(REF / f"sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s{a.seed}.csv",
                     dtype={"user_id": str}).set_index("user_id")
    kim["maskeli_sira"] = ortak.sira_kimlik(dict(zip(tok, a_u)), mk["sira_maskeli"].to_dict())
    kim["hedef_gecmiste"] = gecmis_hedef
    kim["gecti"] = kim["full_sira"]["gecti"] and kim["maskeli_sira"]["gecti"] and kim.get("full_ndcg_4hane", True) \
        and kim.get("full_hit_4hane", True)
    kayit["kimlik"] = kim
    print(f"[r12] kimlik: full sıra farkı {kim['full_sira']['sira_farkli']}, maskeli sıra farkı "
          f"{kim['maskeli_sira']['sira_farkli']} → {'GEÇTİ' if kim['gecti'] else 'TUTMADI'}", flush=True)
    if not kim["gecti"]:
        yaz_json(rd / "r12_tani.json", kayit)
        return 9
    # Kang evaluate_valid: kullanıcılar kimlik sırasıyla (token 1..6040), RandomState(s_n) skaler çekilişler
    sira_kang = np.argsort(np.array([int(x) for x in tok]), kind="stable")
    hucre, kul = [], pd.DataFrame({"user_id": tok, "r_full": r_full, "a_u": a_u, "M_u": M_u, "esit_nh": esit_nh})
    t1 = time.time()
    for sn in neg_seedleri(a.seed):
        rs = np.random.RandomState(sn)
        r_opt = np.zeros(len(U), dtype=np.int64)
        r_pes = np.zeros(len(U), dtype=np.int64)
        hedef_kopya = np.zeros(len(U), dtype=np.int64)
        tekrar = 0
        for j in sira_kang:
            rated = set(gid[int(U[j])][:-2].tolist())
            rated.add(0)
            negs = []
            for _ in range(K_NEG):
                t = rs.randint(1, itemnum + 1)
                while t in rated:
                    t = rs.randint(1, itemnum + 1)
                negs.append(t)
            negs = np.asarray(negs)
            ns = S[j][negs]
            r_opt[j] = int((ns > hd[j]).sum())
            r_pes[j] = int((ns >= hd[j]).sum())
            hedef_kopya[j] = int((negs == T[j]).sum())
            tekrar += K_NEG - len(np.unique(negs))
        kul[f"sira_n{sn}"] = r_opt
        kul[f"sira_pes_n{sn}"] = r_pes
        hucre.append({"neg_seed": sn, "ana": sn == a.seed, "n": len(U), "ndcg@10": float(ndcg_v(r_opt).mean()),
                      "hit@10": float((r_opt < 10).mean()), "ndcg@10_kotumser": float(ndcg_v(r_pes).mean()),
                      "hit@10_kotumser": float((r_pes < 10).mean()), "hedef_kopyali_kullanici": int((hedef_kopya > 0).sum()),
                      "bagli_kullanici": int((r_pes != r_opt).sum()), "tekrar_oran": tekrar / (K_NEG * len(U))})
        print(f"[r12] s{a.seed} neg_seed {sn}: Kang NDCG {hucre[-1]['ndcg@10']:.4f} HR {hucre[-1]['hit@10']:.4f} "
              f"(kötümser {hucre[-1]['ndcg@10_kotumser']:.4f})", flush=True)
    kang_sn = time.time() - t1
    # analitik: rank ~ Binom(100, a_u/M_u) kesin (tekrar sayılır)
    from scipy.stats import binom
    p = a_u / M_u
    P10 = binom.pmf(np.arange(10)[None, :], K_NEG, p[:, None])
    e = P10 @ G10
    v = np.maximum(P10 @ G10 ** 2 - e ** 2, 0)
    eh = P10.sum(1)
    kul["E_ndcg"], kul["V_ndcg"], kul["E_hr"] = e, v, eh
    kul.to_csv(rd / "r12_kullanici.csv.gz", index=False, compression="gzip", float_format="%.8f")
    emp = np.mean([c["ndcg@10"] for c in hucre])
    se1 = float(np.sqrt(v.sum()) / len(U))
    analitik = {"E_ndcg@10": float(e.mean()), "E_hit@10": float(eh.mean()), "se_tek_cekilis": se1,
                "z_5cekilis_ort": float((emp - e.mean()) / (se1 / np.sqrt(len(hucre))))}
    mask_nd = float(ndcg_v(a_u).mean())
    kayit.update({"hucre": hucre, "analitik": analitik, "maskeli_full_ndcg@10": mask_nd,
                  "full_ndcg@10": float(ndcg_v(r_full).mean()), "ortam": ortak.ortam(),
                  "sure": {"veri_sn": ctx.veri_sn, "full_gecis_sn": round(gecis, 1), "kang_5cekilis_sn": round(kang_sn, 1),
                           "toplam_sn": round(time.time() - t_bas, 1)},
                  "kang_kaynak": "kang205/SASRec@e3738967 util.py evaluate_valid (sha256 60d6ad4e…be51)"})
    yaz_json(rd / "r12_tani.json", kayit)
    ek = {"hakem_r12_kimlik_gecti": 1, "duman_n": a.duman,
          "hakem_r12_kang_ndcg@10_ort5": float(emp), "hakem_r12_kang_ndcg@10_sd5": float(np.std([c["ndcg@10"] for c in hucre], ddof=1)),
          "hakem_r12_kang_hit@10_ort5": float(np.mean([c["hit@10"] for c in hucre])),
          "hakem_r12_kang_ndcg@10_ana": hucre[0]["ndcg@10"], "hakem_r12_kang_ndcg@10_kotumser_ort5":
              float(np.mean([c["ndcg@10_kotumser"] for c in hucre])),
          "hakem_r12_analitik_ndcg@10": analitik["E_ndcg@10"], "hakem_r12_analitik_z": analitik["z_5cekilis_ort"],
          "hakem_r12_full_ndcg@10": kayit["full_ndcg@10"], "hakem_r12_maskeli_ndcg@10": mask_nd}
    yaz_json(a.out, standart(ctx, gecis + kang_sn, ek))
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    return 0


# =========================================================================================================== R14
def kaydir(seq, ln, c, p, W):
    """Sola hizalı RecBole dizisinin son m=min(ln,c) öğesi, son öğe p'de olacak biçimde [p−m+1, p]'ye; geri kalan 0."""
    B = seq.size(0)
    m = torch.clamp(ln, max=c)
    t = torch.arange(W).unsqueeze(0).expand(B, W)
    src = ln.unsqueeze(1) - 1 - p + t
    gecerli = (t <= p) & (t >= (p - m + 1).unsqueeze(1))
    al = torch.gather(seq, 1, torch.clamp(src, 0, seq.size(1) - 1))
    out = torch.where(gecerli, al, torch.zeros_like(al))
    return out, torch.full_like(ln, p + 1), m


def cmd_r14(a):
    from recbole.data.interaction import Interaction
    t_bas = time.time()
    rd = Path(a.out).resolve().parent
    kayit = baslik("R14", a)
    try:
        ctx = ortak.kur("L200", a.seed, "full", rd, a.cihaz)
    except Dur as e:
        print(f"[r14] DUR rc={e.rc}: {e}", flush=True)
        return e.rc
    kayit.update({"muhur": ctx.muhur, "config_farki": ctx.config_farki})
    L, SEQ, SEQL = ctx.L, ctx.SEQ, ctx.SEQL
    assert L == 200
    gid = ortak.gecmis_id(ctx)
    model = ctx.model
    asil = model.full_sort_predict
    durum = {"kol": "V0"}
    girdi_hata = []

    def sarmal(inter):
        kol = R14_KOLLAR[durum["kol"]]
        if kol is None:
            return asil(inter)
        c, p = kol
        s2, l2, _ = kaydir(inter[SEQ], inter[SEQL], c, p, L)
        i2 = Interaction({k: inter[k] for k in inter.columns})
        i2[SEQ] = s2
        i2[SEQL] = l2
        return asil(i2)

    model.full_sort_predict = sarmal
    satir = {k: [] for k in R14_KOLLAR}
    users, kler = [], []
    t0 = time.time()
    with torch.no_grad():
        for batch in ctx.valid_data:
            sk = {}
            for kol in R14_KOLLAR:
                durum["kol"] = kol
                inter, scores, pos_u, pos_i = ctx.trainer._full_sort_batch_eval(batch)
                sc = scores[pos_u].float()
                h = sc[torch.arange(len(pos_u), device=sc.device), pos_i]
                satir[kol].extend((sc > h.unsqueeze(1)).sum(1).cpu().tolist())
            seqs, lens, uids = inter[SEQ][pos_u].cpu(), inter[SEQL][pos_u].cpu(), inter[ctx.uid_f][pos_u].cpu()
            for kol, ar in R14_KOLLAR.items():  # girdi denetimi
                if ar is None:
                    continue
                s2, l2, m = kaydir(seqs, lens, ar[0], ar[1], L)
                for j in range(len(pos_u)):
                    g = gid[int(uids[j])][:-2]
                    mj = int(m[j])
                    blok = s2[j, ar[1] - mj + 1: ar[1] + 1].numpy()
                    if not (np.array_equal(blok, g[-mj:]) and int((s2[j] != 0).sum()) == mj and int(l2[j]) == ar[1] + 1):
                        girdi_hata.append((int(uids[j]), kol))
            for j in range(len(pos_u)):
                g = gid[int(uids[j])][:-2]
                il = int(lens[j])
                if not (il == min(len(g), L) and np.array_equal(seqs[j][:il].numpy(), g[-L:]) and bool((seqs[j][il:] == 0).all())):
                    girdi_hata.append((int(uids[j]), "V0"))
                users.append(int(uids[j]))
                kler.append(len(g))
            if a.duman and len(users) >= a.duman:
                break
    gecis = time.time() - t0
    model.full_sort_predict = asil
    if girdi_hata:
        print(f"[r14] DUR: {len(girdi_hata)} girdi uyuşmazlığı, ilk {girdi_hata[:5]}", flush=True)
        return 8
    n = a.duman or len(users)
    tok = np.array([ctx.dataset.id2token(ctx.uid_f, u) for u in users[:n]])
    tab = pd.DataFrame({"user_id": tok, "gecmis_uzunlugu": np.array(kler[:n])})
    for kol in R14_KOLLAR:
        tab[f"sira_{kol}"] = np.array(satir[kol][:n])
    # ---- kimlikler
    ref = ortak.ref_preds(f"H03_len200_tam_s{a.seed}")
    ref_m = ortak.ref_metrics(f"H03_len200_tam_s{a.seed}")
    kim = {"V0_sira": ortak.sira_kimlik(dict(zip(tab.user_id, tab["sira_V0"])), ref["sira_0"].to_dict())}
    d2 = pd.read_csv(REF / f"runs/D2_teshis_s{a.seed}/teshis_kullanici.csv", dtype={"user_id": str}).set_index("user_id")
    b = tab[tab.gecmis_uzunlugu >= 50]
    kim["K50@49_vs_D2_kirpik"] = ortak.sira_kimlik(dict(zip(b.user_id, b["sira_K50@49"])), d2["sira_kirpik50_w200"].to_dict())
    c = tab[tab.gecmis_uzunlugu >= 200]
    kim["K200@199_vs_V0_k>=200"] = {"n": len(c), "farkli": int((c["sira_K200@199"] != c["sira_V0"]).sum()),
                                    "gecti": int((c["sira_K200@199"] != c["sira_V0"]).sum()) == 0}
    if not a.duman:
        ndv = ndcg_v(tab["sira_V0"].values)
        kim["V0_ndcg_4hane"] = round(float(ndv.mean()), 4) == ref_m["val_ndcg@10"]
        kim["V0_hit_4hane"] = round(float((tab["sira_V0"] < 10).mean()), 4) == ref_m["val_hit@10"]
        kv = {}
        for ad, msk in (("gecmis_le50", tab.gecmis_uzunlugu <= 50),
                        ("gecmis_51_200", (tab.gecmis_uzunlugu > 50) & (tab.gecmis_uzunlugu <= 200)),
                        ("gecmis_gt200", tab.gecmis_uzunlugu > 200)):
            olc = float(ndv[msk.values].mean())
            kv[ad] = {"olculen": olc, "ref": ref_m["alt_grup"][f"val_ndcg@10_{ad}"],
                      "esit": abs(olc - ref_m["alt_grup"][f"val_ndcg@10_{ad}"]) <= 1e-5}
        kim["V0_kova"] = kv
    kim["gecti"] = (kim["V0_sira"]["gecti"] and kim["K50@49_vs_D2_kirpik"]["gecti"] and kim["K200@199_vs_V0_k>=200"]["gecti"]
                    and kim.get("V0_ndcg_4hane", True) and kim.get("V0_hit_4hane", True)
                    and all(v["esit"] for v in kim.get("V0_kova", {}).values()))
    kayit["kimlik"] = kim
    print(f"[r14] kimlik: V0 sıra farkı {kim['V0_sira']['sira_farkli']}, K50@49↔D2 {kim['K50@49_vs_D2_kirpik']['sira_farkli']}, "
          f"K200@199↔V0 (k≥200) {kim['K200@199_vs_V0_k>=200']['farkli']} → {'GEÇTİ' if kim['gecti'] else 'TUTMADI'}", flush=True)
    if not kim["gecti"]:
        yaz_json(rd / "r14_tani.json", kayit)
        return 9
    l50 = ortak.ref_preds(f"baseline_L50_tam_s{a.seed}")
    tab["sira_L50"] = l50.loc[tab.user_id, "sira_0"].values
    tab.to_csv(rd / "r14_kullanici.csv", index=False)
    ek = {"hakem_r14_kimlik_gecti": 1, "duman_n": a.duman}
    for kol in list(R14_KOLLAR) + ["L50"]:
        r = tab[f"sira_{kol}"].values
        ek[f"hakem_r14_{kol}_ndcg@10"] = float(ndcg_v(r).mean())
        ek[f"hakem_r14_{kol}_ndcg@10_gt50"] = float(ndcg_v(r[tab.gecmis_uzunlugu.values > 50]).mean())
        print(f"[r14] s{a.seed} {kol:<9} NDCG {ek[f'hakem_r14_{kol}_ndcg@10']:.4f} | >50 {ek[f'hakem_r14_{kol}_ndcg@10_gt50']:.4f}",
              flush=True)
    kayit.update({"ortam": ortak.ortam(), "sure": {"veri_sn": ctx.veri_sn, "alti_kol_gecis_sn": round(gecis, 1),
                                                   "toplam_sn": round(time.time() - t_bas, 1)}})
    yaz_json(rd / "r14_tani.json", kayit)
    yaz_json(a.out, standart(ctx, gecis, ek))
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    return 0


# =========================================================================================================== birleştir
def mevcut_seedler(kontrol, kok):
    out = []
    for s in SEEDLER:
        d = kok / "runs" / f"HAKEM_{kontrol}_s{s}" / ".done"
        if d.exists() and json.loads(d.read_text(encoding="utf-8")).get("rc") == 0:
            out.append(s)
    return out


def birlestir_r11(kok, seedler):
    H = pd.concat([pd.read_csv(kok / f"runs/HAKEM_R11_s{s}/r11_hucre.csv").assign(model_seed=s) for s in seedler])
    r9 = json.loads((REF / "sonuclar/HAKEM_R9.json").read_text(encoding="utf-8")) if (REF / "sonuclar/HAKEM_R9.json").exists() else None
    out = {"seedler": seedler, "protokol": {}}
    # ortak negatif seed'lerinde negatif kümesi modeller arasında aynı mı
    for prot in ("pop100", "uni100"):
        h = H[H.protokol == prot]
        ayni = {int(sn): bool(h[h.neg_seed == sn]["neg_sha256"].nunique() == 1) for sn in NEG_EK}
        p = {"ortak_negatif_ayni_sha": ayni}
        for met in ("ndcg@10", "hit@10"):
            M = h.pivot(index="model_seed", columns="neg_seed", values=met)
            ana = np.array([M.loc[s, s] for s in seedler])
            ek = M[list(NEG_EK)].values  # model × 4 ortak
            hepsi = np.array([[M.loc[s, s]] + [M.loc[s, j] for j in NEG_EK] for s in seedler])  # model × 5
            sd_neg_i = hepsi.std(1, ddof=1)
            d = {"hucre": {str(s): {str(int(k)): round(float(v), 6) for k, v in M.loc[s].items()} for s in seedler},
                 "sd_neg_model_basina": [round(float(x), 6) for x in sd_neg_i],
                 "sd_neg": float(np.sqrt(np.mean(sd_neg_i ** 2))),
                 "ort5_model_basina": [round(float(x), 6) for x in hepsi.mean(1)],
                 "aralik5_model_basina": [round(float(x), 6) for x in hepsi.max(1) - hepsi.min(1)]}
            if len(seedler) >= 2:
                d["sd_model_ana"] = float(np.std(ana, ddof=1))
                d["sd_model_ortak"] = float(np.sqrt(np.mean(ek.std(0, ddof=1) ** 2)))
                d["sd_model_ort5"] = float(np.std(hepsi.mean(1), ddof=1))
                r_, c_ = ek.shape
                gm = ek.mean()
                ms_m = c_ * ((ek.mean(1) - gm) ** 2).sum() / (r_ - 1)
                ms_n = r_ * ((ek.mean(0) - gm) ** 2).sum() / (c_ - 1)
                res = ek - ek.mean(1, keepdims=True) - ek.mean(0, keepdims=True) + gm
                ms_r = (res ** 2).sum() / ((r_ - 1) * (c_ - 1))
                d["iki_yonlu"] = {"MS_model": float(ms_m), "MS_negatif": float(ms_n), "MS_kalinti": float(ms_r),
                                  "var_model": float(max((ms_m - ms_r) / c_, 0)), "var_negatif_ortak": float(max((ms_n - ms_r) / r_, 0)),
                                  "var_kalinti(model×cekilis)": float(ms_r)}
                d["oran_sd_neg_sd_model_ana"] = d["sd_neg"] / d["sd_model_ana"] if d["sd_model_ana"] > 0 else None
            if r9 is not None:
                k = "uni" if prot == "uni100" else "pop"
                m_ = "ndcg" if met == "ndcg@10" else "hr"
                an = [r9["toplam_seed"][str(s)][f"{k}_{m_}"]["se"] for s in seedler]
                d["analitik_sd_R9"] = float(np.sqrt(np.mean(np.square(an))))
                d["oran_sd_neg_analitik"] = d["sd_neg"] / d["analitik_sd_R9"]
            p[met] = d
        if "sd_model_ana" in p["ndcg@10"]:
            o = p["ndcg@10"]["oran_sd_neg_sd_model_ana"]
            p["okuma"] = ("N1 çekiliş bileşeni büyük (sd_neg ≥ 0.5·sd_model_ana)" if o >= 0.5
                          else "N2 çekiliş bileşeni küçük (sd_neg < 0.5·sd_model_ana)")
        if prot == "uni100":
            fark = {"valid_L200-L50_ndcg": 0.0005, "valid_L200-L50_hr": 0.0038, "test_L200-L50_ndcg": 0.0016,
                    "test_L200-L50_hr": 0.0061}
            p["kol_farki_olcek"] = {k: {"fark": v, "2sd_neg": 2 * p["ndcg@10" if "ndcg" in k else "hit@10"]["sd_neg"],
                                        "ayirt_edilemez": 2 * p["ndcg@10" if "ndcg" in k else "hit@10"]["sd_neg"] >= abs(v)}
                                    for k, v in fark.items()}
            p["kol_farki_siniri"] = ("L50 ve L200 aynı seed'de aynı negatifleri paylaşır; eşli farkın çekiliş varyansı "
                                     "bu kontrolde ölçülmedi (yalnız ebeveyn düzeyi)")
        if "oran_sd_neg_analitik" in p["ndcg@10"]:
            o = p["ndcg@10"]["oran_sd_neg_analitik"]
            p["analitik_uyari"] = None if 0.5 <= o <= 2.0 else f"sd_neg/analitik = {o:.2f} ∉ [0.5, 2.0] → teşhis gerekir"
        out["protokol"][prot] = p
    return out


def birlestir_r12(kok, seedler):
    out = {"seedler": seedler, "seed": {}}
    for s in seedler:
        t = json.loads((kok / f"runs/HAKEM_R12_s{s}/r12_tani.json").read_text(encoding="utf-8"))
        h = t["hucre"]
        nd5 = [c["ndcg@10"] for c in h]
        uni = ortak.ref_metrics(f"h01a3_uni100_s{s}")["val_ndcg@10"]
        pop = ortak.ref_metrics(f"h01a3_pop100_s{s}")["val_ndcg@10"]
        out["seed"][str(s)] = {
            "kang_ndcg@10_ort5": float(np.mean(nd5)), "kang_ndcg@10_sd5": float(np.std(nd5, ddof=1)),
            "kang_hit@10_ort5": float(np.mean([c["hit@10"] for c in h])),
            "kang_ndcg@10_kotumser_ort5": float(np.mean([c["ndcg@10_kotumser"] for c in h])),
            "kang_ana": h[0]["ndcg@10"], "analitik": t["analitik"],
            "merdiven": {"full": t["full_ndcg@10"], "maskeli_full": t["maskeli_full_ndcg@10"], "pop100": pop,
                         "uni100": uni, "kang_uni100_gecmis_dislanmis": float(np.mean(nd5))},
            "kang_gt_uni100": bool(np.mean(nd5) > uni), "bagli_kullanici_ort": float(np.mean([c["bagli_kullanici"] for c in h])),
            "hedef_kopyali_kullanici_ort": float(np.mean([c["hedef_kopyali_kullanici"] for c in h])),
            "tekrar_oran_ort": float(np.mean([c["tekrar_oran"] for c in h]))}
    S = out["seed"]
    v = [S[str(s)]["kang_ndcg@10_ort5"] for s in seedler]
    out["kang_ndcg@10_ort"] = float(np.mean(v))
    out["kang_ndcg@10_sd_model"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
    out["kang_hit@10_ort"] = float(np.mean([S[str(s)]["kang_hit@10_ort5"] for s in seedler]))
    out["okuma"] = ("K1 basamak tutarlı (Kang > RecBole uni100, her seed)" if all(S[str(s)]["kang_gt_uni100"] for s in seedler)
                    else "K2 beklenmedik yön (en az bir seed'de Kang ≤ uni100) → uygulama teşhisi")
    zz = [S[str(s)]["analitik"]["z_5cekilis_ort"] for s in seedler]
    out["analitik_denetim"] = {"z": zz, "hepsi_le3": bool(all(abs(z) <= 3 for z in zz))}
    out["a_priori_aralik"] = {"ndcg": [0.62, 0.72], "hr": [0.82, 0.92],
                              "ndcg_icinde": bool(0.62 <= out["kang_ndcg@10_ort"] <= 0.72),
                              "hr_icinde": bool(0.82 <= out["kang_hit@10_ort"] <= 0.92)}
    return out


def birlestir_r14(kok, seedler):
    tabs = {s: pd.read_csv(kok / f"runs/HAKEM_R14_s{s}/r14_kullanici.csv", dtype={"user_id": str}).set_index("user_id")
            for s in seedler}
    kul = tabs[seedler[0]].index
    for s in seedler:
        assert set(tabs[s].index) == set(kul)
    k = tabs[seedler[0]].loc[kul, "gecmis_uzunlugu"].values
    kollar = list(R14_KOLLAR) + ["L50"]
    N = {c: np.mean([ndcg_v(tabs[s].loc[kul, f"sira_{c}"].values) for s in seedler], 0) for c in kollar}
    Hr = {c: np.mean([(tabs[s].loc[kul, f"sira_{c}"].values < 10).astype(float) for s in seedler], 0) for c in kollar}
    Ns = {c: {s: ndcg_v(tabs[s].loc[kul, f"sira_{c}"].values) for s in seedler} for c in kollar}
    kovalar = {"tumu": k >= 0, "gecmis_le50": k <= 50, "gecmis_51_200": (k > 50) & (k <= 200), "gecmis_gt200": k > 200,
               "gecmis_gt50": k > 50}
    tablo = {}
    for kv, m in kovalar.items():
        tablo[kv] = {"n": int(m.sum())}
        for c in kollar:
            tablo[kv][c] = {"ndcg@10": float(N[c][m].mean()), "hit@10": float(Hr[c][m].mean()),
                            "ndcg_seed": [round(float(Ns[c][s][m].mean()), 6) for s in seedler]}

    def kars(x, y, kv):
        m = kovalar[kv]
        d = N[x][m] - N[y][m]
        g = ortak.boot_ga(d) if m.sum() > 1 else [np.nan, np.nan]
        dd = float(d.mean())
        if dd >= 0.003 and g[0] > 0:
            sinif = "belirgin iyileşme"
        elif g[1] < 0.003:
            sinif = "iyileşme yok"
        else:
            sinif = "belirsiz"
        return {"x": x, "y": y, "kova": kv, "n": int(m.sum()), "fark": dd, "ga95": g, "sinif": sinif,
                "seed": [round(float((Ns[x][s][m] - Ns[y][s][m]).mean()), 6) for s in seedler],
                "fark_hr": float((Hr[x][m] - Hr[y][m]).mean())}
    C = {"C1_K50@199-K50@49_gt50": kars("K50@199", "K50@49", "gecmis_gt50"),
         "C2_K200@199-V0_51_200": kars("K200@199", "V0", "gecmis_51_200"),
         "C3_K50@199-L50_gt50": kars("K50@199", "L50", "gecmis_gt50"),
         "C4_K50@199-V0_gt200": kars("K50@199", "V0", "gecmis_gt200"),
         "doz_K50@99-K50@49_gt50": kars("K50@99", "K50@49", "gecmis_gt50")}
    ek = {}
    for kv in kovalar:
        for x, y in (("K50@199", "K50@49"), ("K200@199", "V0"), ("K50@199", "V0"), ("K50@199", "L50"), ("V0", "L50"),
                     ("K100@99", "V0"), ("K50@99", "K50@49")):
            ek[f"{x}-{y}|{kv}"] = kars(x, y, kv)
    c1, c2 = C["C1_K50@199-K50@49_gt50"]["sinif"], C["C2_K200@199-V0_51_200"]["sinif"]
    if c1 == "belirgin iyileşme" and c2 == "belirgin iyileşme":
        okuma = "R14-D M-RB destekleniyor (post-hoc)"
    elif c1 == "iyileşme yok" and c2 == "iyileşme yok":
        okuma = ("R14-Ç M-RB'nin öngörüsü tutmadı (kaydırma dağılım dışı olduğundan kesin çürütme sayılmaz)")
    else:
        okuma = "R14-K karışık"
    c3 = C["C3_K50@199-L50_gt50"]
    o1 = ("konum taşındığında da L200 < L50; D2 O1 (ağırlık kaynaklı) kayıpsız kalır" if c3["ga95"][1] < 0
          else "kayıp sorgu konumuna bağlı; O1 daralır")
    return {"seedler": seedler, "kova": tablo, "karsilastirma": C, "ek_karsilastirma": ek, "okuma": okuma, "O1_sinamasi": o1,
            "esikler": {"belirgin": "Δ ≥ +0.003 ve GA alt > 0", "yok": "GA üst < +0.003"},
            "bootstrap": "kullanıcı metriği seed'ler üzerinden ortalanır; kova içinde yüzdelik bootstrap B=10,000 (rng 20261014)"}


def cmd_birlestir(a):
    kok = Path(a.kok).resolve() if a.kok else WS
    seedler = mevcut_seedler(a.kontrol, kok)
    if not seedler:
        print(f"[birlestir] {a.kontrol}: biten (rc=0) koşum yok", flush=True)
        return 2
    f = {"R11": birlestir_r11, "R12": birlestir_r12, "R14": birlestir_r14}[a.kontrol]
    sonuc = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kontrol": a.kontrol,
             "etiket": f"hakem sonrası, test sonrası ek kontrol ({a.kontrol}); yalnız valid",
             "onkayit": onkayit(a.kontrol), "eksik_seed": [s for s in SEEDLER if s not in seedler]}
    tanilar = {}
    for s in seedler:
        tp = kok / f"runs/HAKEM_{a.kontrol}_s{s}/{a.kontrol.lower()}_tani.json"
        t = json.loads(tp.read_text(encoding="utf-8"))
        tanilar[str(s)] = {"kimlik": t.get("kimlik"), "duman": t.get("duman"), "ortam": t.get("ortam"), "muhur": t.get("muhur")}
    sonuc["kosum"] = tanilar
    sonuc["duman"] = any(v["duman"] for v in tanilar.values())
    sonuc.update(f(kok, seedler))
    out = kok / "sonuclar" / f"HAKEM_{a.kontrol}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    yaz_json(out, sonuc)
    print(f"[birlestir] {a.kontrol} → {out} | okuma: {sonuc.get('okuma') or {p: v.get('okuma') for p, v in sonuc.get('protokol', {}).items()}}",
          flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    for ad in ("r11", "r12", "r14"):
        s = alt.add_parser(ad)
        s.add_argument("--seed", type=int, required=True, choices=SEEDLER)
        s.add_argument("--out", required=True)
        s.add_argument("--cihaz", default="cuda", choices=["cpu", "cuda"])
        s.add_argument("--duman", type=int, default=0, help="yalnız ilk N kullanıcı (duman)")
        s.add_argument("--threads", type=int, default=None)
    b = alt.add_parser("birlestir")
    b.add_argument("--kontrol", required=True, choices=["R11", "R12", "R14"])
    b.add_argument("--kok", default=None)
    a = ap.parse_args()
    if getattr(a, "threads", None):
        torch.set_num_threads(a.threads)
    if a.komut != "birlestir" and a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[hakem] DUR: --cihaz cuda ama torch.cuda.is_available() = False", flush=True)
        return 5
    return {"r11": cmd_r11, "r12": cmd_r12, "r14": cmd_r14, "birlestir": cmd_birlestir}[a.komut](a)


if __name__ == "__main__":
    sys.exit(main())
