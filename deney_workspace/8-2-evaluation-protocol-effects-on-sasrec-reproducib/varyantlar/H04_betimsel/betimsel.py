#!/usr/bin/env python3
"""H04_betimsel: KIRMIZI kart H04 (KK-6, 2026-10-15) için YALNIZ BETİMSEL protokol merdiveni. SINIF YOK, KARAR KURALI YOK.

Yerel CPU, EĞİTİM YOK, TEST YOK (test_data oluşturulduğu anda silinir; ortak.kur kalıbı). Yalnız VALID.
İki kol, aynı yollar:
  G   = GRU4Rec  ckpt/H04_gru4rec_tam_s{s}/GRU4Rec-best.pth   (mühür sonuclar/muhurlu/H04_MUHUR.json)
  L50 = SASRec   ckpt/baseline_L50_tam_s{s}/SASRec-best.pth   (mühür sonuclar/muhurlu/H03_MUHUR.json)
Basamaklar (her biri mevcut bir yolun yeniden kullanımı; hiçbir yol değiştirilmedi):
  full, maskeli : varyantlar/H04_teshis/cikti/puan_<run>.csv (sira_cpu, sira_maskeli) YENİDEN KULLANILIR. Kimlik:
                  aynı checkpoint'ten tam skorlar burada yeniden hesaplanır (revizyon_kontrol.full_skorlar, R12 yolu) ve
                  sıralar teşhis csv'siyle birebir karşılaştırılır; tutmazsa rc=9.
  pop100,uni100 : SINIR A1 hızlı skor yolu (sinir_kontrol.a1_gecis), ana negatif seed = model seed'i (init_seed(s)).
                  Kimlik: (i) L50 ana çekiliş = runs/baseline_L50_{prot}_s{s}/preds_valid.csv sira_0 birebir;
                  (ii) iki kolda negatif sha256 aynı ve SINIR_A1 L50 ana çekiliş sha256'sıyla aynı (K9);
                  (iii) hızlı yol = RecBole _neg_sample_batch_eval, ilk --resmi-n kullanıcıda birebir (her iki kol).
  kang          : R12 yolu (revizyon_kontrol.cmd_r12 Kang döngüsünün aynısı: RandomState(s_n), 100 tekdüze negatif,
                  geçmiş dışlanır, hedef dışlanmaz, tekrar sayılır), negatif seed {s,101,202,303,404}, + analitik
                  Binom beklentisi. Kimlik: aynı döngü ebeveyn checkpoint'ine uygulanır, runs/HAKEM_R12_s{s} kullanıcı
                  sıralarıyla birebir.
Alt komutlar:
  kos --seed S --out {RUN_DIR}/metrics.json [--duman N] [--resmi-n 400]
  birlestir : runs/H04_betimsel_s*/ → sonuclar/H04_betimsel.json + sonuclar/H04_betimsel.csv
Çıkış: 0 · 3 mühür · 4 pickle · 5 cihaz · 6 config · 8 tanım/girdi · 9 kimlik tutmadı.
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

_V = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_V / "HAKEM_ortak"))
sys.path.insert(0, str(_V / "SINIR_ortak"))
import ortak  # noqa: E402  (DEĞİŞTİRİLMEDEN)
import revizyon_kontrol as rk  # noqa: E402  (DEĞİŞTİRİLMEDEN; full_skorlar, K_NEG, NEG_EK)
import sinir_kontrol as sk  # noqa: E402  (DEĞİŞTİRİLMEDEN; a1_gecis; içe aktarımda KOL["L50"] eklenir)
from ortak import WS, REF, SEEDLER, G10, Dur, ndcg_v, sha256  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ETIKET = "KIRMIZI kart H04 (KK-6); BETİMSEL; sınıf/iddia yok; yalnız valid; eğitim yok, test yok"
PROT = ("full", "maskeli", "pop100", "uni100", "kang")
PROT_ORN = ("pop100", "uni100")
KOLLAR = {"G": ("GRU4Rec", "H04_gru4rec_tam_s{s}"), "L50": ("SASRec", "baseline_L50_tam_s{s}")}
B_BOOT = 10000
RNG_BOOT = 20261014

# --- çalışma anı eklemeleri (ortak.py dosyası değişmez)
ortak.IZINLI_SINIF.add(("recbole.model.sequential_recommender.gru4rec", "GRU4Rec"))
ortak.KOL["G"] = (lambda s: f"ckpt/H04_gru4rec_tam_s{s}/GRU4Rec-best.pth", "sonuclar/muhurlu/H04_MUHUR.json",
                  lambda s: f"ckpt/H04_gru4rec_tam_s{s}/GRU4Rec-best.pth",
                  lambda s: ("json", f"runs/H04_gru4rec_tam_s{s}/h04_ayrinti.json", None))
MODEL_AD = {"G": "GRU4Rec", "L50": "SASRec", "ebeveyn": "SASRec"}


def kur_model(kol, seed, mod, rd, cihaz_bek):
    """ortak.kur'un model-parametreli kopyası (tek fark: Config(model=...) ve model sınıfı). Aynı denetimler:
    mühür → kısıtlı unpickler → eğitim config_dict + eval_args override → ckpt config farkı yalnız eval_* → veri (test silinir)."""
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.model.sequential_recommender import GRU4Rec, SASRec
    from recbole.trainer import Trainer
    from recbole.utils import init_seed
    import yaml

    sinif = {"GRU4Rec": GRU4Rec, "SASRec": SASRec}[MODEL_AD[kol]]
    muhur = ortak.muhur_kontrol(kol, seed)
    ck, _, _, cfgk = ortak.KOL[kol]
    cb = ortak.guvenli_yukle(WS / ck(seed))
    tur, rel, _ = cfgk(seed)
    if tur == "pth":
        cfg_dict = dict(ortak.guvenli_yukle(WS / rel)["config_dict"])
    else:
        cfg_dict = dict(json.loads((REF / rel).read_text(encoding="utf-8"))["config_dict"])
    if int(cfg_dict["seed"]) != int(seed):
        raise Dur(6, f"config seed {cfg_dict['seed']} ≠ {seed}")
    override = yaml.safe_load((WS / ortak.OVERRIDE[mod]).read_text(encoding="utf-8"))
    assert set(override) == {"eval_args"}
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    cfg_dict["eval_args"] = override["eval_args"]
    eski = os.getcwd()
    os.chdir(rd)
    try:
        config = Config(model=MODEL_AD[kol], dataset="ml-1m", config_dict=cfg_dict)
    finally:
        os.chdir(eski)
    if not str(config["device"]).startswith(cihaz_bek):
        raise Dur(5, f"RecBole cihazı {config['device']} ≠ {cihaz_bek}")
    eg, si = cb["config"].final_config_dict, config.final_config_dict
    fark = sorted(k for k in set(eg) | set(si)
                  if k not in ortak.YOL_CIHAZ and ortak.jsonable(eg.get(k)) != ortak.jsonable(si.get(k)))
    if set(fark) - ortak.IZINLI_FARK:
        raise Dur(6, f"eval_args dışında config farkı: {sorted(set(fark) - ortak.IZINLI_FARK)}")
    if config["enable_amp"] is not False:
        raise Dur(6, "enable_amp False değil")
    init_seed(config["seed"], config["reproducibility"])
    t0 = time.time()
    os.chdir(rd)
    try:
        dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)
    finally:
        os.chdir(eski)
    del test_data  # TEST KİLİTLİ
    veri_sn = time.time() - t0
    model = sinif(config, train_data.dataset).to(config["device"])
    del train_data
    model.load_state_dict(cb["state_dict"])
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    trainer = Trainer(config, model)
    trainer.tot_item_num = int(dataset.item_num)
    import types
    return types.SimpleNamespace(config=config, dataset=dataset, valid_data=valid_data, model=model, trainer=trainer,
                                 cb=cb, muhur=muhur, config_farki=fark, veri_sn=round(veri_sn, 1),
                                 uid_f=config["USER_ID_FIELD"], iid_f=config["ITEM_ID_FIELD"],
                                 L=int(config["MAX_ITEM_LIST_LENGTH"]), item_num=int(dataset.item_num),
                                 SEQ=model.ITEM_SEQ, SEQL=model.ITEM_SEQ_LEN, epoch=int(cb["epoch"]))


def yaz_json(p, d):
    Path(p).write_text(json.dumps(ortak.jsonable(d), ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- full + Kang
def full_ve_kang(ctx, seed, n_sinir):
    """R12 yolu: tam skorlar → full sıra, maskeli sıra (K3.5), Kang 5 çekiliş (R12 döngüsü aynen) + analitik."""
    t0 = time.time()
    U, T, S = rk.full_skorlar(ctx, n_sinir)
    tok = np.array([ctx.dataset.id2token(ctx.uid_f, int(u)) for u in U])
    hd = S[np.arange(len(U)), T]
    r_full = (S > hd[:, None]).sum(1)
    gid = ortak.gecmis_id(ctx)
    itemnum = ctx.item_num - 1
    a_u, M_u = [], []
    for j, u in enumerate(U):
        g = gid[int(u)][:-2]
        if gid[int(u)][-2] != T[j]:
            raise Dur(8, "valid hedefi geçmiş kurucusuyla uyuşmuyor")
        maske = np.zeros(ctx.item_num, dtype=bool)
        maske[g] = True
        maske[0] = True
        maske[T[j]] = False
        a_u.append(int(((S[j] > hd[j]) & ~maske).sum()))
        M_u.append(int(itemnum - len(np.unique(g))))
    a_u, M_u = np.array(a_u), np.array(M_u)
    sira_kang = np.argsort(np.array([int(x) for x in tok]), kind="stable")
    kang, hucre = {}, []
    for sn in rk.neg_seedleri(seed):
        rs = np.random.RandomState(sn)
        r_opt = np.zeros(len(U), dtype=np.int64)
        h = hashlib.sha256()
        for j in sira_kang:
            rated = set(gid[int(U[j])][:-2].tolist())
            rated.add(0)
            negs = []
            for _ in range(rk.K_NEG):
                t = rs.randint(1, itemnum + 1)
                while t in rated:
                    t = rs.randint(1, itemnum + 1)
                negs.append(t)
            negs = np.asarray(negs, dtype=np.int64)
            h.update(negs.tobytes())
            r_opt[j] = int((S[j][negs] > hd[j]).sum())
        kang[sn] = r_opt
        hucre.append({"neg_seed": sn, "ana": sn == seed, "ndcg@10": float(ndcg_v(r_opt).mean()),
                      "hit@10": float((r_opt < 10).mean()), "neg_sha256": h.hexdigest()})
    from scipy.stats import binom
    p = a_u / M_u
    P10 = binom.pmf(np.arange(10)[None, :], rk.K_NEG, p[:, None])
    e = P10 @ G10
    v = np.maximum(P10 @ G10 ** 2 - e ** 2, 0)
    emp = float(np.mean([c["ndcg@10"] for c in hucre]))
    se1 = float(np.sqrt(v.sum()) / len(U))
    analitik = {"E_ndcg@10": float(e.mean()), "se_tek_cekilis": se1,
                "z_5cekilis_ort": float((emp - e.mean()) / (se1 / np.sqrt(len(hucre))))}
    return {"tok": tok, "r_full": r_full, "a_u": a_u, "kang": kang, "kang_hucre": hucre, "analitik": analitik,
            "sure_sn": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------------- pop/uni
def resmi_alt(ctx, seed, n):
    """RecBole resmî örneklenmiş yolu (_neg_sample_batch_eval), init_seed(seed) sonrası ilk ≥n kullanıcı."""
    from recbole.utils import init_seed
    init_seed(seed, True)
    out = []
    with torch.no_grad():
        for batch in ctx.valid_data:
            inter, scores, pos_u, pos_i = ctx.trainer._neg_sample_batch_eval(batch)
            row_idx = batch[1]
            sc = scores[pos_u].float().cpu()
            hd = sc[torch.arange(len(pos_u)), pos_i]
            ust = (sc > hd.unsqueeze(1)).sum(1)
            uids = inter[ctx.uid_f]
            for j in range(len(pos_u)):
                out.append((int(uids[row_idx == j][0]), int(ust[j])))
            if len(out) >= n:
                break
    return out[:n]


def orneklenmis(ctx, seed, n_sinir, resmi_n):
    from recbole.utils import init_seed
    t0 = time.time()
    resmi = resmi_alt(ctx, seed, resmi_n) if resmi_n else []
    init_seed(seed, True)
    kay, neg_sha = sk.a1_gecis(ctx, n_sinir)
    arr = np.array([k[1:] for k in kay], dtype=np.int64)
    tok = np.array([ctx.dataset.id2token(ctx.uid_f, k[0]) for k in kay])
    hiz = {k[0]: k[1] for k in kay}
    resmi_fark = sum(1 for u, r in resmi if hiz.get(u) != r)
    return {"tok": tok, "sira": arr[:, 0], "esit": arr[:, 1], "aday": arr[:, 2], "neg_sha256": neg_sha,
            "resmi_n": len(resmi), "resmi_fark": int(resmi_fark), "sure_sn": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------------- kos
def cmd_kos(a):
    t_bas = time.time()
    s = a.seed
    rd = Path(a.out).resolve().parent
    rd.mkdir(parents=True, exist_ok=True)
    kayit = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "etiket": ETIKET, "seed": s,
             "duman": a.duman, "resmi_n": a.resmi_n, "betik_sha256": sha256(Path(__file__).resolve()),
             "ortak_sha256": sha256(Path(ortak.__file__).resolve()), "revizyon_kontrol_sha256": sha256(Path(rk.__file__).resolve()),
             "sinir_kontrol_sha256": sha256(Path(sk.__file__).resolve())}
    kim, muhur, param, sure, cfark, epoch = {}, {}, {}, {}, {}, {}
    tab = None
    kang_ek = {}
    try:
        # ---------- R12 yolunun kimliği: aynı Kang döngüsü ebeveyn checkpoint'inde HAKEM_R12 sıralarını üretmeli
        ctx = kur_model("ebeveyn", s, "full", rd / "_ebeveyn_full", "cpu")
        fe = full_ve_kang(ctx, s, a.duman)
        r12 = pd.read_csv(REF / f"runs/HAKEM_R12_s{s}/r12_kullanici.csv.gz", dtype={"user_id": str}).set_index("user_id")
        r12 = r12.loc[fe["tok"]]
        kim["R12_yolu_ebeveyn"] = {f"n{sn}_sira_farkli": int((r12[f"sira_n{sn}"].values != fe["kang"][sn]).sum())
                                   for sn in rk.neg_seedleri(s)}
        kim["R12_yolu_ebeveyn"]["gecti"] = all(v == 0 for v in kim["R12_yolu_ebeveyn"].values())
        kang_neg_sha = {"ebeveyn": [c["neg_sha256"] for c in fe["kang_hucre"]]}
        del ctx
        shutil.rmtree(rd / "_ebeveyn_full", ignore_errors=True)
        print(f"[betimsel] s{s} R12 yolu kimliği (ebeveyn Kang 5 çekiliş): "
              f"{'GEÇTİ' if kim['R12_yolu_ebeveyn']['gecti'] else 'TUTMADI'}", flush=True)
        if not kim["R12_yolu_ebeveyn"]["gecti"] and not a.duman:  # duman alt kümesinde RNG akışı farklı: atlanır
            raise Dur(9, "R12 yolu kimliği tutmadı")
        orn_sha = {}
        for kol, (mad, run_k) in KOLLAR.items():
            run = run_k.format(s=s)
            # ---------- full + maskeli + Kang
            ctx = kur_model(kol, s, "full", rd / f"_{kol}_full", "cpu")
            muhur[kol] = ctx.muhur
            param[kol] = int(sum(p.numel() for p in ctx.model.parameters()))
            cfark[f"{kol}_full"] = ctx.config_farki
            epoch[kol] = ctx.epoch
            fk = full_ve_kang(ctx, s, a.duman)
            sure[f"{kol}_full_kang"] = fk["sure_sn"]
            kang_neg_sha[kol] = [c["neg_sha256"] for c in fk["kang_hucre"]]
            del ctx
            shutil.rmtree(rd / f"_{kol}_full", ignore_errors=True)
            # teşhis csv'si (yeniden kullanılan full/maskeli) ile kimlik
            tp = WS / f"varyantlar/H04_teshis/cikti/puan_{run}.csv"
            te = pd.read_csv(tp, dtype={"user_id": str}).set_index("user_id").loc[fk["tok"]]
            k = {"teshis_csv": str(tp.relative_to(WS)), "teshis_csv_sha256": sha256(tp),
                 "full_sira_farkli": int((te["sira_cpu"].values != fk["r_full"]).sum()),
                 "maskeli_sira_farkli": int((te["sira_maskeli"].values != fk["a_u"]).sum()),
                 "colab_sira": ortak.sira_kimlik(dict(zip(fk["tok"], fk["r_full"])), te["sira_colab"].to_dict()),
                 "maskeli_le_full_ihlal": int((fk["a_u"] > fk["r_full"]).sum())}
            k["gecti"] = k["full_sira_farkli"] == 0 and k["maskeli_sira_farkli"] == 0 and k["maskeli_le_full_ihlal"] == 0
            kim[f"{kol}_full_maskeli"] = k
            print(f"[betimsel] s{s} {kol} full/maskeli ↔ teşhis csv: full fark {k['full_sira_farkli']}, maskeli fark "
                  f"{k['maskeli_sira_farkli']} → {'GEÇTİ' if k['gecti'] else 'TUTMADI'}", flush=True)
            if not k["gecti"]:
                raise Dur(9, f"{kol} full/maskeli kimliği tutmadı")
            if tab is None:
                tab = pd.DataFrame({"user_id": fk["tok"]})
                tab["gecmis_uzunlugu"] = te["gecmis_uzunlugu"].values
            elif list(tab["user_id"]) != list(fk["tok"]):
                raise Dur(8, "kullanıcı sırası kollar arasında farklı")
            tab[f"sira_{kol}_full"] = te["sira_cpu"].values          # yeniden kullanılan değer
            tab[f"sira_{kol}_maskeli"] = te["sira_maskeli"].values   # yeniden kullanılan değer
            for sn in rk.neg_seedleri(s):
                tab[f"sira_{kol}_kang_n{sn}"] = fk["kang"][sn]
            kang_ek[kol] = {"hucre": fk["kang_hucre"], "analitik": fk["analitik"]}
            # ---------- pop100 / uni100
            for prot in PROT_ORN:
                ctx = kur_model(kol, s, prot, rd / f"_{kol}_{prot}", "cpu")
                cfark[f"{kol}_{prot}"] = ctx.config_farki
                o = orneklenmis(ctx, s, a.duman, a.resmi_n)
                sure[f"{kol}_{prot}"] = o["sure_sn"]
                del ctx
                shutil.rmtree(rd / f"_{kol}_{prot}", ignore_errors=True)
                ser = pd.Series(o["sira"], index=o["tok"])
                if a.duman:  # yalnız duman: alt küme kesişimi (tam koşumda küme eşitliği zorunlu)
                    tab = tab[tab["user_id"].isin(ser.index)].reset_index(drop=True)
                    ser = ser[ser.index.isin(tab["user_id"])]
                ko = pd.Index(tab["user_id"])
                if set(ser.index) != set(ko):
                    raise Dur(8, f"{kol} {prot}: kullanıcı kümesi farklı")
                tab[f"sira_{kol}_{prot}"] = ser.loc[ko].values
                kk = {"resmi_yol_n": o["resmi_n"], "resmi_yol_sira_farkli": o["resmi_fark"], "neg_sha256": o["neg_sha256"],
                      "aday_ort": float(o["aday"].mean()), "esitli_kullanici": int((o["esit"] > 0).sum())}
                if kol == "L50" and not a.duman:
                    ref = ortak.ref_preds(f"baseline_L50_{prot}_s{s}")
                    rm = ortak.ref_metrics(f"baseline_L50_{prot}_s{s}")
                    kk["preds_valid_sira_farkli"] = int((ref.loc[ser.index, "sira_0"].values != ser.values).sum())
                    kk["4hane"] = [round(float(ndcg_v(ser.values).mean()), 4) == rm["val_ndcg@10"],
                                   round(float((ser.values < 10).mean()), 4) == rm["val_hit@10"]]
                    a1h = pd.read_csv(WS / "sonuclar/SINIR_A1_hucre.csv")
                    a1s = a1h[(a1h.kol == "L50") & (a1h.protokol == prot) & (a1h.neg_seed == s) & (a1h.model_seed == s)]
                    kk["SINIR_A1_neg_sha256_ayni"] = bool(a1s["neg_sha256"].iloc[0] == o["neg_sha256"])
                kk["gecti"] = (kk["resmi_yol_sira_farkli"] == 0 and kk.get("preds_valid_sira_farkli", 0) == 0
                               and all(kk.get("4hane", [True])) and kk.get("SINIR_A1_neg_sha256_ayni", True) is not False)
                kim[f"{kol}_{prot}"] = kk
                orn_sha.setdefault(prot, {})[kol] = o["neg_sha256"]
                print(f"[betimsel] s{s} {kol} {prot}: NDCG {ndcg_v(ser.values).mean():.4f}; resmî yol {o['resmi_n']} kullanıcı "
                      f"fark {o['resmi_fark']}; ref fark {kk.get('preds_valid_sira_farkli', '-')} → "
                      f"{'GEÇTİ' if kk['gecti'] else 'TUTMADI'} ({o['sure_sn']} s)", flush=True)
                if not kk["gecti"]:
                    raise Dur(9, f"{kol} {prot} kimliği tutmadı")
        # ---------- K9 negatif eşliği (G = L50) ve Kang negatif eşliği
        kim["K9_negatif"] = {prot: orn_sha[prot]["G"] == orn_sha[prot]["L50"] for prot in PROT_ORN}
        kim["kang_negatif_kollar_ayni"] = kang_neg_sha["G"] == kang_neg_sha["L50"] == kang_neg_sha["ebeveyn"]
        print(f"[betimsel] s{s} K9 negatif sha256 G=L50: {kim['K9_negatif']}; Kang negatifleri üç kolda aynı: "
              f"{kim['kang_negatif_kollar_ayni']}", flush=True)
    except Dur as e:
        kayit.update({"kimlik": kim, "hata": str(e)})
        yaz_json(rd / "betimsel_tani.json", kayit)
        print(f"[betimsel] DUR rc={e.rc}: {e}", flush=True)
        return e.rc
    tab.to_csv(rd / "betimsel_kullanici.csv.gz", index=False, compression="gzip")
    # ---------- seed özeti (betimsel)
    ek = {"duman_n": a.duman}
    deger = {}
    for kol in KOLLAR:
        for prot in PROT:
            if prot == "kang":
                r5 = [tab[f"sira_{kol}_kang_n{sn}"].values for sn in rk.neg_seedleri(s)]
                nd = float(np.mean([ndcg_v(r).mean() for r in r5]))
                hr = float(np.mean([(r < 10).mean() for r in r5]))
                ek[f"betimsel_{kol}_kang_ndcg@10_ana"] = float(ndcg_v(r5[0]).mean())
            else:
                r = tab[f"sira_{kol}_{prot}"].values
                nd, hr = float(ndcg_v(r).mean()), float((r < 10).mean())
            deger[(kol, prot)] = nd
            ek[f"betimsel_{kol}_{prot}_ndcg@10"] = nd
            ek[f"betimsel_{kol}_{prot}_hit@10"] = hr
        for prot in PROT[1:]:
            ek[f"betimsel_{kol}_oran_{prot}_full"] = deger[(kol, prot)] / deger[(kol, "full")]
        ek[f"betimsel_{kol}_kang_analitik_ndcg@10"] = kang_ek[kol]["analitik"]["E_ndcg@10"]
        ek[f"betimsel_{kol}_kang_analitik_z"] = kang_ek[kol]["analitik"]["z_5cekilis_ort"]
    for prot in PROT:
        ek[f"betimsel_G-S_{prot}_ndcg@10"] = deger[("G", prot)] - deger[("L50", prot)]
    ek["betimsel_K9_negatif_ayni"] = int(all(kim["K9_negatif"].values()))
    ek["betimsel_kimlik_gecti"] = 1
    kv = sk.kova3(tab["gecmis_uzunlugu"].values)
    alt = {}
    for g in ("gecmis_le50", "gecmis_51_200", "gecmis_gt200"):
        alt[f"n_{g}"] = int((kv == g).sum())
        for kol in KOLLAR:
            for prot in ("full", "maskeli", "pop100", "uni100"):
                alt[f"{kol}_{prot}_ndcg@10_{g}"] = round(float(ndcg_v(tab[f"sira_{kol}_{prot}"].values[kv == g]).mean()), 6)
    ek["alt_grup"] = alt
    kayit.update({"kimlik": kim, "muhur": muhur, "param_sayisi": param, "en_iyi_epoch": epoch, "config_farki": cfark,
                  "kang": kang_ek, "sure_sn": sure, "ortam": ortak.ortam(), "toplam_sn": round(time.time() - t_bas, 1)})
    yaz_json(rd / "betimsel_tani.json", kayit)
    m = {"egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
         "cihaz": f"{ortak.cihaz_adi()} — yalnız çıkarım (H04 betimsel, KIRMIZI kart)", "param_sayisi": param["G"],
         "param_sayisi_kol": param, "degerlendirme_sure_sn": round(time.time() - t_bas, 2)}
    m.update(ek)
    yaz_json(a.out, m)
    print(f"[betimsel] s{s} bitti ({time.time() - t_bas:.1f} s)", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------- birleştir
def cmd_birlestir(a):
    seedler = []
    for s in SEEDLER:
        d = WS / f"runs/H04_betimsel_s{s}/.done"
        if d.exists() and json.loads(d.read_text(encoding="utf-8")).get("rc") == 0:
            seedler.append(s)
    if not seedler:
        print("[birlestir] biten koşum yok", flush=True)
        return 2
    T = {s: pd.read_csv(WS / f"runs/H04_betimsel_s{s}/betimsel_kullanici.csv.gz", dtype={"user_id": str}).set_index("user_id")
         for s in seedler}
    users = T[seedler[0]].index
    for s in seedler:
        assert set(T[s].index) == set(users)
        T[s] = T[s].loc[users]

    def kul(kol, prot, s, met="ndcg@10"):
        f = ndcg_v if met == "ndcg@10" else (lambda r: (np.asarray(r) < 10).astype(float))
        if prot == "kang":
            return np.mean([f(T[s][f"sira_{kol}_kang_n{sn}"].values) for sn in rk.neg_seedleri(s)], 0)
        return f(T[s][f"sira_{kol}_{prot}"].values)

    def ozet(v):
        v = np.asarray(v, float)
        return {"seed": {str(s): float(x) for s, x in zip(seedler, v)}, "ort": float(v.mean()),
                "sd": float(v.std(ddof=1)) if len(v) > 1 else None}

    out = {"zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "etiket": ETIKET,
           "uyari": ("H04 kartı KIRMIZI (replikasyon kapısı üst uç, KK-6 ile kapandı). Bu dosya YALNIZ BETİMSELDİR: "
                     "B-a/B-b/B-c sınıfları, karar kuralı, tam ayrışma ve eşikler UYGULANMADI; model sıralaması iddiası kurulmaz."),
           "seedler": seedler, "eksik_seed": [s for s in SEEDLER if s not in seedler],
           "betik_sha256": sha256(Path(__file__).resolve()),
           "kollar": {"G": "GRU4Rec (RecBole 1.2.1 varsayılan), H04_gru4rec_tam_s*", "S": "SASRec L50 (A100), baseline_L50_tam_s*"},
           "kaynak_basamak": {"full": "H04_teshis puan csv sira_cpu (yeniden kullanıldı; bu koşumda yeniden hesaplanıp birebir doğrulandı)",
                              "maskeli": "H04_teshis puan csv sira_maskeli (K3.5; yeniden kullanıldı, birebir doğrulandı)",
                              "pop100": "SINIR A1 hızlı skor yolu, ana negatif seed = model seed'i",
                              "uni100": "SINIR A1 hızlı skor yolu, ana negatif seed = model seed'i",
                              "kang": "R12 yolu, 5 çekiliş {s,101,202,303,404} ortalaması"},
           "kosum": {}, "deger": {}, "oran": {}, "fark_G-S": {}, "oran_fark_G-S": {}, "kang_analitik": {}}
    for s in seedler:
        t = json.loads((WS / f"runs/H04_betimsel_s{s}/betimsel_tani.json").read_text(encoding="utf-8"))
        out["kosum"][str(s)] = {"run": f"H04_betimsel_s{s}", "kimlik": t["kimlik"], "toplam_sn": t["toplam_sn"],
                                "param_sayisi": t["param_sayisi"], "en_iyi_epoch": t["en_iyi_epoch"]}
        out["kang_analitik"][str(s)] = {k: {"E_ndcg@10": v["analitik"]["E_ndcg@10"], "z": v["analitik"]["z_5cekilis_ort"],
                                            "ana_ndcg@10": v["hucre"][0]["ndcg@10"]} for k, v in t["kang"].items()}
    rows = []
    kolad = {"G": "GRU4Rec", "L50": "SASRec_L50"}
    for met in ("ndcg@10", "hit@10"):
        for kol in KOLLAR:
            for prot in PROT:
                v = [float(kul(kol, prot, s, met).mean()) for s in seedler]
                out["deger"].setdefault(met, {}).setdefault(kolad[kol], {})[prot] = ozet(v)
                rows.append({"olcu": "deger", "metrik": met, "kol": kolad[kol], "protokol": prot, **{f"s{s}": x for s, x in zip(seedler, v)},
                             "ort": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None})
            for prot in PROT[1:]:
                v = [float(kul(kol, prot, s, met).mean() / kul(kol, "full", s, met).mean()) for s in seedler]
                out["oran"].setdefault(met, {}).setdefault(kolad[kol], {})[f"{prot}/full"] = ozet(v)
                rows.append({"olcu": "oran", "metrik": met, "kol": kolad[kol], "protokol": f"{prot}/full",
                             **{f"s{s}": x for s, x in zip(seedler, v)}, "ort": float(np.mean(v)),
                             "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None})
        for prot in PROT:
            v = [float(kul("G", prot, s, met).mean() - kul("L50", prot, s, met).mean()) for s in seedler]
            du = np.mean([kul("G", prot, s, met) - kul("L50", prot, s, met) for s in seedler], 0)
            ga = ortak.boot_ga(du, B=B_BOOT, rng_seed=RNG_BOOT)
            d = ozet(v)
            d.update({"kullanici_ort_fark": float(du.mean()), "kullanici_GA95": ga,
                      "not": "seed başına değerler nominal seed eşlemesi (G_s − S_s); GA kullanıcı düzeyi, seed varyansı hariç"})
            out["fark_G-S"].setdefault(met, {})[prot] = d
            rows.append({"olcu": "fark_G-S", "metrik": met, "kol": "G-S", "protokol": prot, **{f"s{s}": x for s, x in zip(seedler, v)},
                         "ort": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                         "ga95_alt": ga[0], "ga95_ust": ga[1]})
        for prot in PROT[1:]:
            rg = [out["oran"][met]["GRU4Rec"][f"{prot}/full"]["seed"][str(s)] for s in seedler]
            rs_ = [out["oran"][met]["SASRec_L50"][f"{prot}/full"]["seed"][str(s)] for s in seedler]
            v = [g - x for g, x in zip(rg, rs_)]
            out["oran_fark_G-S"].setdefault(met, {})[f"{prot}/full"] = ozet(v)
            rows.append({"olcu": "oran_fark_G-S", "metrik": met, "kol": "G-S", "protokol": f"{prot}/full",
                         **{f"s{s}": x for s, x in zip(seedler, v)}, "ort": float(np.mean(v)),
                         "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None})
    # mekanik değişmez sağlaması (betimsel; karar değil)
    out["saglama"] = {
        "maskeli_le_full_ihlal": {str(s): {k: int((T[s][f"sira_{k}_maskeli"] > T[s][f"sira_{k}_full"]).sum()) for k in KOLLAR}
                                  for s in seedler},
        "pop100_lt_uni100": {str(s): {kolad[k]: bool(ndcg_v(T[s][f"sira_{k}_pop100"].values).mean()
                                                     < ndcg_v(T[s][f"sira_{k}_uni100"].values).mean()) for k in KOLLAR}
                             for s in seedler},
        "kang_gt_uni100": {str(s): {kolad[k]: bool(kul(k, "kang", s).mean() > kul(k, "uni100", s).mean()) for k in KOLLAR}
                           for s in seedler}}
    yaz_json(WS / "sonuclar/H04_betimsel.json", out)
    pd.DataFrame(rows).to_csv(WS / "sonuclar/H04_betimsel.csv", index=False, float_format="%.6f")
    print("[birlestir] → sonuclar/H04_betimsel.json, sonuclar/H04_betimsel.csv", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("kos")
    k.add_argument("--seed", type=int, required=True, choices=SEEDLER)
    k.add_argument("--out", required=True)
    k.add_argument("--duman", type=int, default=0)
    k.add_argument("--resmi-n", type=int, default=400)
    alt.add_parser("birlestir")
    a = ap.parse_args()
    if torch.cuda.is_available():
        print("UYARI: bu betik yerel CPU içindir", flush=True)
    return {"kos": cmd_kos, "birlestir": cmd_birlestir}[a.komut](a)


if __name__ == "__main__":
    sys.exit(main())
