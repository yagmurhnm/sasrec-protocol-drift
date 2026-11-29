#!/usr/bin/env python3
"""Faz 1.5 G2: nitel panel verisi. Ebeveyn baseline_ithal_s42 için valid'de maskesiz ve geçmiş-maskeli top-10
listeleri (YALNIZ ÇIKARIM; eğitim yok, test yok).

Makale için sonradan eklendi (deney-gelistirici, 2026-10-12). Onaylı kalem: G2.

Skor yolu ve geçmiş kuralı `sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py` ile aynıdır. Bu betik o modülün
`yukle`, `egitim_gecmisi` ve `RUNLAR` nesnelerini içe aktarır, kopyalamaz.
  * skor: Trainer._full_sort_batch_eval(valid batch). Padding öğesi 0 RecBole tarafından -inf yapılır.
  * maske: kullanıcının train öğeleri. Ham dosya kullanıcı içinde float32 ts'ye göre kararlı biçimde sıralanır ve
    son 2 öğe (valid + test) atılır. Test öğesinin kimliğine bakılmaz.
  * maskeli liste: geçmiş öğelerinin skoru -inf yapıldıktan sonra alınan top-10. Hedef hiçbir zaman maskelenmez.
    (ML-1M'de hedef_gecmiste = 0 / 6040, yine de açıkça dışlanır.)
Ek olarak: checkpoint sha256 değeri MUHUR.json ile karşılaştırılır (maskeli_yeniden_puanla.py bu denetimi yapmıyordu).

Kullanıcı seçim ölçütü, koşumdan ÖNCE `sonuclar/faz15-betik/G1_G2_beklenti.md` §G2'de yazıldı ve burada birebir
uygulanır. 4 kullanıcı seçilir, rng = np.random.default_rng(20261012):
  T1, T2  d_u == floor(medyan d) VE g_u == floor(medyan g); aday < 2 ise |d_u - medyan| <= 1
  K       r_u >= 10 VE m_u < 10  (maske hedefi top-10'a sokuyor)
  D       d_u == 0               (hedefin üstünde geçmiş öğesi yok; sıra değişmiyor)
  r_u: maskesiz sıra (0 tabanlı); m_u: maskeli sıra; d_u = r_u - m_u; g_u: maskesiz top-10'daki geçmiş öğesi sayısı.
Her seçimde aday kümesi user_id'ye göre (sayısal) sıralanır, önceki seçimler kümeden çıkarılır ve rng.choice uygulanır.

Mekanik denetimler (biri tutmazsa rc != 0 döner):
  (i)   r, m, d ve g değerleri cikti/maskeli_baseline_ithal_s42.csv ile 6040/6040 kullanıcıda eşit olmalı   rc=7
  (ii)  maskesiz top-10, runs/baseline_ithal_s42/preds_valid.csv top10_item_id ile eşit olmalı. Küme farkı
        varsa rc=8. Yalnız sıra farkı varsa sayılır ve raporlanır.
  (iii) maskeli top-10'da geçmiş öğesi bulunmamalı                                                      rc=9

Kullanım (workspace kökünden):
  <venv>/bin/python sonuclar/faz15-betik/g2_nitel_panel.py --tmp <scratch>
Çıktı: sonuclar/G2_nitel_panel.csv, sonuclar/G2_nitel_panel.md
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "sonuclar/hata-analizi-betik"))
import maskeli_yeniden_puanla as MYP  # noqa: E402  (aynı skor/geçmiş yolu)

from recbole.config import Config  # noqa: E402
from recbole.data import create_dataset, data_preparation  # noqa: E402
from recbole.model.sequential_recommender import SASRec  # noqa: E402
from recbole.trainer import Trainer  # noqa: E402
from recbole.utils import init_seed  # noqa: E402
import recbole  # noqa: E402

torch.use_deterministic_algorithms(True)

RUN = "baseline_ithal_s42"
SEED_SECIM = 20261012
K = 10
OUT_CSV = WS / "sonuclar/G2_nitel_panel.csv"
OUT_MD = WS / "sonuclar/G2_nitel_panel.md"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def oge_tablosu():
    df = pd.read_csv(WS / "data/ml-1m/ml-1m.item", sep="\t", dtype=str)
    df.columns = ["item_id", "baslik", "yil", "tur"]
    return {r.item_id: (r.baslik, r.yil, r.tur) for r in df.itertuples(index=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True, help="RecBole log/ckpt dizinleri için scratch klasörü")
    a = ap.parse_args()
    tmp = Path(a.tmp).resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = datetime.now(timezone.utc)

    # --- Mühür --------------------------------------------------------------------------------
    ck_p, cfg_p = MYP.RUNLAR[RUN]
    muhur = json.loads((WS / "sonuclar/muhurlu/MUHUR.json").read_text(encoding="utf-8"))["checkpointler"]
    sha_ck, sha_cfg = sha256(WS / ck_p), sha256(WS / cfg_p)
    if sha_ck != muhur["seed_42/SASRec-best.pth"]["sha256"] or sha_cfg != muhur["seed_42/SASRec-last.pth"]["sha256"]:
        print("[g2] DUR: sha256 mühürle uyuşmuyor", flush=True)
        return 3
    print(f"[g2] mühür tamam: best {sha_ck[:12]}…, last {sha_cfg[:12]}…", flush=True)

    # --- Model ve veri: maskeli_yeniden_puanla.main ile aynı kurulum ----------------------------
    gec = MYP.egitim_gecmisi()
    cb = MYP.yukle(WS / ck_p)  # kısıtlı unpickler (izin listesi)
    cfg_dict = dict(MYP.yukle(WS / cfg_p)["config_dict"])
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(tmp / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    cfg_dict["device"] = "cpu"
    cfg_dict["use_gpu"] = False
    os.chdir(tmp)
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    assert str(config["device"]) == "cpu"
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, _test_YOK = data_preparation(config, dataset)  # test KULLANILMAZ
    model = SASRec(config, train_data.dataset)
    model.load_state_dict(cb["state_dict"])
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    trainer = Trainer(config, model)
    trainer.tot_item_num = valid_data._dataset.item_num
    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]

    kul = {}
    with torch.no_grad():
        for batch in valid_data:
            inter, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
            uids = inter[uid_f][pos_u].tolist()
            for j, u in enumerate(uids):
                ut = dataset.id2token(uid_f, u)
                tr, v_it, _v_ts, _son, _ilk = gec[ut]
                ht = dataset.id2token(iid_f, int(pos_i[j]))
                assert ht == v_it, (ut, ht, v_it)
                sc = scores[pos_u[j]]
                hs = sc[pos_i[j]]
                hid = torch.as_tensor(dataset.token2id(iid_f, tr), dtype=torch.long)
                gmask = torch.zeros(sc.shape[0], dtype=torch.bool)
                gmask[hid] = True
                gmask[int(pos_i[j])] = False  # hedef asla maskelenmez
                ust = sc > hs
                top_ms = torch.topk(sc, K)
                scm = sc.masked_fill(gmask, float("-inf"))
                top_m = torch.topk(scm, K)
                kul[ut] = {
                    "hedef": ht,
                    "r": int(ust.sum()), "m": int((ust & ~gmask).sum()),
                    "d": int((ust & gmask).sum()), "g": int(gmask[top_ms.indices].sum()),
                    "gecmis_len": len(tr), "gecmis_son5": tr[-5:],
                    "ms": [(dataset.id2token(iid_f, int(i)), float(s)) for i, s in zip(top_ms.indices, top_ms.values)],
                    "mk": [(dataset.id2token(iid_f, int(i)), float(s)) for i, s in zip(top_m.indices, top_m.values)],
                    "gset": set(tr), "hedef_skor": float(hs),
                    "m_gecmis_top10": int(gmask[top_m.indices].sum()),
                }
    n = len(kul)
    print(f"[g2] {n} kullanıcı puanlandı", flush=True)

    # --- (i) maskeli CSV ile tutarlılık ---------------------------------------------------------
    ref = pd.read_csv(WS / f"sonuclar/hata-analizi-betik/cikti/maskeli_{RUN}.csv", dtype={"user_id": str, "hedef_item_id": str})
    uyusmayan = [r.user_id for r in ref.itertuples(index=False)
                 if (kul[r.user_id]["hedef"], kul[r.user_id]["r"], kul[r.user_id]["m"], kul[r.user_id]["d"], kul[r.user_id]["g"])
                 != (r.hedef_item_id, r.sira_maskesiz, r.sira_maskeli, r.gecmis_ustte, r.gecmis_top10)]
    if len(ref) != n or uyusmayan:
        print(f"[g2] DUR (i): maskeli CSV ile uyuşmayan {len(uyusmayan)} kullanıcı: {uyusmayan[:10]}", flush=True)
        return 7
    # --- (ii) preds_valid top10 ile tutarlılık --------------------------------------------------
    pv = pd.read_csv(WS / f"runs/{RUN}/preds_valid.csv", dtype={"user_id": str, "top10_item_id": str})
    sira_farki, kume_farki = [], []
    for r in pv.itertuples(index=False):
        a_ = [x for x, _ in kul[r.user_id]["ms"]]
        b_ = r.top10_item_id.split()
        if a_ != b_:
            (sira_farki if set(a_) == set(b_) else kume_farki).append(r.user_id)
    if kume_farki:
        print(f"[g2] DUR (ii): maskesiz top-10 kümesi preds_valid ile farklı: {kume_farki[:10]}", flush=True)
        return 8
    # --- (iii) maskeli listede geçmiş öğesi yok --------------------------------------------------
    sizan = [u for u, v in kul.items() if v["m_gecmis_top10"] != 0]
    if sizan:
        print(f"[g2] DUR (iii): maskeli top-10'da geçmiş öğesi: {sizan[:10]}", flush=True)
        return 9
    print(f"[g2] denetimler tamam: (i) 6040/6040, (ii) küme farkı 0, sıra farkı {len(sira_farki)}, (iii) 0", flush=True)

    # --- Önceden yazılmış seçim ölçütü -----------------------------------------------------------
    uids = sorted(kul, key=int)
    d = np.array([kul[u]["d"] for u in uids])
    g = np.array([kul[u]["g"] for u in uids])
    r = np.array([kul[u]["r"] for u in uids])
    m = np.array([kul[u]["m"] for u in uids])
    med_d_ham, med_g_ham = float(np.median(d)), float(np.median(g))
    med_d, med_g = int(np.floor(med_d_ham)), int(np.floor(med_g_ham))
    rng = np.random.default_rng(SEED_SECIM)
    secilen, kume_bilgi = [], {}

    def sec(ad, maske, adet):
        aday = [u for u, ok in zip(uids, maske) if ok and u not in [s for _, s in secilen]]
        kume_bilgi[ad] = len(aday)
        if len(aday) < adet:
            return False
        for u in rng.choice(np.array(aday, dtype=object), size=adet, replace=False):
            secilen.append((ad, str(u)))
        return True

    tip_kural = f"d_u == {med_d} VE g_u == {med_g}"
    if not sec("T", (d == med_d) & (g == med_g), 2):
        tip_kural = f"|d_u - {med_d}| <= 1 (genişletilmiş; d==medyan VE g==medyan kümesi {kume_bilgi['T']} < 2)"
        assert sec("T", np.abs(d - med_d) <= 1, 2)
    assert sec("K", (r >= 10) & (m < 10), 1), "K kümesi boş"
    assert sec("D", d == 0, 1), "D kümesi boş"
    etiket = {}
    sayac = {"T": 0}
    for ad, u in secilen:
        if ad == "T":
            sayac["T"] += 1
            etiket[u] = f"T{sayac['T']}"
        else:
            etiket[u] = ad
    print(f"[g2] seçim: {[(etiket[u], u) for _, u in secilen]}  kümeler {kume_bilgi}", flush=True)

    # --- Çıktı CSV --------------------------------------------------------------------------------
    oge = oge_tablosu()
    alanlar = ["kategori", "user_id", "liste", "konum", "item_id", "film_adi", "yil", "tur", "skor", "gecmiste", "hedef_mi",
               "hedef_item_id", "hedef_film_adi", "hedef_sira0_maskesiz", "hedef_sira0_maskeli", "gecmis_ustte_d",
               "gecmis_top10_maskesiz_g", "gecmis_uzunlugu"]
    satirlar = []
    for _, u in secilen:
        v = kul[u]
        for liste, ad in (("ms", "maskesiz"), ("mk", "maskeli")):
            for k, (it, s) in enumerate(v[liste], 1):
                b, y, t = oge.get(it, ("?", "?", "?"))
                satirlar.append({
                    "kategori": etiket[u], "user_id": u, "liste": ad, "konum": k, "item_id": it, "film_adi": b, "yil": y,
                    "tur": t, "skor": round(s, 4), "gecmiste": int(it in v["gset"]), "hedef_mi": int(it == v["hedef"]),
                    "hedef_item_id": v["hedef"], "hedef_film_adi": oge.get(v["hedef"], ("?",))[0],
                    "hedef_sira0_maskesiz": v["r"], "hedef_sira0_maskeli": v["m"], "gecmis_ustte_d": v["d"],
                    "gecmis_top10_maskesiz_g": v["g"], "gecmis_uzunlugu": v["gecmis_len"]})
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)

    # --- Çıktı MD ---------------------------------------------------------------------------------
    betik_sha = sha256(Path(__file__).resolve())
    myp_sha = sha256(WS / "sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py")
    bek_sha = sha256(WS / "sonuclar/faz15-betik/G1_G2_beklenti.md")
    L = []
    L.append("# G2: nitel panel verisi (ebeveyn baseline_ithal_s42, valid, maskesiz ve geçmiş-maskeli top-10)\n")
    L.append(f"*Üretim {t0.isoformat(timespec='seconds')} · `sonuclar/faz15-betik/g2_nitel_panel.py` (sha256 `{betik_sha}`) · "
             "makale için sonradan eklendi (deney-gelistirici, Faz 1.5 G2). Yalnız çıkarım: eğitim yok, test yok.*\n")
    L.append("## Seçim ölçütü (koşumdan önce yazıldı)\n")
    L.append(f"Ölçüt `sonuclar/faz15-betik/G1_G2_beklenti.md` §G2'de koşumdan ÖNCE yazıldı (dosya sha256 `{bek_sha}`). "
             f"RNG `np.random.default_rng({SEED_SECIM})`. Her seçimde aday kümesi user_id'ye göre sıralanır, önceki seçimler "
             "çıkarılır ve `rng.choice` uygulanır. Seçim sırası T, K, D'dir.\n")
    L.append("- r_u: maskesiz sıra (0 tabanlı, RecBole full; geçmiş aday kümesinde). m_u: maskeli sıra (train öğeleri aday "
             "dışı). d_u = r_u − m_u, hedefin üstündeki geçmiş öğesi sayısıdır. g_u: maskesiz top-10'daki geçmiş öğesi sayısı.")
    L.append(f"- Popülasyon (n = {n}): medyan(d) = {med_d_ham:g}, medyan(g) = {med_g_ham:g}. Ortalama g = {g.mean():.4f} "
             f"(maskeli_ozet.json ort_gecmis_top10 ile karşılaştırılabilir).")
    L.append(f"- **T1, T2 (tipik):** {tip_kural}. Aday küme büyüklüğü: {kume_bilgi['T']}. Gerekçe (§A2): maskelemenin "
             "tipik etkisi gösterilir, en çarpıcı kullanıcı seçilmez (saman adam yasak).")
    L.append(f"- **K (maske hedefi top-10'a sokuyor):** r_u ≥ 10 VE m_u < 10. Aday küme büyüklüğü: {kume_bilgi['K']} "
             f"(= {kume_bilgi['K'] / n:.2%} kullanıcı; HR@10 artışını oluşturan küme). Uç örnek seçilmez, rastgele 1 kullanıcı alınır.")
    L.append(f"- **D (sıra değişmiyor, kontrol):** d_u = 0. Aday küme büyüklüğü: {kume_bilgi['D']} "
             f"(= {kume_bilgi['D'] / n:.2%}). Maskelemenin her kullanıcının sırasını değiştirmediğini gösterir.\n")
    L.append("**Figür başlığı için önerilen ölçüt cümlesi:** \"Kullanıcılar önceden yazılmış bir kuralla seçildi (seed "
             f"{SEED_SECIM}): iki tipik kullanıcı (geçmiş-üstte sayısı ve top-10'daki geçmiş öğesi sayısı popülasyon "
             "medyanında), maskelemenin hedefi top-10'a soktuğu kullanıcılardan rastgele biri ve sırası değişmeyen "
             "kullanıcılardan rastgele biri.\"\n")
    L.append("## Seçilen kullanıcılar\n")
    L.append("| kategori | user_id | hedef (id · film) | r_u | m_u | d_u | g_u | geçmiş uzunluğu |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, u in secilen:
        v = kul[u]
        L.append(f"| {etiket[u]} | {u} | {v['hedef']} · {oge.get(v['hedef'], ('?',))[0]} ({oge.get(v['hedef'], ('?', '?'))[1]}) | "
                 f"{v['r']} | {v['m']} | {v['d']} | {v['g']} | {v['gecmis_len']} |")
    L.append("")
    for _, u in secilen:
        v = kul[u]
        L.append(f"### {etiket[u]} · kullanıcı {u}\n")
        son5 = ", ".join(f"{i} {oge.get(i, ('?',))[0]}" for i in v["gecmis_son5"])
        L.append(f"Hedef: {v['hedef']} {oge.get(v['hedef'], ('?',))[0]}. Sıra (0 tabanlı): maskesiz {v['r']}, maskeli {v['m']}. "
                 f"Train geçmişinin son 5 öğesi (eskiden yeniye): {son5}.\n")
        L.append("| # | maskesiz top-10 | G/H | maskeli top-10 | H |")
        L.append("|---|---|---|---|---|")
        for k in range(K):
            a_it, _ = v["ms"][k]
            b_it, _ = v["mk"][k]
            ga = "G" if a_it in v["gset"] else ("**H**" if a_it == v["hedef"] else "")
            hb = "**H**" if b_it == v["hedef"] else ""
            L.append(f"| {k + 1} | {a_it} {oge.get(a_it, ('?',))[0]} ({oge.get(a_it, ('?', '?'))[1]}) | {ga} | "
                     f"{b_it} {oge.get(b_it, ('?',))[0]} ({oge.get(b_it, ('?', '?'))[1]}) | {hb} |")
        L.append("")
    L.append("G = öğe kullanıcının train geçmişinde (maskeli listede maskelenir). H = hedef öğe. Sıralar 0 tabanlıdır (sıra 0 = top-1).\n")
    L.append("## Kanıt zinciri ve denetimler\n")
    L.append(f"- Checkpoint `{ck_p}` sha256 `{sha_ck}` ve config kaynağı `{cfg_p}` sha256 `{sha_cfg}`, "
             "`sonuclar/muhurlu/MUHUR.json` ile eşleşti. Kısıtlı unpickler kullanıldı (maskeli_yeniden_puanla.py izin listesi).")
    L.append(f"- Skor ve geçmiş yolu `maskeli_yeniden_puanla.py` (sha256 `{myp_sha}`) modülünden içe aktarıldı.")
    L.append(f"- (i) r/m/d/g değerleri `cikti/maskeli_{RUN}.csv` ile {n}/{n} kullanıcıda eşit.")
    L.append(f"- (ii) Maskesiz top-10 `runs/{RUN}/preds_valid.csv` ile karşılaştırıldı: küme farkı 0, yalnız sıra farkı "
             f"{len(sira_farki)} kullanıcı{(' ' + str(sira_farki[:10])) if sira_farki else ''}.")
    L.append("- (iii) Maskeli top-10'da geçmiş öğesi: 0 kullanıcı.")
    L.append(f"- Ortam: python {sys.version.split()[0]}, torch {torch.__version__}, recbole {recbole.__version__}, "
             f"{platform.platform()}, PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED')}, CPU.")
    L.append("- Komut: `<venv>/bin/python sonuclar/faz15-betik/g2_nitel_panel.py --tmp <scratch>` (workspace kökünden).")
    L.append(f"- CSV: `sonuclar/G2_nitel_panel.csv` ({len(satirlar)} satır = {len(secilen)} kullanıcı × 2 liste × {K}).")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[g2] yazıldı: {OUT_CSV.name} ({len(satirlar)} satır), {OUT_MD.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
