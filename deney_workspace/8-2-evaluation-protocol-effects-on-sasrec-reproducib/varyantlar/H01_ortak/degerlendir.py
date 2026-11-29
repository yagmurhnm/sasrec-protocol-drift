#!/usr/bin/env python3
"""H01 köprüsü — YALNIZ DEĞERLENDİRME (yeniden eğitim yok). İçe aktarılan SASRec-best.pth checkpoint'ini
yükler, eğitim config'ine yalnız `--override` YAML'ındaki `eval_args`'ı uygular ve RecBole 1.2.1
`Trainer.evaluate(valid_data, load_best_model=False)` ile VALIDATION metriklerini hesaplar.
TEST DEĞERLENDİRMESİ ÇAĞRILMAZ (M4, H01 kartı "Uygulama notu"). Rakip koduna dokunulmaz.

Kalıp `scripts/ithal_et.py`'den (mühür denetimi, config_dict'in checkpoint'ten okunması, PYTHONHASHSEED=0).
Önceki çalışmanın `sonuclar/sampled100_degerlendirme.py`'siyle aynı sıra: Config → init_seed → create_dataset
→ data_preparation → model → Trainer → valid evaluate (negatifler collate anında numpy global RNG'den
çekilir; bu sıra korunduğu için aynı negatifler gelir).

Kullanıcı başına sıra, RecBole'un kendi değerlendirme geçişinde (trainer'ın batch fonksiyonu sarılarak)
kaydedilir: ikinci geçiş yok → RNG tüketimi resmî değerlendirmeyle birebir aynı.

kosum.py ile:
  python scripts/kosum.py --kok . --run-id h01a1_uni100_s42 --varyant H01_uni100 --seed 42 \
     --kaynak-turu yeniden_degerlendirme --hipotez H01 --ebeveyn baseline_ithal_s42 --kuyruk h01-eval-mode --asama 1 \
     -- <venv>/bin/python varyantlar/H01_ortak/degerlendir.py --override varyantlar/H01_uni100/override.yaml \
        --seed 42 --out {RUN_DIR}/metrics.json

Yazdıkları ({RUN_DIR}/): metrics.json (val_* + standart anahtarlar + alt_grup; TEST YOK),
preds_valid.csv (kullanıcı başına sıra), h01_tani.json (config farkı, örnekleyici, negatif tanıları).
Çıkış: 0 tamam · 3 mühür uyuşmazlığı · 5 cihaz · 6 config farkı eval_args dışında (tek değişken ihlali)
· 7 kullanıcı-bazlı yeniden hesap RecBole ile uyuşmuyor.
"""
import os
import sys

HASH_SEED = "0"
if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
    os.environ["PYTHONHASHSEED"] = HASH_SEED
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

torch.use_deterministic_algorithms(True)

import recbole
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataloader import FullSortEvalDataLoader
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_seed

WS = Path(__file__).resolve().parents[2]
SEEDLER = ("42", "1234", "2020")
YOL_CIHAZ = {"data_path", "checkpoint_dir", "device", "gpu_id", "local_rank", "single_spec", "show_progress"}
# Tek değişken (M2): eğitim config'inden yalnız bunlar farklı olabilir (eval_args → türetilen neg_sample_args)
IZINLI_FARK = {"eval_args", "valid_neg_sample_args", "test_neg_sample_args"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--override", required=True, help="varyantlar/<ad>/override.yaml (yalnız eval_args)")
    ap.add_argument("--seed", required=True, choices=SEEDLER)
    ap.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json")
    ap.add_argument("--cihaz", default="cpu")
    a = ap.parse_args()
    rd = Path(a.out).resolve().parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()

    ov_path = (WS / a.override).resolve() if not Path(a.override).is_absolute() else Path(a.override)
    override = yaml.safe_load(ov_path.read_text(encoding="utf-8"))
    assert set(override) == {"eval_args"}, f"override yalnız eval_args içermeli: {list(override)}"
    mod = override["eval_args"]["mode"]["valid"]
    assert override["eval_args"]["mode"]["test"] == mod

    # --- 1) Mühür ------------------------------------------------------------------------------
    muhur = json.loads((WS / "sonuclar/muhurlu/MUHUR.json").read_text(encoding="utf-8"))
    ck_best = WS / f"rakip/checkpoints/seed_{a.seed}/SASRec-best.pth"
    ck_last = WS / f"rakip/checkpoints/seed_{a.seed}/SASRec-last.pth"
    sha = {"best": sha256(ck_best), "last": sha256(ck_last)}
    bek = {"best": muhur["checkpointler"][f"seed_{a.seed}/SASRec-best.pth"]["sha256"],
           "last": muhur["checkpointler"][f"seed_{a.seed}/SASRec-last.pth"]["sha256"]}
    print(f"[h01] mod={mod} seed={a.seed} sha256 eşleşme: {({k: sha[k] == bek[k] for k in sha})}", flush=True)
    if sha != bek:
        print("[h01] DUR: sha256 mühürle uyuşmuyor", flush=True)
        return 3

    # --- 2) Config: eğitim config_dict + yalnız eval_args override ---------------------------
    cb = torch.load(ck_best, map_location="cpu", weights_only=False)
    cl = torch.load(ck_last, map_location="cpu", weights_only=False)
    cfg_dict = dict(cl["config_dict"])
    assert int(cfg_dict["seed"]) == int(a.seed), (cfg_dict["seed"], a.seed)
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")
    cfg_dict["show_progress"] = False
    cfg_dict["eval_args"] = override["eval_args"]

    os.chdir(rd)  # RecBole log_tensorboard/ → run klasörü
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    if str(config["device"]) != a.cihaz:
        print(f"[h01] DUR: RecBole cihazı {config['device']} ≠ {a.cihaz}", flush=True)
        return 5
    egitim_cfg, simdi_cfg = cb["config"].final_config_dict, config.final_config_dict
    cfg_fark = {k: {"egitim": jsonable(egitim_cfg.get(k)), "simdi": jsonable(simdi_cfg.get(k))}
                for k in sorted(set(egitim_cfg) | set(simdi_cfg))
                if k not in YOL_CIHAZ and jsonable(egitim_cfg.get(k)) != jsonable(simdi_cfg.get(k))}
    print(f"[h01] config farkı (yol/cihaz hariç): {list(cfg_fark)}", flush=True)
    if set(cfg_fark) - IZINLI_FARK:
        print(f"[h01] DUR: eval_args dışında config farkı (M2 tek değişken): {sorted(set(cfg_fark) - IZINLI_FARK)}", flush=True)
        return 6
    assert config["enable_amp"] is False, "çıpa §6-8: enable_amp False korunur"

    init_seed(config["seed"], config["reproducibility"])
    t_veri = time.time()
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)  # test_data KULLANILMAZ
    veri_sn = time.time() - t_veri
    model = SASRec(config, train_data.dataset).to(config["device"])
    model.load_state_dict(cb["state_dict"])
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    param = sum(p.numel() for p in model.parameters())
    trainer = Trainer(config, model)
    full = isinstance(valid_data, FullSortEvalDataLoader)
    assert full == (mod == "full"), (type(valid_data).__name__, mod)

    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    item_num = int(dataset.item_num)

    # --- 3) Kullanıcının TRAIN geçmişi (negatif tanısı + alt gruplar). Test bölümü okunmaz. ----
    tri = train_data.dataset.inter_feat
    tu = tri[uid_f].numpy().astype(np.int64)
    anahtar = np.unique(np.concatenate([tu * item_num + tri[iid_f].numpy(),
                                        tu * item_num + tri[config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]][:, 0].numpy()]))
    gecmis_u = anahtar // item_num
    gecmis_len = np.bincount(gecmis_u, minlength=int(dataset.user_num))
    train_pop = np.bincount(anahtar % item_num, minlength=item_num)  # öğenin train'de kaç kullanıcıda geçtiği

    # --- 4) Örnekleyici bilgisi --------------------------------------------------------------
    smp = valid_data._sampler
    ornekleyici = None
    if not full:
        cand = smp._get_candidates_list() if smp.distribution == "popularity" else None
        ornekleyici = {
            "sinif": type(smp).__name__, "dagilim": smp.distribution, "alpha": smp.alpha,
            "repeatable": bool(config["repeatable"]), "neg_sayisi": int(config["valid_neg_sample_args"]["sample_num"]),
            "populerlik_kaynagi": (None if cand is None else
                                   f"dataset.inter_feat[item_id] — create_samplers'a verilen TÜM veri kümesi (bölme öncesi; "
                                   f"SequentialDataset satırı = her (önek→hedef); {len(cand)} satır = 1,000,209 − 6,040 kullanıcı "
                                   f"ilk etkileşimi; train+valid+test hedeflerini içerir)"),
            "populerlik_aday_satir": None if cand is None else len(cand),
            "populerlik_farkli_oge": None if cand is None else len(smp.prob),
            "uniform_aralik": "np.random.randint(1, item_num) — padding 0 hariç tüm öğeler" if smp.distribution == "uniform" else None,
            "dislama_kurali": "RepeatableSampler.sample_by_user_ids: used_ids = {hedef öğe} (satır başına). Kullanıcı geçmişi "
                              "DIŞLANMAZ (get_used_ids boş set). Yerine koyarak örnekleme: tekrar eden negatif olabilir; "
                              "skor matrisinde aynı sütuna yazıldığı için tekrarlar tek aday sayılır.",
        }

    # --- 5) Resmî değerlendirme; batch fonksiyonu sarılarak kullanıcı başına sıra kaydı -------
    kayit = []
    ad = "_full_sort_batch_eval" if full else "_neg_sample_batch_eval"
    asil = getattr(trainer, ad)

    def sarmal(batched_data):
        out = asil(batched_data)
        inter, scores, pos_u, pos_i = out
        with torch.no_grad():
            hedef = scores[pos_u, pos_i]
            satir = scores[pos_u]
            ust = (satir > hedef.unsqueeze(1)).sum(1)
            esit = (satir == hedef.unsqueeze(1)).sum(1) - 1
            aday = torch.isfinite(satir).sum(1)
            if full:
                uids = inter[uid_f][pos_u]
                ilen = inter[config["ITEM_LIST_LENGTH_FIELD"]][pos_u]
                negler = [None] * len(pos_u)
            else:
                row_idx = batched_data[1]
                items = inter[iid_f]
                uids = torch.stack([inter[uid_f][row_idx == j][0] for j in range(len(pos_u))])
                ilen = torch.stack([inter[config["ITEM_LIST_LENGTH_FIELD"]][row_idx == j][0] for j in range(len(pos_u))])
                negler = []
                for j in range(len(pos_u)):
                    blok = items[row_idx == j]
                    assert int(blok[0]) == int(pos_i[j]), "pozitif blok başında değil"
                    negler.append(blok[1:].numpy())
            for j in range(len(pos_u)):
                kayit.append((int(uids[j]), int(pos_i[j]), int(ust[j]), int(esit[j]), int(aday[j]), int(ilen[j]), negler[j]))
        return out

    setattr(trainer, ad, sarmal)
    t_ev = time.time()
    val = {k: float(v) for k, v in trainer.evaluate(valid_data, load_best_model=False, show_progress=False).items()}
    val_sn = time.time() - t_ev
    print(f"[h01] valid({mod}) {val}  ({val_sn:.1f}s)", flush=True)

    # --- 6) Kullanıcı başına satırlar, negatif tanıları, alt gruplar --------------------------
    satirlar, neg_top, neg_gecmis, neg_tekrar, neg_hedef, neg_pad, kul_gecmis_neg = [], 0, 0, 0, 0, 0, 0
    gset_cache = {}
    for (u, hi, r, e, ad_n, il, ng) in kayit:
        s = {"user_id": dataset.id2token(uid_f, u), "hedef_item_id": dataset.id2token(iid_f, hi),
             "sira_0": r, "esit_skor_sayisi": e, "aday_sayisi": ad_n,
             "ndcg@10": (1.0 / math.log2(r + 2)) if r < 10 else 0.0, "hit@10": int(r < 10),
             "rr@10": (1.0 / (r + 1)) if r < 10 else 0.0,
             "girdi_uzunlugu": il, "gecmis_uzunlugu": int(gecmis_len[u]), "hedef_train_pop": int(train_pop[hi])}
        if ng is not None:
            g = gset_cache.get(u)
            if g is None:
                g = anahtar[np.searchsorted(anahtar, u * item_num):np.searchsorted(anahtar, (u + 1) * item_num)] % item_num
                gset_cache[u] = g
            ig = int(np.isin(ng, g).sum())
            s.update({"neg_gecmiste": ig, "neg_benzersiz": int(len(np.unique(ng)))})
            neg_top += len(ng); neg_gecmis += ig; neg_tekrar += len(ng) - len(np.unique(ng))
            neg_hedef += int((ng == hi).sum()); neg_pad += int((ng == 0).sum()); kul_gecmis_neg += int(ig > 0)
        satirlar.append(s)
    n = len(satirlar)
    ndcg_kb = float(np.mean([s["ndcg@10"] for s in satirlar]))
    hit_kb = float(np.mean([s["hit@10"] for s in satirlar]))
    mrr_kb = float(np.mean([s["rr@10"] for s in satirlar]))
    fark = max(abs(ndcg_kb - val["ndcg@10"]), abs(hit_kb - val["hit@10"]), abs(mrr_kb - val["mrr@10"]))
    with open(rd / "preds_valid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader(); w.writerows(satirlar)

    def kova(L):
        return "gecmis_le50" if L <= 50 else ("gecmis_51_200" if L <= 200 else "gecmis_gt200")
    pops = np.array([s["hedef_train_pop"] for s in satirlar])
    q = np.quantile(pops, [0.25, 0.5, 0.75])
    alt = {}
    for s in satirlar:
        alt.setdefault(kova(s["gecmis_uzunlugu"]), []).append(s["ndcg@10"])
        alt.setdefault("hedefpop_q" + str(int(np.searchsorted(q, s["hedef_train_pop"], side="right")) + 1), []).append(s["ndcg@10"])
    alt_grup = {f"val_ndcg@10_{k}": round(float(np.mean(v)), 6) for k, v in sorted(alt.items())}
    alt_grup.update({f"n_{k}": len(v) for k, v in sorted(alt.items())})

    cihaz = f"cpu ({platform.machine()}, {platform.processor() or platform.system()}) — yalnız değerlendirme; eğitim Colab T4"
    metrics = {
        "val_ndcg@10": val["ndcg@10"], "val_hit@10": val["hit@10"], "val_recall@10": val["recall@10"],
        "val_mrr@10": val["mrr@10"], "val_precision@10": val["precision@10"],
        "egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,  # yeniden eğitim yok
        "cihaz": cihaz, "param_sayisi": param, "degerlendirme_mod": mod,
        "degerlendirme_sure_sn": round(val_sn, 2), "en_iyi_epoch": int(cb["epoch"]),
        "val_ndcg@10_kullanici_bazli": round(ndcg_kb, 6),
        "ort_aday_sayisi": round(float(np.mean([s["aday_sayisi"] for s in satirlar])), 3),
        "alt_grup": alt_grup,
    }
    if not full:
        metrics.update({"neg_gecmiste_oran": round(neg_gecmis / neg_top, 6),
                        "kullanici_gecmiste_neg_var_oran": round(kul_gecmis_neg / n, 6),
                        "neg_tekrar_oran": round(neg_tekrar / neg_top, 6)})
    Path(a.out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    tani = {
        "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": int(a.seed), "mod": mod,
        "override": {"dosya": str(ov_path.relative_to(WS)), "sha256": sha256(ov_path), "icerik": override},
        "checkpoint": {"best_sha256": sha["best"], "last_sha256": sha["last"], "en_iyi_epoch": int(cb["epoch"]),
                       "best_valid_score_ckpt": float(cb["best_valid_score"])},
        "config_farki_yol_cihaz_haric": cfg_fark,
        "test_degerlendirmesi": "ÇAĞRILMADI (M4)",
        "ornekleyici": ornekleyici,
        "negatif_tanisi": None if full else {
            "toplam_negatif": neg_top, "kullanici_train_gecmisinde": neg_gecmis, "oran": neg_gecmis / neg_top,
            "en_az_bir_negatifi_gecmiste_kullanici": kul_gecmis_neg, "n_kullanici": n,
            "tekrar_eden_negatif": neg_tekrar, "hedefe_esit_negatif": neg_hedef, "padding_negatif": neg_pad,
            "ort_benzersiz_aday": metrics["ort_aday_sayisi"],
            "not": "Geçmiş = kullanıcının train bölümündeki öğeler (valid hedefinden önceki tüm etkileşimler)."},
        "full_gecmis_maskesi": "YOK — RecBole 1.2.1 sıralı full ranking history_index=None (replikasyon-kapisi.md §5)" if full else None,
        "kullanici_bazli_kontrol": {"ndcg@10": ndcg_kb, "hit@10": hit_kb, "mrr@10": mrr_kb, "max_abs_fark_recbole": fark,
                                    "top10_icinde_esit_skorlu": sum(1 for s in satirlar if s["esit_skor_sayisi"] > 0 and s["sira_0"] < 10)},
        "hedefpop_ceyrek_sinirlari_train_pop": [float(x) for x in q],
        "veri": {"user_num": int(dataset.user_num), "item_num": item_num, "n_valid": n, "veri_hazirlama_sn": round(veri_sn, 1)},
        "ortam": {"python": sys.version.split()[0], "torch": torch.__version__, "recbole": recbole.__version__,
                  "numpy": np.__version__, "platform": platform.platform(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                  "deterministic": torch.are_deterministic_algorithms_enabled()},
        "sure": {"toplam_sn": round(time.time() - t_bas, 1), "valid_eval_sn": round(val_sn, 2)},
    }
    (rd / "h01_tani.json").write_text(json.dumps(tani, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    print(f"[h01] seed {a.seed} {mod}: NDCG@10 {val['ndcg@10']:.4f} HR@10 {val['hit@10']:.4f} MRR@10 {val['mrr@10']:.4f} "
          f"(kullanıcı-bazlı {ndcg_kb:.6f}, |fark|max {fark:.2e})", flush=True)
    if fark > 1e-4:  # RecBole 4 ondalık yuvarlar
        print("[h01] DUR: kullanıcı-bazlı yeniden hesap RecBole metriğiyle uyuşmuyor", flush=True)
        return 7
    return 0


if __name__ == "__main__":
    sys.exit(main())
