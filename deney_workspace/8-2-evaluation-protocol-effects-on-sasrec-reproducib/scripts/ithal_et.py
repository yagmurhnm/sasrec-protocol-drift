#!/usr/bin/env python3
"""K3 İÇE AKTARIM köprüsü — önceki çalışmanın Colab T4'te eğittiği SASRec checkpoint'ini yükler,
P1 (TO + LOO, full ranking) validation metriklerini YENİDEN HESAPLAR ve kayıtlı değerle karşılaştırır.
Yeniden eğitim YOK (kullanıcı kararı 2026-10-07). Rakip (RecBole 1.2.1) koduna dokunulmaz.

kosum.py ile çağrılır:
    python scripts/kosum.py --kok . --run-id baseline_ithal_s42 --varyant baseline --seed 42 \
        --kaynak-turu ithal --etiket "SASRec RecBole 1.2.1 resmî protokol — içe aktarım" -- \
        <venv>/bin/python scripts/ithal_et.py --seed 42 --out {RUN_DIR}/metrics.json

Yazdıkları ({RUN_DIR}/):
  metrics.json          standart sözlük: val_* (yeniden hesaplanan), param_sayisi, cihaz, epoch bilgisi,
                        egitim_sure_sn / epoch_sure_sn / tepe_bellek_mb = null (içe aktarım: makine-ölçümü yok),
                        alt_grup (geçmiş uzunluğu kovası → val NDCG@10). TEST YOK (M4).
  test_kilitli.json     test (full) metrikleri — yalnız önceki raporla tutarlılık için; kartlar okumaz.
  preds_valid.csv       kullanıcı başına valid hedefinin full-ranking sırası + top-10 (K3.5 hata analizi).
  ithal_dogrulama.json  kayıtlı ↔ yeniden hesaplanan farklar, checkpoint sha256/epoch, config farkı.
Çıkış kodu: 0 uyum; 3 sha256 uyuşmazlığı; 4 |fark| > tolerans (metrics.json yine yazılır, kosum rc≠0).
"""
import os
import sys

HASH_SEED = "0"  # önceki çalışmanın Mac yeniden-değerlendirmesiyle (sampled100_degerlendirme.py) aynı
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

if int(np.__version__.split(".")[0]) >= 2:  # RecBole 1.2.1 eski numpy takma adlarını kullanır (Colab numpy 2.x)
    for _ad, _alias in [("float_", np.float64), ("complex_", np.complex128), ("unicode_", np.str_), ("bool8", np.bool_)]:
        if not hasattr(np, _ad):
            setattr(np, _ad, _alias)
torch.use_deterministic_algorithms(True)

import recbole
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_seed

WS = Path(__file__).resolve().parents[1]
METRIKLER = ["ndcg@10", "hit@10", "recall@10", "mrr@10", "precision@10"]
KAYNAK = {"42": "zip_seed_42_results.json", "1234": "turetilmis_seed_1234_results.json",
          "2020": "turetilmis_seed_2020_results.json"}
# Config karşılaştırmasında beklenen farklar (yol/cihaz + bilinçli kozmetik show_progress) — gerisi birebir aynı olmalı
YOL_CIHAZ = {"data_path", "checkpoint_dir", "device", "gpu_id", "local_rank", "single_spec", "show_progress"}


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
    ap.add_argument("--seed", required=True, choices=list(KAYNAK))
    ap.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json")
    ap.add_argument("--tolerans", type=float, default=0.001, help="|yeniden − kayıtlı| üst sınırı (kullanıcı: 0.001)")
    ap.add_argument("--cihaz", default="cpu", help="beklenen cihaz; RecBole başka cihaz seçerse DUR (sessiz düşüş yok)")
    a = ap.parse_args()
    rd = Path(a.out).resolve().parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()

    # --- 1) Mühür denetimi -------------------------------------------------------------------
    muhur = json.loads((WS / "sonuclar/muhurlu/MUHUR.json").read_text(encoding="utf-8"))
    ck_best = WS / f"rakip/checkpoints/seed_{a.seed}/SASRec-best.pth"
    ck_last = WS / f"rakip/checkpoints/seed_{a.seed}/SASRec-last.pth"
    kay_p = WS / "sonuclar/muhurlu/kaynak" / KAYNAK[a.seed]
    sha = {"best": sha256(ck_best), "last": sha256(ck_last), "kaynak": sha256(kay_p)}
    bek = {"best": muhur["checkpointler"][f"seed_{a.seed}/SASRec-best.pth"]["sha256"],
           "last": muhur["checkpointler"][f"seed_{a.seed}/SASRec-last.pth"]["sha256"],
           "kaynak": muhur["kaynak_dosyalar"][KAYNAK[a.seed]]["sha256"]}
    print("[ithal] sha256", json.dumps({k: (sha[k][:12], sha[k] == bek[k]) for k in sha}), flush=True)
    if sha != bek:
        print("[ithal] DUR: sha256 mühürle uyuşmuyor", flush=True)
        return 3
    kayitli = json.loads(kay_p.read_text(encoding="utf-8"))

    # --- 2) Checkpoint'leri yükle (kullanıcının kendi dosyası → weights_only=False) -----------
    cb = torch.load(ck_best, map_location="cpu", weights_only=False)
    cl = torch.load(ck_last, map_location="cpu", weights_only=False)
    cfg_dict = dict(cl["config_dict"])  # eğitimdeki BASE_CONFIG + seed + checkpoint_dir (Colab defteri)
    assert int(cfg_dict["seed"]) == int(a.seed), (cfg_dict["seed"], a.seed)
    cfg_dict["data_path"] = str(WS / "data")
    cfg_dict["checkpoint_dir"] = str(rd / "_ckpt_bos")  # Trainer dizin açar; değerlendirme bir şey kaydetmez
    cfg_dict["show_progress"] = False

    os.chdir(rd)  # RecBole log_tensorboard/ dizinini cwd'ye açar → run klasöründe kalsın
    config = Config(model="SASRec", dataset="ml-1m", config_dict=cfg_dict)
    if str(config["device"]) != a.cihaz:
        print(f"[ithal] DUR: RecBole cihazı {config['device']} ≠ beklenen {a.cihaz}", flush=True)
        return 5
    # Eğitimdeki tam Config ile karşılaştır (yol/cihaz dışındaki her anahtar)
    egitim_cfg = cb["config"].final_config_dict
    simdi_cfg = config.final_config_dict
    cfg_fark = {k: {"egitim": jsonable(egitim_cfg.get(k)), "simdi": jsonable(simdi_cfg.get(k))}
                for k in sorted(set(egitim_cfg) | set(simdi_cfg))
                if k not in YOL_CIHAZ and jsonable(egitim_cfg.get(k)) != jsonable(simdi_cfg.get(k))}
    print(f"[ithal] config farkı (yol/cihaz hariç): {list(cfg_fark)}", flush=True)

    init_seed(config["seed"], config["reproducibility"])
    t_veri = time.time()
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    veri_sn = time.time() - t_veri
    model = SASRec(config, train_data.dataset).to(config["device"])
    model.load_state_dict(cb["state_dict"])  # strict: şekil/anahtar uyuşmazlığı burada patlar
    model.load_other_parameter(cb.get("other_parameter"))
    model.eval()
    param = sum(p.numel() for p in model.parameters())
    trainer = Trainer(config, model)

    # --- 3) Resmî RecBole değerlendirmesi --------------------------------------------------------
    t_ev = time.time()
    val = {k: float(v) for k, v in trainer.evaluate(valid_data, load_best_model=False, show_progress=False).items()}
    val_sn = time.time() - t_ev
    t_ev = time.time()
    test = {k: float(v) for k, v in trainer.evaluate(test_data, load_best_model=False, show_progress=False).items()}
    test_sn = time.time() - t_ev
    print(f"[ithal] valid(full) {val}  ({val_sn:.1f}s)", flush=True)

    # --- 4) Kullanıcı başına valid sırası (K3.5) — trainer'ın kendi skor yolu, aynı maskeler ------
    uid_f, iid_f = config["USER_ID_FIELD"], config["ITEM_ID_FIELD"]
    # Ham etkileşim sayısı ham dosyadan (SequentialDataset.inter_feat veri-çoğaltılmış: kullanıcı başına n−1 satır)
    import pandas as pd
    ham = pd.read_csv(WS / "data/ml-1m/ml-1m.inter", sep="\t", usecols=[0], dtype=str)
    n_ham = ham.iloc[:, 0].value_counts().to_dict()
    satirlar = []
    with torch.no_grad():
        for batch in valid_data:
            inter, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
            hedef = scores[pos_u, pos_i]
            satir_skor = scores[pos_u]
            ust = (satir_skor > hedef.unsqueeze(1)).sum(1)
            esit = (satir_skor == hedef.unsqueeze(1)).sum(1) - 1
            top10 = torch.topk(satir_skor, 10, dim=1).indices
            uids = inter[uid_f][pos_u]
            ilen = inter[config["ITEM_LIST_LENGTH_FIELD"]][pos_u]
            for j in range(len(pos_u)):
                u = int(uids[j]); r = int(ust[j])
                satirlar.append({
                    "user_id": dataset.id2token(uid_f, u),
                    "hedef_item_id": dataset.id2token(iid_f, int(pos_i[j])),
                    "sira_0": r, "esit_skor_sayisi": int(esit[j]),
                    "ndcg@10": (1.0 / math.log2(r + 2)) if r < 10 else 0.0,
                    "hit@10": int(r < 10),
                    "girdi_uzunlugu": int(ilen[j]),               # modele giren (≤ MAX_ITEM_LIST_LENGTH)
                    "gecmis_uzunlugu": int(n_ham[dataset.id2token(uid_f, u)]) - 2,  # LOO valid: tüm − (valid+test)
                    "top10_item_id": " ".join(dataset.id2token(iid_f, top10[j].tolist())),
                })
    with open(rd / "preds_valid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader(); w.writerows(satirlar)
    ndcg_kb = float(np.mean([s["ndcg@10"] for s in satirlar]))
    hit_kb = float(np.mean([s["hit@10"] for s in satirlar]))
    esitli = sum(1 for s in satirlar if s["esit_skor_sayisi"] > 0 and s["sira_0"] < 10)

    def kova(L):
        return "gecmis_le50" if L <= 50 else ("gecmis_51_200" if L <= 200 else "gecmis_gt200")
    alt = {}
    for s in satirlar:
        alt.setdefault(kova(s["gecmis_uzunlugu"]), []).append(s["ndcg@10"])
    alt_grup = {f"val_ndcg@10_{k}": round(float(np.mean(v)), 6) for k, v in sorted(alt.items())}
    alt_grup.update({f"n_{k}": len(v) for k, v in sorted(alt.items())})

    # --- 5) Kayıtlı ↔ yeniden hesaplanan ------------------------------------------------------
    k_val = kayitli["result"]["best_valid_result"]; k_test = kayitli["result"]["test_result"]
    fark_val = {m: round(val[m] - k_val[m], 6) for m in METRIKLER if m in k_val}
    fark_test = {m: round(test[m] - k_test[m], 6) for m in METRIKLER if m in k_test}
    ana_fark = abs(val["ndcg@10"] - k_val["ndcg@10"])
    gecti = ana_fark <= a.tolerans + 1e-12
    toplam_epoch, en_iyi = int(cl["epoch"]) + 1, int(cb["epoch"])

    cihaz = (f"cpu ({platform.machine()}, {platform.processor() or platform.system()}) — yalnız yeniden "
             f"değerlendirme; eğitim: Colab Tesla T4 (önceki çalışma, torch 2.11.0+cu130)")
    metrics = {
        "val_ndcg@10": val["ndcg@10"], "val_hit@10": val["hit@10"], "val_recall@10": val["recall@10"],
        "val_mrr@10": val["mrr@10"], "val_precision@10": val["precision@10"],
        "egitim_sure_sn": None, "epoch_sure_sn": None, "tepe_bellek_mb": None,
        "cihaz": cihaz, "param_sayisi": param,
        "toplam_epoch": toplam_epoch, "en_iyi_epoch": en_iyi,
        "degerlendirme_sure_sn": round(val_sn, 2),
        "alt_grup": alt_grup,
    }
    Path(a.out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (rd / "test_kilitli.json").write_text(json.dumps({
        "_uyari": "K5'e kadar KİLİTLİ. Yalnız önceki raporla (RAPOR.md §1) tutarlılık için. Kartlar/kapı okumaz.",
        "test_full": test, "kayitli_test": k_test, "fark": fark_test, "sure_sn": round(test_sn, 2),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    dog = {
        "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(a.seed), "karar": "UYUMLU" if gecti else "UYUMSUZ",
        "tolerans": a.tolerans, "abs_fark_val_ndcg@10": round(ana_fark, 6),
        "h01_kural1_0.0005": ana_fark <= 0.0005 + 1e-12,
        "kayitli_kaynak": {"dosya": f"sonuclar/muhurlu/kaynak/{KAYNAK[a.seed]}", "sha256": sha["kaynak"]},
        "kayitli_val": k_val, "yeniden_val": val, "fark_val": fark_val,
        "kullanici_bazli_kontrol": {"ndcg@10_ortalama": round(ndcg_kb, 6), "hit@10_ortalama": round(hit_kb, 6),
                                    "recbole_ile_fark_ndcg": round(ndcg_kb - val["ndcg@10"], 6),
                                    "n_kullanici": len(satirlar), "top10_icinde_esit_skorlu": esitli},
        "checkpoint": {
            "best": {"yol": str(ck_best.relative_to(WS)), "sha256": sha["best"], "epoch": en_iyi,
                     "best_valid_score": float(cb["best_valid_score"])},
            "last": {"yol": str(ck_last.relative_to(WS)), "sha256": sha["last"], "epoch": int(cl["epoch"]),
                     "finished": cl.get("finished"), "best_valid_result": jsonable(dict(cl["best_valid_result"]))},
            "ckpt_best_valid_score_ile_fark": round(val["ndcg@10"] - float(cb["best_valid_score"]), 6),
        },
        "config_farki_yol_cihaz_haric": cfg_fark,
        "egitim_config_dict": jsonable(cl["config_dict"]),
        "veri": {"inter_sha256": sha256(WS / "data/ml-1m/ml-1m.inter"), "user_num": int(dataset.user_num),
                 "item_num": int(dataset.item_num), "inter_num": int(dataset.inter_num),
                 "n_valid": len(satirlar), "veri_hazirlama_sn": round(veri_sn, 1)},
        "gecmis_maskeleme": "YOK — RecBole 1.2.1 FullSortEvalDataLoader sıralı modelde history_index=None "
                            "(data/dataloader/general_dataloader.py collate_fn), trainer._full_sort_batch_eval "
                            "yalnız padding öğesi 0'ı -inf yapar.",
        "ortam": {"python": sys.version.split()[0], "torch": torch.__version__, "recbole": recbole.__version__,
                  "numpy": np.__version__, "platform": platform.platform(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                  "deterministic": torch.are_deterministic_algorithms_enabled()},
        "sure": {"toplam_sn": round(time.time() - t_bas, 1), "valid_eval_sn": round(val_sn, 2), "test_eval_sn": round(test_sn, 2)},
        "egitim_suresi_notu": "Makine-ölçümlü eğitim süresi yok (önceki çalışma süre kaydetmedi). Ekran görüntülerinden "
                              "yaklaşık T4 ~1 dk 39 sn – 1 dk 50 sn/epoch (SUREC-RAPORU.md); metrics.json'a yazılmadı (null).",
    }
    (rd / "ithal_dogrulama.json").write_text(json.dumps(dog, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(rd / "_ckpt_bos", ignore_errors=True)
    print(f"[ithal] seed {a.seed}: kayıtlı {k_val['ndcg@10']:.4f}  yeniden {val['ndcg@10']:.4f}  "
          f"|fark| {ana_fark:.6f}  → {'UYUMLU' if gecti else 'UYUMSUZ'}  (kullanıcı-bazlı {ndcg_kb:.6f})", flush=True)
    return 0 if gecti else 4


if __name__ == "__main__":
    sys.exit(main())
