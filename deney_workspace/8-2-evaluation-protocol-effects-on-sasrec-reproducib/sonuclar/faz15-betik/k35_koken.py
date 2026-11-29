#!/usr/bin/env python3
"""Faz 1.5 kayıt boşluğu (a): K3.5 maskeli yeniden puanlama çıktılarının köken dosyası.

Makale için sonradan eklendi (deney-gelistirici, 2026-10-12). Mevcut dosyalara DOKUNMAZ, yalnız
`sonuclar/muhurlu/K35_MASKELI_KOKEN.json` yazar.

Adımlar:
  1. `sonuclar/hata-analizi-betik/cikti/maskeli_*.csv`, `maskeli_ozet.json` ve `maskeli_log.txt` dosyalarının sha256
     değerini, bayt boyutunu ve mtime'ını kaydeder. Üretici betiğin sha256 ve mtime'ı da kaydedilir.
  2. Girdi checkpoint'lerinin sha256 değerlerini mühürlerle (MUHUR.json / H03_MUHUR.json) karşılaştırır.
  3. --yeniden-uret verilirse `maskeli_yeniden_puanla.py`'yi DEĞİŞTİRMEDEN içe aktarır. Yalnız modülün `CIKTI`
     değişkenini scratch dizinine çevirir ve `main()`'i çağırır. Böylece mevcut çıktılar ÜZERİNE YAZILMAZ. Ardından
     yeniden üretilen dosyaların sha256 değerlerini mevcutlarla karşılaştırır.

Kullanım (workspace kökünden):
  <venv>/bin/python sonuclar/faz15-betik/k35_koken.py --yeniden-uret --tmp <scratch>
"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
BETIK = WS / "sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py"
CIKTI = WS / "sonuclar/hata-analizi-betik/cikti"
OUT = WS / "sonuclar/muhurlu/K35_MASKELI_KOKEN.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mtime(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeniden-uret", action="store_true")
    ap.add_argument("--tmp", default=None)
    a = ap.parse_args()

    dosyalar = sorted(CIKTI.glob("maskeli_*.csv")) + [CIKTI / "maskeli_ozet.json", CIKTI / "maskeli_log.txt"]
    kayit = {str(p.relative_to(WS)): {"sha256": sha256(p), "bayt": p.stat().st_size, "mtime": mtime(p)} for p in dosyalar}

    # Girdi checkpoint'leri ve mühür karşılaştırması
    sys.path.insert(0, str(BETIK.parent))
    import maskeli_yeniden_puanla as MYP  # noqa: E402
    m_k3 = json.loads((WS / "sonuclar/muhurlu/MUHUR.json").read_text(encoding="utf-8"))["checkpointler"]
    m_h3 = json.loads((WS / "sonuclar/muhurlu/H03_MUHUR.json").read_text(encoding="utf-8"))["checkpointler"]
    girdiler = {}
    for run, (ck, cfg) in MYP.RUNLAR.items():
        s = sha256(WS / ck)
        if ck.startswith("rakip/checkpoints/"):
            bek = m_k3[ck[len("rakip/checkpoints/"):]]["sha256"]
            muhur = "sonuclar/muhurlu/MUHUR.json"
        else:
            bek = m_h3[ck]["sha256"]
            muhur = "sonuclar/muhurlu/H03_MUHUR.json"
        girdiler[run] = {"checkpoint": ck, "sha256": s, "muhur": muhur, "muhur_eslesme": s == bek,
                         "config_kaynagi": cfg, "config_sha256": sha256(WS / cfg)}

    log_ilk = (CIKTI / "maskeli_log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[0]
    sonuc = {
        "olusturma_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "olusturan": "deney-gelistirici, Faz 1.5 kayıt boşluğu (a). Makale için sonradan eklendi.",
        "aciklama": ("K3.5 geçmiş-maskeli yeniden puanlama kosum.py ile koşulmadı (.done/config.json yok). Bu dosya, "
                     "çıktıların sha256 değerlerini, üretici betiği ve komutu, girdi checkpoint mühürlerini ve isteğe bağlı "
                     "bağımsız yeniden üretim sonucunu kayda geçirir. Valid maskesi = kullanıcının train öğeleri. Test "
                     "çağrılmadı."),
        "uretici_betik": {"yol": str(BETIK.relative_to(WS)), "sha256": sha256(BETIK), "mtime": mtime(BETIK),
                          "not": "Betik mtime'ı ilk çıktının mtime'ından önce. Çıktılar bu betik sürümüyle uyumlu."},
        "uretim_komutu": {
            "komut": "<venv>/bin/python -I sonuclar/hata-analizi-betik/maskeli_yeniden_puanla.py --tmp <scratch>/recbole_tmp",
            "venv": "/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python",
            "cwd": "workspace kökü",
            "log_ilk_satiri": log_ilk,
            "not": ("Komut, betik docstring'i ve maskeli_log.txt'deki argümanlardan çıkarıldı. Özgün koşumda -I bayrağının "
                    "kullanılıp kullanılmadığı kayıtlı değil. Çıktıyı etkilemez, çünkü betik PYTHONHASHSEED=0 ile kendini "
                    "yeniden başlatır."),
            "ilk_uretim_zamani": "çıktı mtime'ları 2026-10-12 19:38:00–19:39:15 (+03:00)",
        },
        "ciktilar": kayit,
        "girdiler": girdiler,
        "veri": {"ml-1m.inter_sha256": sha256(WS / "data/ml-1m/ml-1m.inter")},
        "ortam": {"python": sys.version.split()[0], "platform": platform.platform()},
        "yeniden_uretim": None,
    }

    if a.yeniden_uret:
        assert a.tmp, "--yeniden-uret için --tmp gerekli"
        tmp = Path(a.tmp).resolve()
        hedef = tmp / "cikti"
        hedef.mkdir(parents=True, exist_ok=True)
        MYP.CIKTI = hedef  # mevcut cikti/ üzerine yazılmaz
        cwd = os.getcwd()
        sys.argv = [str(BETIK), "--tmp", str(tmp / "recbole_tmp")]
        rc = MYP.main()
        os.chdir(cwd)
        karsi = {}
        for p in dosyalar:
            if p.name == "maskeli_log.txt":
                continue  # log stderr kopyasıdır, betik yazmaz
            q = hedef / p.name
            karsi[p.name] = {"var": q.exists(), "sha256": sha256(q) if q.exists() else None,
                             "esit": q.exists() and sha256(q) == kayit[str(p.relative_to(WS))]["sha256"]}
        import torch, recbole, numpy, pandas  # noqa: E401
        sonuc["yeniden_uretim"] = {
            "zaman_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rc": rc,
            "yontem": ("maskeli_yeniden_puanla.py değiştirilmeden içe aktarıldı. Yalnız modül değişkeni CIKTI scratch "
                       "dizinine çevrildi ve main() varsayılan 9 run ile çağrıldı."),
            "karsilastirma": karsi,
            "tum_esit": all(v["esit"] for v in karsi.values()),
            "ortam": {"torch": torch.__version__, "recbole": recbole.__version__, "numpy": numpy.__version__,
                      "pandas": pandas.__version__, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
        }
        print(f"[k35] yeniden üretim rc={rc} tüm_eşit={sonuc['yeniden_uretim']['tum_esit']}", flush=True)
        for k, v in karsi.items():
            print(f"[k35]   {k}: {'EŞİT' if v['esit'] else 'FARKLI'}", flush=True)

    OUT.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[k35] yazıldı {OUT.relative_to(WS)}; mühür eşleşmesi: {all(g['muhur_eslesme'] for g in girdiler.values())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
