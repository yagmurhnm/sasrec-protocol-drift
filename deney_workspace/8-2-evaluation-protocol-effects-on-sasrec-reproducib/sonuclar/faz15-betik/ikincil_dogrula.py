#!/usr/bin/env python3
"""Faz 1.5 kayıt boşluğu (b): H02_ikincil.json ve H03_ikincil.json üretici betiklerinin yeniden üretim denetimi.

Makale için sonradan eklendi (deney-gelistirici, 2026-10-12). Betikler deney-yurutucunun oturum scratchpad'inden
`sonuclar/faz15-betik/h02_ikincil/` ve `h03_ikincil/` dizinlerine DEĞİŞTİRİLMEDEN kopyalandı (cp -p). Bu betik
onları scratch dizinine yazacak şekilde koşturur. Mevcut `sonuclar/H0x_ikincil.json` dosyalarının üzerine yazılmaz,
çünkü h03_ikincil_yaz.py çıktısını argv[1]/sonuclar altına yazar ve bu betik ona sembolik bağlı bir gölge WS verir.
Sonra üretilen JSON'u mevcut dosyayla anahtar anahtar karşılaştırır.

Kullanım (workspace kökünden):  <venv>/bin/python sonuclar/faz15-betik/ikincil_dogrula.py --tmp <scratch>
Çıktı: sonuclar/faz15-betik/ikincil_yeniden_uretim.json
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
B = Path(__file__).resolve().parent
OUT = B / "ikincil_yeniden_uretim.json"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def kos(argv, log):
    r = subprocess.run([sys.executable] + [str(x) for x in argv], cwd=str(WS), capture_output=True, text=True)
    log.write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    return r.returncode


def fark_yollari(a, b, p=""):
    """a: yeniden üretilen, b: mevcut. Farklı yolların listesi."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in b:
                out.append(f"yalniz_yeniden:{p}/{k}")
            elif k not in a:
                out.append(f"yalniz_mevcut:{p}/{k}")
            else:
                out += fark_yollari(a[k], b[k], f"{p}/{k}")
    elif a != b:
        out.append(f"deger:{p}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    a = ap.parse_args()
    tmp = Path(a.tmp).resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    rapor = {"olusturma_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "olusturan": "deney-gelistirici, Faz 1.5 kayıt boşluğu (b). Makale için sonradan eklendi.",
             "python": sys.executable, "H02": {}, "H03": {}}

    # ---------------- H02 ----------------
    h02 = json.loads((WS / "sonuclar/H02_ikincil.json").read_text(encoding="utf-8"))
    o1, o2 = tmp / "h02_analiz3_out.json", tmp / "h02_f32_out.json"
    rc1 = kos([B / "h02_ikincil/analiz3.py", WS, o1], tmp / "h02_analiz3.log")
    rc2 = kos([B / "h02_ikincil/f32_sinir.py", WS, o2], tmp / "h02_f32.log")
    y1 = json.loads(o1.read_text(encoding="utf-8")) if rc1 == 0 else {}
    y2 = json.loads(o2.read_text(encoding="utf-8")) if rc2 == 0 else {}
    anahtar = {}
    for k in y1:
        anahtar[k] = {"durum": "yok_mevcutta"} if k not in h02 else (
            {"durum": "esit"} if y1[k] == h02[k] else {"durum": "farkli", "farklar": fark_yollari(y1[k], h02[k], k)})
    olcum = h02.get("float32_kesit_denetimi", {}).get("olcum")
    f32 = {"karsilastirilan": "H02_ikincil.json float32_kesit_denetimi.olcum",
           "durum": "esit" if y2 == olcum else "farkli",
           "farklar": [] if y2 == olcum else fark_yollari(y2, olcum or {}, "olcum")}
    uretilmeyen = sorted(k for k in h02 if k not in y1 and k != "float32_kesit_denetimi")
    rapor["H02"] = {
        "mevcut": {"yol": "sonuclar/H02_ikincil.json", "sha256": sha256(WS / "sonuclar/H02_ikincil.json"),
                   "olusturma_alani": h02.get("olusturma")},
        "betikler": {p.name: sha256(p) for p in sorted((B / "h02_ikincil").glob("*.py"))},
        "komutlar": ["<venv>/bin/python sonuclar/faz15-betik/h02_ikincil/analiz3.py <WS> <out.json>",
                     "<venv>/bin/python sonuclar/faz15-betik/h02_ikincil/f32_sinir.py <WS> <out.json>"],
        "rc": {"analiz3": rc1, "f32_sinir": rc2},
        "analiz3_anahtarlari": anahtar,
        "float32_olcum": f32,
        "betikle_uretilmeyen_anahtarlar": uretilmeyen,
        "not": ("analiz3.py, H02 v2 kapanışının (n=3) analiz çekirdeğini üretir. analiz_v1.py n=2 sürümüdür ve tarih için "
                "saklanır. 'betikle_uretilmeyen_anahtarlar' (kural/kapı/bütçe/donanım/teşhis notları) deney-yurutucu "
                "tarafından birleştirilmiş anlatı alanlarıdır ve bunları üreten betik bulunamadı. float32 bölümünde yalnız "
                "'olcum' alt anahtarı betik çıktısıdır; soru/yöntem/cevap metinleri ve bazı türetilmiş alanlar elle eklenmiştir. "
                "f32_sinir.py, split dosyasındaki test ZAMAN DAMGALARINI yalnız sayım için okur; model test üzerinde "
                "değerlendirilmez."),
    }

    # ---------------- H03 ----------------
    golge = tmp / "golge_ws"
    (golge / "sonuclar").mkdir(parents=True, exist_ok=True)
    for ad in ("runs", "runs_kesik"):
        if not (golge / ad).exists():
            (golge / ad).symlink_to(WS / ad)
    # h03_analiz.py WS/sonuclar/duman-h03-t4.json okur; yalnız bu girdi bağlanır (H03_ikincil.json bağlanmaz)
    for ad in ("duman-h03-t4.json",):
        if not (golge / "sonuclar" / ad).exists():
            (golge / "sonuclar" / ad).symlink_to(WS / "sonuclar" / ad)
    hedef = golge / "sonuclar/H03_ikincil.json"
    if hedef.exists():
        hedef.unlink()
    oa = tmp / "h03_analiz.json"
    rc3 = kos([B / "h03_ikincil/h03_analiz.py", golge, oa], tmp / "h03_analiz.log")
    rc4 = kos([B / "h03_ikincil/h03_ikincil_yaz.py", golge, oa, B / "h03_ikincil/dogrula"], tmp / "h03_yaz.log") if rc3 == 0 else None
    mev = WS / "sonuclar/H03_ikincil.json"
    h03 = json.loads(mev.read_text(encoding="utf-8"))
    y3 = json.loads(hedef.read_text(encoding="utf-8")) if hedef.exists() else {}
    an = {k: ({"durum": "esit"} if y3.get(k) == h03.get(k) else {"durum": "farkli", "farklar": fark_yollari(y3.get(k), h03.get(k), k)})
          for k in sorted(set(y3) | set(h03))}
    rapor["H03"] = {
        "mevcut": {"yol": "sonuclar/H03_ikincil.json", "sha256": sha256(mev)},
        "betikler": {p.name: sha256(p) for p in sorted((B / "h03_ikincil").glob("*.py"))},
        "komutlar": ["<venv>/bin/python sonuclar/faz15-betik/h03_ikincil/h03_analiz.py <WS> <h03_analiz.json>",
                     "<venv>/bin/python sonuclar/faz15-betik/h03_ikincil/h03_ikincil_yaz.py <WS> <h03_analiz.json> "
                     "sonuclar/faz15-betik/h03_ikincil/dogrula   # <WS>/sonuclar/H03_ikincil.json yazar (varsa assert ile durur)"],
        "rc": {"h03_analiz": rc3, "h03_ikincil_yaz": rc4},
        "yeniden_uretilen_sha256": sha256(hedef) if hedef.exists() else None,
        "bayt_esit": hedef.exists() and sha256(hedef) == sha256(mev),
        "anahtarlar": an,
        "dogrula_kopyasi": ("sonuclar/faz15-betik/h03_ikincil/dogrula/: 6 A100 checkpoint'inin CPU full yeniden değerlendirmesi "
                            "ve K3 köprü doğrulaması (ithal_uni100_s42). Damgasız scratch çıktıları kalıcı olsun diye kopyalandı "
                            "(metrics.json, preds_valid.csv, h03u_tani.json)."),
    }
    OUT.write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"H02_rc": rapor["H02"]["rc"], "H02_analiz3": {k: v["durum"] for k, v in anahtar.items()},
                      "H02_f32": f32["durum"], "H02_uretilmeyen": uretilmeyen,
                      "H03_rc": rapor["H03"]["rc"], "H03_bayt_esit": rapor["H03"]["bayt_esit"],
                      "H03_farkli": [k for k, v in an.items() if v["durum"] != "esit"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
