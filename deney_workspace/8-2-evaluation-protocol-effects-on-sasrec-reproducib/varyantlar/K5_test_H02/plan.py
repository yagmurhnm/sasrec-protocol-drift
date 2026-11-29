#!/usr/bin/env python3
"""K5 ikinci test açılışı (H02_P2) planı: 1 kol × 4 protokol × 3 seed = 12 koşum.

  python varyantlar/K5_test_H02/plan.py komutlar   # kabuk satırları (kos.sh bunları sırayla koşar)

Yalnız kimlik kapısı GEÇEN seed'ler plana girer (varyantlar/K5_test_H02/kapi/kimlik_kapisi_s<seed>.json, "gecti": true).
Run adı : H02_P2-test_<protokol>_s<seed>
Varyant : H02_P2_<protokol>-test            (kosum.py M4 koruması "-test" son eki ister)
Ebeveyn : H02_P2_tam_s<seed>                (aynı checkpoint'in valid tam koşumu; P1 ebeveyn DEĞİL — ayrı protokol)
"""
import json
import shlex
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
PY = "/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python"
SEEDLER = (42, 1234, 2020)
PROTOKOLLER = ("full", "maskeli", "pop100", "uni100")
SINIR_DK = {"full": 30, "maskeli": 30, "pop100": 90, "uni100": 90}


def kapi_gecti(s):
    p = WS / f"varyantlar/K5_test_H02/kapi/kimlik_kapisi_s{s}.json"
    return p.exists() and json.loads(p.read_text(encoding="utf-8"))["kapi"]["gecti"] is True


def komutlar():
    satir = []
    for s in SEEDLER:
        if not kapi_gecti(s):
            raise SystemExit(f"kimlik kapısı s{s} GEÇMEDİ/YOK — plan üretilmez")
        for prot in PROTOKOLLER:
            etiket = f"K5 ikinci test açılışı (H02_P2, ayrı beyan): P2 checkpoint, test {prot}, yerel CPU çıkarım"
            cmd = [PY, "scripts/kosum.py", "--kok", ".", "--run-id", f"H02_P2-test_{prot}_s{s}",
                   "--varyant", f"H02_P2_{prot}-test", "--seed", str(s), "--kaynak-turu", "yeniden_degerlendirme",
                   "--hipotez", "K5-H02", "--ebeveyn", f"H02_P2_tam_s{s}", "--kuyruk", "k5-test-h02", "--asama", "3",
                   "--etiket", etiket, "--zaman-siniri-dk", str(SINIR_DK[prot]), "--",
                   PY, "varyantlar/K5_test_H02/test_degerlendir_p2.py", "--protokol", prot, "--seed", str(s),
                   "--out", "{RUN_DIR}/metrics.json"]
            satir.append(" ".join(shlex.quote(c) for c in cmd))
    return satir


if __name__ == "__main__":
    if sys.argv[1] == "komutlar":
        print("\n".join(komutlar()))
