#!/usr/bin/env python3
"""K5 test planı: 3 kol × 4 protokol × 3 seed = 36 koşum. Her koşum için kosum.py komutunu üretir.

  python varyantlar/K5_test/plan.py komutlar   # kabuk satırları (kos.sh bunları sırayla koşar)
  python varyantlar/K5_test/plan.py duman <kol> <protokol> <seed> <scratch_dizini>   # yalnız valid, test YOK

Run adı  : <kol>-test_<protokol>_s<seed>   (ör. H03_len200-test_maskeli_s42)
Varyant  : <kol>_<protokol>-test          (kosum.py M4 koruması "-test" son eki ister)
Ebeveyn  : kolun valid tam koşumu (baseline_ithal_s*, baseline_L50_tam_s*, H03_len200_tam_s*)
"""
import json
import shlex
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
PY = "/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python"
SEEDLER = (42, 1234, 2020)
PROTOKOLLER = ("full", "maskeli", "pop100", "uni100")
KOLLAR = ("baseline_ithal", "baseline_L50", "H03_len200")


def kol_kaynak(kol, s):
    if kol == "baseline_ithal":
        return dict(run=f"baseline_ithal_s{s}", ckpt=f"rakip/checkpoints/seed_{s}/SASRec-best.pth",
                    cfg=f"rakip/checkpoints/seed_{s}/SASRec-last.pth", muhur="sonuclar/muhurlu/MUHUR.json")
    run = f"{kol}_tam_s{s}"
    return dict(run=run, ckpt=f"ckpt/{run}/SASRec-best.pth", cfg=f"runs/{run}/h03_ayrinti.json",
                muhur="sonuclar/muhurlu/H03_MUHUR.json")


def met(run):
    return json.loads((WS / "runs" / run / "metrics.json").read_text(encoding="utf-8"))


def kontrol(kol, prot, s):
    k = kol_kaynak(kol, s)
    if prot == "full":
        return {"--kontrol-valid": met(k["run"])["val_ndcg@10"], "--kontrol-kaynak": f"runs/{k['run']}/metrics.json val_ndcg@10"}
    if prot == "maskeli":
        oz = json.loads((WS / "sonuclar/hata-analizi-betik/cikti/maskeli_ozet.json").read_text(encoding="utf-8"))
        return {"--kontrol-valid": round(oz[k["run"]]["ndcg_maskeli"], 4),
                "--kontrol-kaynak": f"sonuclar/hata-analizi-betik/cikti/maskeli_ozet.json[{k['run']}].ndcg_maskeli (K3.5)",
                "--kontrol-maskeli-csv": f"sonuclar/hata-analizi-betik/cikti/maskeli_{k['run']}.csv"}
    if kol == "baseline_ithal":
        r = f"h01a3_{prot}_s{s}"
        return {"--kontrol-valid": met(r)["val_ndcg@10"], "--kontrol-kaynak": f"runs/{r}/metrics.json val_ndcg@10 (H01 aşama 3)"}
    if prot == "uni100":
        r = f"{kol}_uni100_s{s}"
        m = met(r)
        return {"--kontrol-valid": m["val_ndcg@10"], "--kontrol-valid-neg-sha": m["negatif_sha256"],
                "--kontrol-kaynak": f"runs/{r}/metrics.json val_ndcg@10 + negatif_sha256 (H03 ikincil)"}
    return {"--kontrol-kaynak": "YOK — bu kolda pop100 valid daha önce ölçülmedi; yalnız ölçülür, negatifler kollar arası sha ile denetlenir"}


def kopru_argv(kol, prot, s, out):
    k = kol_kaynak(kol, s)
    argv = [PY, "varyantlar/K5_test/test_degerlendir.py", "--ckpt", k["ckpt"], "--cfg", k["cfg"], "--muhur", k["muhur"],
            "--protokol", prot, "--seed", str(s)]
    for a, v in kontrol(kol, prot, s).items():
        argv += [a, str(v)]
    return argv + ["--out", out]


def komutlar():
    satir = []
    for s in SEEDLER:
        for kol in KOLLAR:
            for prot in PROTOKOLLER:
                k = kol_kaynak(kol, s)
                run_id = f"{kol}-test_{prot}_s{s}"
                etiket = f"K5 test kilidi (tek sefer): {kol} checkpoint, test {prot}, yerel CPU çıkarım"
                cmd = [PY, "scripts/kosum.py", "--kok", ".", "--run-id", run_id, "--varyant", f"{kol}_{prot}-test",
                       "--seed", str(s), "--kaynak-turu", "yeniden_degerlendirme", "--hipotez", "K5",
                       "--ebeveyn", k["run"], "--kuyruk", "k5-test", "--asama", "3", "--etiket", etiket,
                       "--zaman-siniri-dk", "30", "--"] + kopru_argv(kol, prot, s, "{RUN_DIR}/metrics.json")
                satir.append(" ".join(shlex.quote(c) for c in cmd))
    return satir


if __name__ == "__main__":
    if sys.argv[1] == "komutlar":
        print("\n".join(komutlar()))
    elif sys.argv[1] == "duman":
        kol, prot, s, sc = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
        print(" ".join(shlex.quote(c) for c in kopru_argv(kol, prot, s, f"{sc}/{kol}_{prot}_s{s}/metrics.json")
                       + ["--duman-yalniz-valid"]))
