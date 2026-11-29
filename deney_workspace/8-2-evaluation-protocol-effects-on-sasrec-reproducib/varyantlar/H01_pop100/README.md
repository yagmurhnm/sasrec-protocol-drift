# H01_pop100

**Ebeveynden farkı:** yalnız `eval_args.mode` = `{valid: pop100, test: pop100}`. Aynı checkpoint (`rakip/checkpoints/seed_<s>/SASRec-best.pth`), yeniden eğitim yok, yalnız validation (test çağrılmaz).

Köprü: `varyantlar/H01_ortak/degerlendir.py` (ortak, 3 kol). Kart: `hipotezler/H01.md`. Beklenti: `kuyruk/h01-eval-mode.beklenti.json`.

Koşum (workspace kökünden, seed başına):
```bash
PY=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
$PY scripts/kosum.py --kok . --run-id h01a<asama>_pop100_s<s> --varyant H01_pop100 --seed <s> --kaynak-turu yeniden_degerlendirme \
   --hipotez H01 --ebeveyn baseline_ithal_s<s> --kuyruk h01-eval-mode --asama <asama> --etiket "..." \
   -- $PY varyantlar/H01_ortak/degerlendir.py --override varyantlar/H01_pop100/override.yaml --seed <s> --out {RUN_DIR}/metrics.json
```
