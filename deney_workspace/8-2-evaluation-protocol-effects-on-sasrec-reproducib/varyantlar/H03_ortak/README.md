# H03_ortak: ikincil metrik köprüsü (uni100)

**Ebeveynden farkı:** yalnız `eval_args.mode` = uni100. Override `varyantlar/H01_uni100/override.yaml`'dan gelir. H03 tam aşamasının
A100 checkpoint'leri (`ckpt/<run>/SASRec-best.pth`) kullanılır; yeniden eğitim yok, yalnız validation, test çağrılmaz.
Varyant adları `H03_len200_uni100` ve `baseline_L50_uni100`. Kuyruk `h03-uni100`. İkisi de ayrı protokoldür ve ebeveyn olamaz.

Köprü `uni100_degerlendir.py`, `varyantlar/H01_ortak/degerlendir.py`'den uyarlandı. Değerlendirme sırası aynıdır; config kaynağı
`runs/<run>/h03_ayrinti.json`, mühür `sonuclar/muhurlu/H03_MUHUR.json`'dır. Pickle, kısıtlı unpickler ile açılır.
Doğrulama: K3 checkpoint'i seed 42 ile H01 değeri 0.6088 birebir üretildi. Bu köprünün full modu
(`varyantlar/baseline_full_reeval/override.yaml`), 6 checkpoint'in Colab full değerlerini CPU'da birebir verdi.

Koşum (workspace kökünden, seed başına):
```bash
PY=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
R=H03_len200_tam_s42   # veya baseline_L50_tam_s<s>
$PY scripts/kosum.py --kok . --run-id H03_len200_uni100_s42 --varyant H03_len200_uni100 --seed 42 \
   --kaynak-turu yeniden_degerlendirme --hipotez H03 --ebeveyn $R --kuyruk h03-uni100 --asama 3 --etiket "..." \
   -- $PY varyantlar/H03_ortak/uni100_degerlendir.py --ckpt ckpt/$R/SASRec-best.pth --cfg runs/$R/h03_ayrinti.json \
      --override varyantlar/H01_uni100/override.yaml --muhur sonuclar/muhurlu/H03_MUHUR.json --seed 42 --out {RUN_DIR}/metrics.json
```
Süre (M3 Pro CPU): L=50 için ~53 s/run, L=200 için ~213 s/run.
