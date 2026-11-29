# K5_test: test kilidi, tek açılış (2026-10-12)

**Ebeveynden farkı:** ağırlık, config ve bölme aynı. Valid kontrolünden sonra RecBole `test_data` dört protokolle değerlendirilir (full, maskeli, pop100, uni100). Yeniden eğitim yok, yerel CPU.

- Köprü: `test_degerlendir.py`. Plan ve komutlar: `plan.py`. Sürücü: `kos.sh` (36 koşumu `scripts/kosum.py` ile sırayla koşar).
- Analiz: `analiz.py` → `sonuclar/leaderboard-test.{md,csv}` ve `sonuclar/test-acilis.json`.
- Kollar: `baseline_ithal` (T4, `rakip/checkpoints`, MUHUR.json), `baseline_L50` ve `H03_len200` (A100, `ckpt/`, H03_MUHUR.json). Seed'ler 42, 1234, 2020.
- Run adı `<kol>-test_<protokol>_s<seed>`, varyant adı `<kol>_<protokol>-test`.
- Maskeli protokol: skorlar full ile aynıdır. Testte kullanıcının test hedefinden önceki tüm öğeleri (train ve valid) aday kümesinden çıkarılır. Geçmiş L'ye kırpılmaz, hedef maskelenmez. Valid kontrolünde maske yalnız train öğeleridir (K3.5 tanımı).
- Duman (yalnız valid, test çağrılmadı) 5 birleşimde önceki valid değerlerini birebir verdi: L50 maskeli 0.1898 (sıra farkı 0), ithal maskeli 0.1893 (0), L200 full 0.1391, L50 uni100 0.6102 (negatif sha eşit), ithal pop100 0.4799.

```bash
bash varyantlar/K5_test/kos.sh            # workspace kökünden
$PY varyantlar/K5_test/analiz.py
```
