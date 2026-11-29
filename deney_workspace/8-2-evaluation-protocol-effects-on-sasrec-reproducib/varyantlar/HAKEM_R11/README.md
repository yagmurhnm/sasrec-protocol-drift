# HAKEM_R11 (hakem sonrası, test sonrası ek kontrol; Colab A100, kullanıcı koşar)

**Ebeveynden farkı:** Ebeveyn checkpoint'leri, pop100 ve uni100 valid. Negatif seed'i {s, 101, 202, 303, 404} ile değiştirilir: `init_seed(s_n)` valid döngüsünden hemen önce çağrılır. Ana seed H01'i birebir üretir. Eğitim yok, test yok, yalnız valid.

- **Ön-kayıt:** `BEKLENTI.md` (mühür `../HAKEM_ortak/ONKAYIT_MUHUR.txt`).
- **Betik:** `../HAKEM_ortak/revizyon_kontrol.py r11 --seed S --cihaz cuda --out {RUN_DIR}/metrics.json` (`kosum.py` altında). Birleştirme: `revizyon_kontrol.py birlestir --kontrol R11`.
- **Koşum:** `colab/revizyon-kontrol.ipynb` (paket `colab/revizyon-paket.zip`, talimat `colab/revizyon-README.md`). Defter `runs/HAKEM_R11_s{42,1234,2020}` ve `sonuclar/HAKEM_R11.json` üretir; bunlar `revizyon-sonuc.zip` ile geri gelir.
- **Yerel duman:** 2026-10-14, CPU, s42, 300 kullanıcı. Scratch WS'de koşuldu, `runs/`'a yazılmadı.
