# HAKEM_R14 (hakem sonrası, test sonrası ek kontrol; Colab A100, kullanıcı koşar)

**Ebeveynden farkı:** L200 (`H03_len200_tam`) checkpoint'leri, full valid. Girdi sağa kaydırılır, böylece son sorgu 49, 99 ya da 199. konuma gelir. Kollar: V0, K50@49, K50@99, K50@199, K100@99, K200@199. Eğitim yok, test yok, yalnız valid.

- **Ön-kayıt:** `BEKLENTI.md` (mühür `../HAKEM_ortak/ONKAYIT_MUHUR.txt`).
- **Betik:** `../HAKEM_ortak/revizyon_kontrol.py r14 --seed S --cihaz cuda --out {RUN_DIR}/metrics.json` (`kosum.py` altında). Birleştirme: `revizyon_kontrol.py birlestir --kontrol R14`.
- **Koşum:** `colab/revizyon-kontrol.ipynb` (paket `colab/revizyon-paket.zip`, talimat `colab/revizyon-README.md`). Defter `runs/HAKEM_R14_s{42,1234,2020}` ve `sonuclar/HAKEM_R14.json` üretir; bunlar `revizyon-sonuc.zip` ile geri gelir.
- **Yerel duman:** 2026-10-14, CPU, s42, 300 kullanıcı. Scratch WS'de koşuldu, `runs/`'a yazılmadı.
