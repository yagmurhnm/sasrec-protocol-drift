# HAKEM_R12 (hakem sonrası, test sonrası ek kontrol; Colab A100, kullanıcı koşar)

**Ebeveynden farkı:** Ebeveyn checkpoint'lerinin full valid skorları, özgün Kang & McAuley `evaluate_valid` protokolüyle puanlanır (kang205/SASRec@e3738967): 100 tekdüze negatif, geçmiş dışlanır, hedef dışlanmaz, tekrar sayılır. RandomState(s_n) ile 5 çekiliş yapılır; ek olarak kesin Binom beklentisi hesaplanır. Eğitim yok, test yok, yalnız valid.

- **Ön-kayıt:** `BEKLENTI.md` (mühür `../HAKEM_ortak/ONKAYIT_MUHUR.txt`).
- **Betik:** `../HAKEM_ortak/revizyon_kontrol.py r12 --seed S --cihaz cuda --out {RUN_DIR}/metrics.json` (`kosum.py` altında). Birleştirme: `revizyon_kontrol.py birlestir --kontrol R12`.
- **Koşum:** `colab/revizyon-kontrol.ipynb` (paket `colab/revizyon-paket.zip`, talimat `colab/revizyon-README.md`). Defter `runs/HAKEM_R12_s{42,1234,2020}` ve `sonuclar/HAKEM_R12.json` üretir; bunlar `revizyon-sonuc.zip` ile geri gelir.
- **Yerel duman:** 2026-10-14, CPU, s42, 300 kullanıcı. Scratch WS'de koşuldu, `runs/`'a yazılmadı.
