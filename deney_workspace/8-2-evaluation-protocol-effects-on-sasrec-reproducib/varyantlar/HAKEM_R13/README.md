# HAKEM_R13: aynı-saniye patlama yapısı × L200−L50 (hakem sonrası, test sonrası ek kontrol)

**Ebeveynden farkı:** Model çalıştırılmaz. Mevcut valid `preds_valid.csv` dosyaları (ebeveyn, L50, L200) ham-saniye boşluk kovalarına ve float32 bağ kovalarına göre kırılır. Bu bir **damgasız analizdir** (`kosum.py` run'ı değil). Çıktı JSON'u girdi sha256'larını ve betik sha256'sını taşır.

- **Ön-kayıt:** `BEKLENTI.md`.
- **Koşum:** workspace kökünden `.venv/bin/python -I varyantlar/HAKEM_R13/r13_patlama.py` (~4 s).
- **Çıktılar:** `sonuclar/HAKEM_R13.json`, `sonuclar/HAKEM_R13_kova.csv`.
