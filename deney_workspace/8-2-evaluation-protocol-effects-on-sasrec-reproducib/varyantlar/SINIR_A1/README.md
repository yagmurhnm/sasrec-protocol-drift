# SINIR_A1 (makale sonrası sınırlılık kontrolü)

**Ebeveynden (HAKEM_R11) farkı:** R11'in 5 negatif çekilişi ({s,101,202,303,404}) L50 ve L200 checkpoint'lerine de uygulanır. Kol farklarının (L200−L50, L200−ebeveyn, L50−ebeveyn) çekiliş varyansı eşli olarak ölçülür. Yalnız valid, pop100 + uni100.

- Ön-kayıt: `BEKLENTI.md` (mühür `../SINIR_ortak/ONKAYIT_MUHUR.txt`).
- Koşum (DWS kökünden): `../SINIR_ortak/komutlar.txt` satır 1–3 (`kosum.py` → `runs/SINIR_A1_s{42,1234,2020}`). Ardından `sinir_kontrol.py birlestir --kontrol A1`.
- Çıktı: `sonuclar/SINIR_A1.json`, `sonuclar/SINIR_A1_fark.csv` (12 satır), `sonuclar/SINIR_A1_hucre.csv` (90 hücre).
