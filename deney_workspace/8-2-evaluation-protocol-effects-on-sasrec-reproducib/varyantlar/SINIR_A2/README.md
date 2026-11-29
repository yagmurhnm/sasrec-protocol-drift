# SINIR_A2 (makale sonrası sınırlılık kontrolü; KEŞİFSEL, TEST SONRASI)

**Ebeveynden (K5 test açılışı) farkı:** Yeni değerlendirme yok. K5'in 36 `preds_test.csv`'si, K3.5 alt grup tanımlarıyla kırılır: popülerlik kademesi head/torso/tail ve geçmiş kovası ≤50/51–200/>200. Valid karşılıkları yan yana konur.

- Ön-kayıt: `BEKLENTI.md`.
- Koşum: `../SINIR_ortak/komutlar.txt` satır 4–6 (`runs/SINIR_A2-test_s*`; run adında `-test` var, doğrulama leaderboard'una girmez). Ardından `birlestir --kontrol A2`.
- Çıktı: `sonuclar/SINIR_A2.json`, `sonuclar/SINIR_A2_kirilim.csv`, `sonuclar/SINIR_A2_fark.csv` (144 satır: 72 hücre × valid/test).
