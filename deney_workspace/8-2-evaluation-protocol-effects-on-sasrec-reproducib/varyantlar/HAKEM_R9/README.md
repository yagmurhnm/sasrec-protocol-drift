# HAKEM_R9: örneklenmiş metriklerin analitik beklentisi (hakem sonrası, test sonrası ek kontrol)

**Ebeveynden farkı:** Ağırlık, config ve bölme `baseline_ithal_s*` ile aynı. Ebeveynin full valid skorlarından uni100 ve pop100'ün analitik beklentisi hesaplanır: uni için kesin Markov, pop için RecBole kuralıyla Monte Carlo (R=1000), ayrıca binom yaklaşımı. Bu beklenti, H01'in gözlenen tek çekilişiyle kova kova karşılaştırılır. Eğitim yok, test yok, yerel CPU.

- **Ön-kayıt:** `BEKLENTI.md` (mühür `../HAKEM_ortak/ONKAYIT_MUHUR.txt`).
- **Betik:** `r9_analitik.py` (`seed`, `birlestir`). Koşum satırları `komutlar.txt` içinde; workspace kökünden sırayla çalıştırın.
- **Çıktılar:**
  - `runs/HAKEM_R9_s{42,1234,2020}/` (`r9_kullanici.csv`, `r9_tani.json`, `metrics.json`; `hakem_` önekli, leaderboard'a girmez)
  - `sonuclar/HAKEM_R9.json`
  - `sonuclar/HAKEM_R9_kova.csv`
- **Süre:** seed başına ~122 s CPU (M3 Pro). Bunun ~105 s'si Monte Carlo.
