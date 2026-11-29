# SINIR_A3 (makale sonrası sınırlılık kontrolü; YAKLAŞIK, eğitimsiz)

**Ebeveynden (baseline_ithal) farkı:** Valid hedefleri ve girdileri, float32 yerine ham saniye sırasıyla kurulur (eşitlikte dosya sırası). Aynı ağırlıklarla full ve maskeli yeniden puanlanır. Eğitim verisi float32 sırasıyla kurulduğu için ölçüm yaklaşıktır. Sızıntılı kullanıcılar (ham hedef float32 train'de) birincil kümeden dışlanır.

- Ön-kayıt: `BEKLENTI.md`.
- Koşum: `../SINIR_ortak/komutlar.txt` satır 7–9 (`runs/SINIR_A3_s*`). Ardından `birlestir --kontrol A3`.
- Çıktı: `sonuclar/SINIR_A3.json`, `sonuclar/SINIR_A3_kume.csv`.
