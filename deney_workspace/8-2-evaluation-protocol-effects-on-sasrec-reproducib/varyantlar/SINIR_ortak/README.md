# SINIR_ortak: makale sonrası sınırlılık kontrolleri A1–A3 (kullanıcı onayı 2026-10-14)

- `sinir_kontrol.py` (sha256 176f875231ce…): `a1|a2|a3 --seed S --out {RUN_DIR}/metrics.json` ve `birlestir --kontrol A1|A2|A3`.
  - `HAKEM_ortak/ortak.py` DEĞİŞTİRİLMEDEN içe aktarılır. Çalışma anında yalnız `KOL["L50"]` eklenir.
  - Eğitim yok. A1 ve A3'te test yok. A2 yalnız mevcut `preds_test.csv`'leri okur, model yüklemez.
- `ONKAYIT_MUHUR.txt`: üç `BEKLENTI.md`'nin sha256'sı. Betik yazılmadan ve hiçbir koşumdan önce alındı (2026-10-14T19:22:33Z). Her run `*_tani.json`'da `onkayit.muhurle_esit` taşır.
- `komutlar.txt`: 9 `kosum.py` satırı ve 3 `birlestir` satırı. Koşum yerel CPU'da (M3 Pro), foreground, her biri 5 dk'nın altında: A1 ~146 s, A2 ~2 s, A3 ~11 s.
- **Duman:** 2026-10-14, scratch, `runs/`'a yazılmadı. A1 s42 300 kullanıcı (K1/K2/K3 geçti), A3 s42 300 kullanıcı (sıra farkı 0), A2 s42 (kimlik 24/24).
- **A1 hızlı skor yolu:** RecBole örneklenmiş değerlendirmesi kullanıcı × 101 satırı tek tek `forward`'dan geçiriyor; L200 pop100 bir değerlendirme CPU'da ~1,535 s sürüyor. Bunun yerine `forward` her kullanıcı için bir kez çalıştırılır, sonra `mul(seq_output, item_emb).sum(1)` hesaplanır; negatifler yükleyiciden aynen alınır. Eşdeğerlik denetlendi: ebeveyn 30 hücrede R11 sıralarıyla birebir, L50/L200 ana çekilişte `preds_valid` ile birebir.
