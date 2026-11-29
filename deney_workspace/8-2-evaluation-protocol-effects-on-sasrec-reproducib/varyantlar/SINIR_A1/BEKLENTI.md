# SINIR_A1: kol farklarının negatif çekiliş varyansı, L50 / L200 / ebeveyn (ön-kayıt)

**Etiket: makale sonrası sınırlılık kontrolü.** Kullanıcı onayı 2026-10-14 ("sınırlılık çözümü A", A1). Yerel CPU (M3 Pro), eğitim yok, test yok, yalnız valid. R11'i (`varyantlar/HAKEM_R11/BEKLENTI.md`) L50 ve L200 kollarına genişletir.

- **Yazılma zamanı:** 2026-10-14T19:21:19Z (ilk yazım dosya mtime'ı; mühür `varyantlar/SINIR_ortak/ONKAYIT_MUHUR.txt`). Bu dosya yazılırken SINIR betiği yoktu. Duman dahil hiçbir SINIR koşumu yapılmamıştı.
- **Ön-kayıttan önce yapılan tek yoklama (açıklama):** 2026-10-14 ~19:15Z, scratch, `runs/`'a yazılmadı. Aşağıdaki "hızlı skor yolu" ebeveyn s42 uni100'de, n42 ve n101 çekilişlerinde R11'in kullanıcı sıralarını (`runs/HAKEM_R11_s42/r11_kullanici_uni100.csv.gz`) 6,040/6,040 birebir verdi. NDCG@10 0.608818 ve 0.614068, ikisi de R11'de zaten var. Yeni sayı üretilmedi. L50 ve L200 hiç puanlanmadı.
- **Kural:** Koşumdan sonra değiştirilmez. Düzeltme gerekirse tarihli "Ek" yazılır, eşikler değişmez. Sonuç ne çıkarsa yazılır.

## 1. Tasarım

- **Kollar:**
  - ebeveyn: `rakip/checkpoints/seed_*/SASRec-best.pth`, mühür `MUHUR.json`.
  - L50: `ckpt/baseline_L50_tam_s*/SASRec-best.pth`, config `runs/baseline_L50_tam_s*/h03_ayrinti.json`, mühür `H03_MUHUR.json`.
  - L200: `ckpt/H03_len200_tam_s*/SASRec-best.pth`, config `runs/H03_len200_tam_s*/h03_ayrinti.json`, mühür `H03_MUHUR.json`.
  - Model seed'leri 42, 1234, 2020. sha256 mühürle eşlenir, izin listeli unpickler kullanılır (`HAKEM_ortak/ortak.py`, değiştirilmeden içe aktarılır).
- **Protokoller:** pop100 ve uni100 (H01 override'ları).
- **Negatif seed tanımı:** R11 ile aynı. `init_seed(s_n, True)` valid döngüsünden hemen önce çağrılır. s_n ∈ {s, 101, 202, 303, 404}.
  - s_n = s ana çekiliştir; makaledeki mevcut değerleri verir.
  - Hücre sayısı: 3 kol × 3 model seed'i × 5 çekiliş × 2 protokol = 90.
- **Hızlı skor yolu:** Negatifler RecBole valid yükleyicisinin collate'inden alınır, yani yükleyici aynen dolaşılır.
  - Skor, SASRec `predict`'inin aynısıdır: `forward`, her kullanıcı bloğunun ilk satırı için bir kez çalışır; sonra `mul(seq_output, item_emb).sum(1)` hesaplanır.
  - Gerekçe: L200 pop100'ün tek değerlendirmesi CPU'da ~1,535 sn sürüyor. Hızlı yol bunu saniyelere indiriyor.
  - Eşdeğerliği §2'deki kimlik denetimleri güvenceye alır.
- **Karşılaştırmalar:** c ∈ {L200−L50, L200−ebeveyn, L50−ebeveyn}. Hücre farkı D_c[s, n] = ortalama_u (m_x,u − m_y,u). Metrikler NDCG@10 ve HR@10.
  - Aynı (s, n)'de üç kol aynı negatifleri görür (ortak rastgele sayılar). Bu §2 K3'te denetlenir.

## 2. Kimlik denetimi (önce; tutmazsa DUR)

- **K1 (rc=9):** ebeveyn kolu, 5 çekiliş × 2 protokolün hepsinde, kullanıcı başına sırada R11'le **birebir** aynı olmalı (`runs/HAKEM_R11_s*/r11_kullanici_<prot>.csv.gz`, 6,040/6,040). Ana çekilişte NDCG@10 ve HR@10 `runs/h01a3_<prot>_s*/metrics.json` ile 4 hanede eşit olmalı.
- **K2 (rc=9):** L50 ve L200'ün ana çekilişi şunlarla **birebir** aynı olmalı:
  - kullanıcı sırası `runs/{baseline_L50,H03_len200}_<prot>_s*/preds_valid.csv` `sira_0` (sıra farkı 0);
  - NDCG@10 ve HR@10, `metrics.json` ile 4 hanede.
  - CPU olduğu için tolerans yoktur.
- **K3 (rc=8):** Her (s, s_n, protokol) için negatif parmak izi üç kolda aynı olmalı ve R11'in `neg_sha256`'sına eşit olmalı. Parmak izinin tanımı R11'le aynıdır: kullanıcı sırasıyla negatiflerin int64 baytları. Aynı değilse eşli tasarım geçersizdir.
- **K4 (uyarı):** ebeveyn düzey sd_neg'i, `sonuclar/HAKEM_R11.json` `sd_neg` değerini 1e-9 içinde vermeli.

## 3. Ölçülenler (protokol × metrik × karşılaştırma)

- **Δ̄5:** 15 hücrenin ortalaması (3 model seed'i × 5 çekiliş). Çekilişler üzerinden ortalanmış kol farkıdır.
- **Δ̄_ana:** 3 ana hücrenin ortalaması (s_n = s). Makaledeki mevcut değerdir.
- **Model seed'i başına 5 çekiliş ortalaması.**
- **Çekilişler-arası sd (eşli farkın çekiliş sd'si, tek çekiliş için):** sd_arasi = √(ortalama_s sd_n(D[s,·])²), ddof=1. R11'in ölçmediği büyüklük budur.
- **Çekiliş-içi sd (sabit çekilişte model seed'leri arası):** sd_ici = √(ortalama_{n∈ortak4} sd_s(D[·,n])²), ddof=1.
- **İki yönlü ayrıştırma (3 model × 4 ortak çekiliş):** MS_model, MS_cekilis, MS_kalinti ve varyans bileşenleri. Formüller R11'le aynıdır.
- **Kullanıcı örneklem SE'si (betimsel):** tek çekiliş içinde sd_u(d_u)/√n. Hücreler üzerinden karesel ortalaması alınır.
- **Düzey sd_neg:** her kol için R11 tanımıyla. Oran: sd_arasi(fark) / sd_neg(düzey, ebeveyn).
- **GA:** Δ̄5 için yüzdelik bootstrap. Kullanıcı farkı 15 hücre üzerinden ortalanır; B = 10,000, rng 20261014 (`ortak.boot_ga`).
- **İşaret sayımı:** sign(Δ̄5) ile aynı işaretli hücre sayısı (/15). Model seed'i başına, 5 çekilişin hepsi ana çekilişle aynı işaretli mi.

## 4. A priori beklenti

- **sd_arasi(fark), uni100 NDCG@10:** [0.0003, 0.0020].
  - Gerekçe: R11 düzey sd_neg'i ~0.0020. Ortak negatiflerde kolların kullanıcı başına çekiliş gürültüsü ρ ile ilişkiliyse sd_fark ≈ sd·√(2(1−ρ)) olur.
  - ρ ∈ [0.5, 0.99] için bu aralık ~0.0003–0.0020'dir. Aynı mimari ve aynı veri olduğu için ρ'nun yüksek olması beklenir.
- **Oran sd_arasi(fark) / sd_neg(düzey):** [0.15, 1.0].
- **Ana çekiliş yeniden üretimi:** birebir.

## 5. Yorum kuralı (önceden sabit)

- **E1 "eşli fark çekilişe dayanıklı":** sd_arasi(fark) < 0.5 × sd_neg(düzey, ebeveyn), aynı protokol ve metrikte.
- **E2:** aksi durum.
- Okuma, protokol × metrik × karşılaştırma başına yapılır. Özet satırı uni100 NDCG@10, L200−L50 için yazılır.
- **Ayırt edilebilirlik (R11 kuralının eşli sürümü, karşılaştırma başına):**
  - "Tek çekiliş gürültüsünden ayırt edilemez": 2 × sd_arasi(fark) ≥ |Δ̄_ana|.
  - Aksi halde "ayırt edilebilir".
  - Seed ortalamasının çekiliş sd'si de betimsel olarak raporlanır: sd_arasi/√3.
- **Fark sınıfı (Δ̄5 ve GA ile; eşik R14 ve proje durma eşiği 0.003):**
  - "belirgin": |Δ̄5| ≥ 0.003 ve GA sıfırı dışlıyor.
  - "fark yok": GA ⊂ (−0.003, +0.003).
  - "belirsiz": diğer durumlar.
- **Ana ↔ 5 çekiliş (betimsel):** |Δ̄_ana − Δ̄5| raporlanır.
- **Makale etkisi:**
  - R11 okumasındaki "L200−L50 uni100 NDCG farkı tek çekiliş gürültüsünden ayırt edilemez" cümlesi ve "eşli farkın çekiliş varyansı ölçülmedi" sınırlılığı, bu ölçümle güncellenir. Sonuç hangi yönde çıkarsa çıksın yazılır.
  - Test'teki örneklenmiş kol farkları bu kontrolde yeniden ölçülmez (test çağrısı yok).

## 6. Koşum ve çıktı

- `kosum.py` ile damgalı, yerel CPU: `runs/SINIR_A1_s{42,1234,2020}`, varyant `SINIR_A1`, hipotez `SINIR`, ebeveyn `HAKEM_R11_s<seed>`, aşama 3, `--kaynak-turu yeniden_degerlendirme`.
- `metrics.json` anahtarları `sinir_a1_` önekli; `val_` ve `test_` anahtarı yok.
- Run başına `a1_hucre.csv` (30 hücre) ve `a1_kullanici_<prot>.csv.gz`.
- Birleştirme: `sonuclar/SINIR_A1.json` ve `sonuclar/SINIR_A1_fark.csv`.
