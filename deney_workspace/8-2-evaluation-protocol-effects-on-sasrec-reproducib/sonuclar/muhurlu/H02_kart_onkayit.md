# H02 — Bölme protokolü: LOO (P1) → global zamansal RS [0.8, 0.1, 0.1] (P2), 3 seed yeniden eğitim

*Ön-kayıt tarihi: 2026-10-07 (saat için dosyanın mtime'ı esas alınır, M1 denetimi mtime ile yapılır).
Bu kart koşumdan ÖNCE yazılır ve sonradan değiştirilmez. Düzeltme gerekirse yeni kart açılır (H02b).*

> **KULLANICI ONAYI GEREKİR:** bölmeyi (train/valid/test kümelerini) değiştiriyor. Konu kartının 4.
> stratejisi bunu kapsıyor, ama otomatik koşmaz.
> **Keşifsel ve çift yönlü:** literatürde bu karşılaştırma için mutlak NDCG@10 farkı yok (aşağıda Kaynak).
> Kartın ön-kayıtlı iddiası yön değil, **etkinin büyüklük sınıfı**.

| Alan | İçerik |
|---|---|
| Ebeveyn varyant | `baseline` (SASRec, RecBole 1.2.1 varsayılanları + `train_neg_sample_args: None`, `load_col` timestamp, `valid_metric: NDCG@10`, `stopping_step: 10`, `epochs: 300`. P1: LS valid_and_test, TO, group_by user, full. Seed {42, 1234, 2020}, Colab T4). (run: `baseline_ithal_s42`, `baseline_ithal_s1234`, `baseline_ithal_s2020`; K3 içe aktarımı 2026-10-09, `sonuclar/replikasyon-kapisi.md`. Kaynak `../../../sonuclar/RAPOR.md` §1.) |
| Değişen tek şey | Bölme protokolü P1 → **P2** (`data/data_manifest.md` §P2): `eval_args.split` `{LS: valid_and_test}` → `{RS: [0.8, 0.1, 0.1]}` ve `group_by` `user` → `null`. İki config anahtarı tek bir karar: "global zamansal bölme". `order: TO` ve `mode: full` aynı kalır. Model P2 train'inde sıfırdan eğitilir, erken durdurma ve en iyi checkpoint seçimi **P2 valid** ile yapılır. |
| Mekanizma (neden işlesin?) | P1'de test (ve valid) örneklerinin %99.98'i en az bir başka kullanıcının train etkileşiminden zamanca önce geliyor. Ortalama bir valid örneğinden sonra train'in %44.9'u gerçekleşmiş (manifest V5-b). Model değerlendirme anında henüz var olmayan global popülerlik ve birlikte-görülme bilgisiyle eğitiliyor (Ji vd. 2023 tipi zamansal sızıntı). P2 bu sızıntıyı kaldırır: train ≤ valid ≤ test, float32 sırasında doğrulandı. Ancak P2 aynı zamanda değerlendirme kümesini de değiştirir (aşağıda "Neyi ölçer"). Bu yüzden Δ yalnız sızıntıya atfedilemez. |
| Kaynak | Ji vd. 2023 (TOIS, DOI 10.1145/3569930): global zaman çizgisine uyulmaması sızıntı yaratır, etkisi önceden kestirilemez. Meng vd. 2020 (RecSys): bölme stratejisi sistem sıralamasını değiştirir. Gusak vd. 2025 "Time to Split" (RecSys, DOI 10.1145/3705328.3748164) T6: LOO ile GTS-successive arasında model sıralaması Kendall τ = 0.71. Bu kaynaklar yalnız sıra korelasyonu veriyor, mutlak fark vermiyor (2026-10-07'de yeniden kontrol edildi: https://arxiv.org/html/2507.16289v1). SplitLight (arXiv 2602.19339) de ML-1M SASRec için LOO–GTS mutlak değeri vermiyor (2026-10-07 kontrol). Çıpa §5c: "SASRec ML-1M için LOO–GTS mutlak NDCG@10 farkı hakemli kaynakta bulunamadı." |
| Ana metrik + yön | `val_ndcg@10` (`max`), split: **validation**. P2 valid = global zaman sırasının %80–%90 dilimi: 99,416 örnek, 1,135 kullanıcı, 2000-12-02 – 2000-12-30. Metrik RecBole'un yerel ortalaması, yani **örnek-ortalamalı**. P1'in valid'i ise kullanıcı-ortalamalı (6,040 kullanıcı, kullanıcı başına 1 örnek). Test'e bakılmaz. |
| Beklenen etki (yön + büyüklük) | **Ön-kayıtlı iddia (büyüklük):** \|Δ\| = \|val_P2 − val_P1\| **≥ 0.01**. Bu, seed std'sinin (0.0012) ~8 katı. Bölme değişince raporlanan sayının seed gürültüsünün çok üstünde oynadığı anlamına gelir. Olasılık tahmini ~0.6. **Yön:** çift yönlü. Zayıf öncül aşağı yönde (Δ < 0), güven düşük. Aşağı yönde etkenler: sızıntının kalkması, train hedeflerinin %19 azalması (982,089 → 795,337), 1 aylık ileri kayma. Yukarı yönde etkenler: P2 valid örnek-ortalamalı olduğu için çok aktif kullanıcıların uzun oturumları ağırlık kazanıyor (kullanıcı başına medyan ~39 örnek, test için ölçülmüş). Ayrıca valid penceresi train'e bitişik (popülerlik kayması küçük). Makul mutlak aralık (türetilmiş, kaynaksız): val_P2 ∈ **[0.04, 0.17]**. **Kullanılmayan bilgi:** önceki sızıntılı denemenin 0.0950/0.0955 değerleri P2 **test** kümesinde ve sızıntılı modelle ölçüldü. Test ve sızıntı nedeniyle bu beklentiye girdi olarak alınmadı. |
| Literatürde görülmemiş kadar iyi eşiği | val_P2 > val_P1 + **0.03** (yani > 0.1726) → İNCELE (çıpa §5c, türetilmiş). Sızıntı kalkınca beklenmeyen yön: P2'de gizli bir sızıntı ya da yanlış split akla gelmeli. Mutlak val_P2 > **0.20** → tavan ihlali, İNCELE (çıpa §5 tavan kuralı). Alt uç: val_P2 < **0.02** → İNCELE (eğitim başarısızlığı şüphesi; şans düzeyi ≈ 10/3,706 = 0.0027 HR). |
| Bütçe | P2 epoch ≈ 0.81 × baseline train süresi (hedef örnek oranı 795,337/982,089) + daha büyük valid (99,416 örnek ≈ 25 eval batch'i, LOO'da 2) ≈ **~90–95 s/epoch** (T4'te baseline 105 s/epoch). Epoch sayısı bilinmiyor, LOO'da 53–66. Varsayım 40–80, merkez 60. **Tam:** 3 seed × 60 × ~93 s ≈ **4.7 GPU-saat** (aralık 3.1–6.2). **Ön-uçuş:** 2 seed × 3 epoch (H02 + baseline_kisa) ≈ 0.4 GPU-saat. **Duman:** yerel CPU (P2 1 epoch + baseline 1 epoch, ~15–20 dk, GPU değil). **Toplam ≈ 5.1 GPU-saat; üst sınır 7.0.** Aşamalar: duman → ön-uçuş → tam. |
| Öldürme kuralı (kill) | (1) `scripts/split_dogrula.py --protokol P2_TO_RS811` çıkış kodu 3 → DUR (split parmak izi farklı). (2) Sızıntı sayımı: P2 valid veya test (user, item) çiftinin train'de bulunma oranı > 0 → DUR (manifest V5-c: beklenen 0). (3) Herhangi bir seed'de val_P2 < 0.02 → İNCELE, tam sonuç raporlanmaz. (4) Bütçe: ön-uçuşta ölçülen T4 epoch süresi × 80 epoch × 3 seed > 7.0 saat (yani epoch süresi > 105 s × 1.0) → tam aşama başlamaz, kullanıcıya sorulur. (5) **Bulgu kuralı (betikle):** 3 seed ortalamasında \|Δ\| < 0.003 → "bölme etkisi saptanmadı" (ön-kayıtlı ≥0.01 iddiası ÇÜRÜDÜ). 0.003 ≤ \|Δ\| < 0.01 → "küçük etki" (iddia çürüdü, etki var). \|Δ\| ≥ 0.01 → iddia tuttu, yön raporlanır. **Leaderboard'da ayrı protokol satırına yazılır, sonraki kartların ebeveyni olamaz** (değerlendirme kümesi farklı). konu.md'deki "Δ<0.003" durma kuralına katılmaz. |
| Yan etkiler / izlenecek ikincil metrikler | val HR@10 ve MRR@10. **Kullanıcı-ortalamalı** P2 val NDCG@10 (örnek başına skor gerekir, K3.5 kullanıcı-skor betiğine bağlı). Ölçek farkını ayrıştırmanın tek yolu bu. Kullanıcı aktivite çeyreğine göre P2 val NDCG@10 (ağır kullanıcı ağırlığı). En iyi epoch ve toplam epoch sayısı (P1: 41/49/54 en iyi). Epoch süresi. Valid'deki soğuk hedef sayısı (manifest: 17). P1 ile seed başına fark. |
| Ablasyon planı | Etki bileşik olduğu için ayrıştırma ayrı kartlara bırakılır (her biri KULLANICI ONAYI GEREKİR): (a) aynı P2 modeli, valid kümesi kullanıcı başına 1 örneğe indirgenmiş (son örnek) → örnek/kullanıcı ortalaması farkını izole eder. (b) P1 train'i P2 train penceresine kırpılmış LOO → veri miktarı etkisini izole eder. (c) RecBole `TS` (P2b) → valid tanımı etkisi. İlk turda hiçbiri koşulmaz. |

## Bu karşılaştırma neyi ölçer, neyi ölçemez

**Ölçer:** Aynı model ve aynı eğitim tarifi (RecBole SASRec varsayılanları) için, bölme protokolü P1'den
P2'ye geçince **raporlanan validation NDCG@10 değerinin ne kadar oynadığını**. Yani "tek sayılık bir
SASRec ML-1M sonucunun bölmeye duyarlılığı". Bu, makalenin protokol duyarlılığı tablosunun bir hücresi.

**Ölçemez:**
1. **Saf sızıntı etkisini.** P1 ve P2 değerlendirme kümeleri farklı. Popülasyon farklı (6,040 ve 1,135
   kullanıcı). Hedef sayısı farklı (kullanıcı başına 1, ya da çok). Zaman penceresi farklı (2000–2003'e
   yayılmış, ya da yalnız Aralık 2000). Ortalama birimi farklı (kullanıcı ya da örnek). Train büyüklüğü
   farklı (−%19). Δ bu farkların toplamı.
2. **Model kalitesindeki "iyileşme/kötüleşme"yi.** Δ > 0 "P2 modeli daha iyi" demek değildir. Bu yüzden
   kart ebeveyn adayı olamaz.
3. **Test genellemesini.** P2 valid (1 ay, yoğun) ile P2 test (2000-12-30 – 2003-02-28, 26 aylık seyrek
   kuyruk, 197 kullanıcının train'de hiç hedefi yok) çok farklı rejimler. P2 valid'de seçilen model P2
   test'e iyi aktarılmayabilir. Bu da ayrıca bir protokol bulgusu, ama test kilitli olduğu için yalnız K5'te
   bakılır.
4. **Model sıralamasının değişip değişmediğini.** Tek model var. Bunun için H04 gerekir (kullanıcı kararı
   bekliyor).

## Ayrı not — başarısız (geçersiz) önceki deneme (bu kartın parçası DEĞİL)

- **Ne denendi (orkestra dışı, 4 ve 6 Ekim):** P1 (LOO) train'iyle eğitilmiş checkpoint'ler, yeniden
  eğitilmeden P2 **test** kümesinde değerlendirildi.
- **Ölçülen:** test NDCG@10 0.0950 (seed 42) / 0.0955 (seed 2020), n=2. Test etkileşimi 99,416. Test
  (user, item) çiftlerinin **%97.6'sı** modelin eğitim kümesinde görülmüş.
- **Neden geçersiz:** P1 train'i her kullanıcının son iki etkileşimi dışındaki her şeyi, dolayısıyla P2
  test penceresinin neredeyse tamamını içeriyor. Model test hedeflerinin çoğunu eğitim hedefi olarak
  görmüş. Ölçülen şey genelleme değil.
- **Öğrenilen:** Bölme protokolünü değiştirmek **yeniden eğitim** gerektirir. Bir checkpoint'i başka
  bir bölmenin test kümesinde değerlendirmek o bölmenin sızıntı güvencesini taşımaz. Bu satır makalenin
  "başarısız denemeler" tablosuna girer (D4).
- **Kullanım kısıtı:** Bu değerler test kümesinden geldiği için H02'nin hiçbir beklentisine, eşiğine ya da
  seçimine girdi olmadı ve olmayacak.
- Kaynak: `../../../sonuclar/RAPOR.md` §2.2 ve Bulgu 4; `screenshots/…20.55.40.png`, `…2026-10-04 at 23.25.23.png`.

## Uygulama notu (kısa)

`varyantlar/H02_P2/override.yaml`: `eval_args: {split: {RS: [0.8, 0.1, 0.1]}, order: TO, group_by: ~, mode: {valid: full, test: full}}`.
Diğer her şey ebeveynle aynı (`valid_metric: NDCG@10`, `stopping_step: 10`, `epochs: 300`, batch 2048,
`MAX_ITEM_LIST_LENGTH: 50`). Koşum öncesi `python -I scripts/split_dogrula.py --ws . --protokol P2_TO_RS811`
çalıştırılır. **Döngü boyunca test değerlendirmesi çağrılmaz:** `trainer.fit(..., valid_data)` sonrası
`evaluate(test_data)` yok, `metrics.json`'da yalnız `val_*` (M4). Kullanıcı-ortalamalı ikincil metrik
için örnek başına (user_id, rank) valid dökümü `runs/<id>/valid_per_sample.csv`'ye yazılmalı (koşucuya
eklenecek). Rakip koduna dokunulmaz. Colab: seed başına klasör + resume (önceki altyapı).

## beklenti.json girdisi (öneri → `kuyruk/h02-p2-split.beklenti.json`)

```json
{
  "_aciklama": "H02 — P1→P2 bölme, yeniden eğitim. Çift yönlü: yon_vs kuralı YOK. Aralıklar mekanik akıl sağlığı + çıpa §5c tavanı.",
  "metrik": "val_ndcg@10",
  "yon": "max",
  "asama": {
    "1": {
      "aciklama": "DUMAN — yerel CPU, seed 2020, 1 epoch; baseline 1 epoch aynı kuyrukta",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "min_kosum", "n": 2},
        {"tur": "aralik", "varyant": "baseline", "alt": 0.068, "ust": 0.073, "kaynak": "önceki çalışma SUREC-RAPORU §1: 3 Eki 21:27 ve 4 Eki 17:32 yerel CPU, epoch 0 valid NDCG@10 = 0.0706 (iki paralel koşum birebir aynı)"},
        {"tur": "aralik", "varyant": "H02_P2", "alt": 0.01, "ust": 0.15, "kaynak": "türetilmiş akıl sağlığı aralığı: alt = şans düzeyinin (HR 10/3706) birkaç katı; üst = tam eğitilmiş P1 valid 0.1426 + pay (1 epoch'ta bunun üstü şüpheli)"}
      ]
    },
    "2": {
      "aciklama": "ÖN-UÇUŞ — Colab T4, seed 42 ve 1234, 3 epoch; baseline_kisa aynı ayarla",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "farkli_seedler_farkli"},
        {"tur": "kollar_farkli"},
        {"tur": "aralik", "varyant": "baseline_kisa", "alt": 0.09, "ust": 0.146, "kaynak": "önceki çalışma: epoch 1 valid 0.0995 (CPU); tam eğitim en iyi valid 0.1426±0.0012 (RAPOR §1), üst = ort + 3 std"},
        {"tur": "aralik", "varyant": "H02_P2", "alt": 0.02, "ust": 0.1726, "kaynak": "alt: eğitim başarısızlığı sınırı (kart); üst: P1 valid 0.1426 + 0.03 (literatur-cipa §5c İNCELE eşiği)"},
        {"tur": "tavan", "varyant": "H02_P2", "referans": "baseline_kisa", "en_cok": 0.03, "kaynak": "literatur-cipa §5c: GTS'nin LOO'dan >+0.03 yüksek çıkması İNCELE (türetilmiş)"},
        {"tur": "sure_orani", "referans": "baseline_kisa", "en_cok": 1.5},
        {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 60, "ust": 1800}
      ]
    },
    "3": {
      "aciklama": "TAM — Colab T4, 3 seed {42,1234,2020}, erken durdurma P2 valid",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "farkli_seedler_farkli"},
        {"tur": "min_kosum", "n": 3},
        {"tur": "aralik", "varyant": "H02_P2", "alt": 0.02, "ust": 0.1726, "kaynak": "kart H02: alt eğitim başarısızlığı; üst P1 valid 0.1426 + 0.03 (literatur-cipa §5c)"},
        {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 600, "ust": 9000}
      ]
    }
  }
}
```

`ikincil_aralik` üst sınırı 9000 s/seed = 2.5 saat. Kart bütçesi üst ucuna göre: 80 epoch × ~100 s ≈ 2.2
saat, artı veri kurulumu.

## Sonuç (koşumdan SONRA doldurulur — kart üstü değiştirilmez)

- Koşumlar: —
- Ölçülen: —
- Karar: (koşumdan sonra; bulgu kuralı (5)'e göre sınıf + gerekirse İNCELE)
- Öğrenilen: —
