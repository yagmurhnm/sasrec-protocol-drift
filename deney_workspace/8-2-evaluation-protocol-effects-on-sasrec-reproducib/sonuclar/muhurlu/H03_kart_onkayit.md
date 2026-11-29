# H03 — Dizi uzunluğu: MAX_ITEM_LIST_LENGTH 50 → 200 (3 seed yeniden eğitim)

*Ön-kayıt tarihi: 2026-10-07 (saat için dosyanın mtime'ı esas alınır, M1 denetimi mtime ile yapılır).
Bu kart koşumdan ÖNCE yazılır ve sonradan değiştirilmez. Düzeltme gerekirse yeni kart açılır (H03c ve
sonrası; "H03b" adı orkestratör kararıyla L=100 ara noktasına ayrıldı, bkz. SIRALAMA.md).*

> Protokol (bölme, metrik, veri) değişmiyor: değerlendirme kümesi ebeveynle birebir aynı (P1 valid,
> 6,040 örnek). Bu yüzden ayrıca kullanıcı onayı gerekmiyor. Bu, tur 1'de aynı protokol içinde gerçek bir
> Δ ölçen tek kart.
> **BÜTÇE UYARISI:** merkezi tahmin (~24 GPU-saat) toplam bütçeyi (~20) tek başına aşıyor. Tam aşama,
> ön-uçuştaki ölçülmüş süre kapısına bağlı (Öldürme kuralı 4).

| Alan | İçerik |
|---|---|
| Ebeveyn varyant | `baseline` (SASRec, RecBole 1.2.1 varsayılanları + `train_neg_sample_args: None`, `load_col` timestamp, `valid_metric: NDCG@10`, `stopping_step: 10`, `epochs: 300`, P1 LOO full, seed {42, 1234, 2020}, Colab T4). (run: `baseline_ithal_s42`, `baseline_ithal_s1234`, `baseline_ithal_s2020`; K3 içe aktarımı 2026-10-09, `sonuclar/replikasyon-kapisi.md`. Kaynak `../../../sonuclar/RAPOR.md` §1.) |
| Değişen tek şey | `MAX_ITEM_LIST_LENGTH: 50` → `200`. Diğer her şey aynı: batch 2048, dropout 0.5/0.5, hidden 64, 2 katman/2 başlık, CE, lr 1e-3, P1 LOO full, aynı seed'ler. Konum gömme tablosu buna bağlı olarak 50×64'ten 200×64'e büyür (+9,600 parametre: 340,544 → ~350,144). Bu büyüme değişkenin kendisinin zorunlu sonucu. |
| Mekanizma (neden işlesin?) | ML-1M'de kullanıcı başına etkileşim sayısı medyan 96, ortalama 165.6, q75 208 (manifest). Valid konumunda kullanıcıların kabaca ~%70'inin geçmişi 50'den uzun (q25 = 44 ve medyandan kaba çıkarım, kesin sayı K3.5'te). L=50 bu kullanıcıların uzun dönem geçmişini kırpıyor. Öz-dikkat daha uzun bağlamdan uzun dönem tercih sinyali çıkarabilir. Orijinal SASRec ML-1M için 200 kullanıyor. RecBole varsayılanı (50) ile orijinal arasındaki bilinen protokol farklarından biri bu (çıpa §1). Hedeflenen hata: kırpılmış geçmiş yüzünden uzun geçmişli kullanıcılarda kaçan isabetler. Bu yüzden kazanç geçmişi >50 olan kullanıcılarda yoğunlaşmalı. |
| Kaynak | Klenitskiy & Vasilev 2023 (RecSys, DOI 10.1145/3604915.3610644) §4 ve T2: full, BCE, pmixer, NDCG@10 0.1135 (L=50) → 0.1341 (L=200), **+0.021 (%18)**. Kang & McAuley 2018 T5: uni100, 0.557 (n=50) → 0.587 (n=200), **+0.030 (%5.4)**; n=500'de 0.596 tavan. CE ile 50/200 doğrudan karşılaştırması **bulunamadı** (çıpa §5b). Dolaylı: RecBole CE L=200 dropout 0.2 → 0.1687 (Mamba4Rec T1), ama dropout da farklı olduğu için karışık. |
| Ana metrik + yön | `val_ndcg@10` (`max`), split: **validation** (P1 valid, 6,040 kullanıcı). Test'e bakılmaz. Eşleştirilmiş: aynı 6,040 kullanıcı ve aynı 3 seed. |
| Beklenen etki (yön + büyüklük) | **Yön: yukarı.** Δ_val = **+0.007 ile +0.026 arası**, merkez +0.015 (ebeveyn 0.1426'ya göre göreli **+%5 ile +%18**). Üst uç Klenitskiy'nin full ranking'deki göreli kazancı (+%18). Alt uç Kang'ın uni100'deki göreli kazancı (+%5.4). Alt uç aşağı çekildi, çünkü (i) CE tam katalog kaybı zaten güçlü (çıpa §5d: CE BCE'den ~%30 iyi, kolay kazancın bir kısmı tükenmiş olabilir), (ii) dropout 0.5 uzun bağlamın kullanımını sınırlayabilir. CE için doğrudan kaynak olmadığından bu bir varsayım. |
| Literatürde görülmemiş kadar iyi eşiği | Δ_val > **+0.035** → İNCELE (çıpa §5b: bildirilen en büyük +0.021'in ~1.7 katı). Mutlak val NDCG@10 > **0.20** → tavan ihlali, İNCELE (çıpa §5). Ters yönde Δ_val < **−0.005** → İNCELE. Literatürle çelişir; konum gömmesi, maske ya da padding kontrol edilir (çıpa §6-3). |
| Bütçe | **Süre modeli:** RecBole her öneki MAX_ITEM_LIST_LENGTH'e pad'ler, örnek sayısı aynı kalır (982,089 train hedefi). Örnek başına FLOP (d=64, inner 256, 2 katman): projeksiyonlar ∝ L, FFN ∝ L, dikkat ∝ L². L=50'de ≈ 2.8 M, L=200'de ≈ 15 M → **×5.4** (dikkat payı %11'den %34'e çıkar). Ampirik alt referans Kang T5: 101 → 341 s/epoch, **×3.4**. Beklenen T4 epoch süresi: 105 s × 3.4–5.4 = **6.0–9.5 dk/epoch** (henüz ölçülmedi; duman ve ön-uçuşta ölçülecek). Epoch sayısı varsayımı 50–70 (LOO baseline 53–66), merkez 60. **Tam:** 3 seed × 60 × ~7.7 dk ≈ **23 GPU-saat** (aralık 15–33). **Ön-uçuş (T4):** 2 seed × 3 epoch H03 + baseline_kisa ≈ 0.8–1.2 GPU-saat. **Duman:** yerel CPU 1 epoch (CPU'da ~25–40 dk tahmini) + baseline 1 epoch (~7 dk), GPU değil. **Toplam merkez ≈ 24 GPU-saat. Mevcut bütçeye sığmıyor** (aşağıda kural 4 ve SIRALAMA.md). **Bellek:** batch 2048 × 2 başlık × 200² dikkat matrisi katman başına ~0.66 GB (fp32). Geri yayılım için saklanan dikkat, FFN ve gizli aktivasyonlarla tahmin ~8–10 GB. T4'ün 15 GB'ına sığması beklenir, ama ölçülmedi. |
| Öldürme kuralı (kill) | (1) **Ana kural (betikle, leaderboard Δ ve n):** n = 3 eşleştirilmiş seed'de ortalama Δ_val ≤ **+0.003** → ÖLDÜR. 0.003, konu.md'deki pratik marj ve seed std'si 0.0012'nin ~2.5 katı. Bulgu "CE + dropout 0.5 altında uzunluk 50→200 etkisiz" olarak başarısız denemeler tablosuna yazılır. (2) T4'te batch 2048 ile OOM → DUR. Batch'i küçültmek ikinci bir değişken olur, yeni kart gerekir. (3) Duman: CPU epoch süresi oranı H03/baseline > **6.0** → İHLAL, teşhis (FLOP modeli ×5.4'ü aşan ek yük). (4) **Bütçe kapısı:** ön-uçuşta ölçülen T4 epoch süresi > **2.4 × baseline epoch süresi** (≈ 252 s) ise tam aşama **başlamaz**. Gerekçe: kalan bütçe ≈ 14.4 GPU-saat; 14.4 h / (3 seed × 66 epoch) = 262 s/epoch, epoch dışı yük için pay bırakılarak 2.4×. Kullanıcı kararı gerekir: (a) bütçeyi ~+10 GPU-saat uzatmak, (b) H03b'ye (L=100) geçmek, (c) H03'ü kapatmak. 1 ya da 2 seed ile koşmak seçenek değil (M5: YETERSİZ SEED). (5) Δ_val > +0.035, mutlak > 0.20 ya da Δ_val < −0.005 → İNCELE (TUT verilmez, M6). |
| Yan etkiler / izlenecek ikincil metrikler | Epoch süresi (s/epoch) ve toplam eğitim süresi. Tepe GPU belleği (`torch.cuda.max_memory_allocated`). Parametre sayısı. En iyi epoch ve toplam epoch. val HR@10 ve MRR@10. **Mekanizma testi:** valid konumundaki geçmiş uzunluğuna göre kırılım (≤50 ve >50; ayrıca >200). Kazanç >50 grubunda yoğunlaşmazsa "kırpma" mekanizması desteklenmez. K3.5 kullanıcı-skor betiğine bağlı. Aynı checkpoint'lerle uni100 val NDCG@10 (ucuz, ikincil). Kang T5'teki uni100 +0.030 ile doğrudan kıyas sağlar. Kullanıcı düzeyinde eşleştirilmiş bootstrap %95 GA (6,040 kullanıcı). |
| Ablasyon planı | TUT alırsa: (a) **H03b — L=100** (doz-yanıt; bütçe izin verirse), (b) geçmiş uzunluğu kırılımı (yukarıda), (c) dropout 0.5 → 0.2 etkileşimi ayrı kart adayı. Bu ayrı bir aile (A1); uzunlukla birleşimi ancak ikisi tek başına TUT alırsa açılır (M2). **Not:** TUT alsa bile protokol kartlarının (H01, H02 ve sonrası) ebeveyni RecBole varsayılanı `baseline` olarak kalmalı. Çalışmanın referans noktası varsayılan kurulum. L=200 ebeveyn yapılırsa her sonraki kart ~×4 pahalılaşır. |

## Uygulama notu (kısa)

`varyantlar/H03_len200/override.yaml`: `MAX_ITEM_LIST_LENGTH: 200`. Başka hiçbir anahtar değişmez,
`train_batch_size: 2048` açıkça sabitlenir. Rakip koduna dokunulmaz. `split_dogrula.py --protokol P1_LOO`
koşum öncesi çalıştırılır. Değişken bölmeyi etkilememeli, valid/test hedefleri aynı kalmalı. Döngü boyunca
test değerlendirmesi çağrılmaz, `metrics.json`'da yalnız `val_*` olur (M4). Koşucunun `metrics.json`'a
`epoch_sure_sn` (epoch başına ortalama) ve `tepe_bellek_mb` yazması gerekir. Bütçe kapısı (kural 4)
`epoch_sure_sn`'ye dayanır, çünkü toplam süre 3 epoch'ta veri kurulum yüküyle seyrelir. `enable_amp: False`
korunur. AMP ikinci bir değişken olurdu. Colab: seed başına klasör + resume. L=200'de seed başına 5–11
saat, yani tek Colab oturumunu aşabilir, resume zorunlu.

## beklenti.json girdisi (öneri → `kuyruk/h03-len200.beklenti.json`)

```json
{
  "_aciklama": "H03 — MAX_ITEM_LIST_LENGTH 50→200. Aşama 2'deki epoch_sure_sn kuralı bir BÜTÇE KAPISIDIR (hata değil): İHLAL → tam aşama başlamaz, kullanıcı kararı.",
  "metrik": "val_ndcg@10",
  "yon": "max",
  "asama": {
    "1": {
      "aciklama": "DUMAN — yerel CPU, seed 2020, 1 epoch; baseline 1 epoch aynı kuyrukta",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "min_kosum", "n": 2},
        {"tur": "aralik", "varyant": "baseline", "alt": 0.068, "ust": 0.073, "kaynak": "önceki çalışma SUREC-RAPORU §1: yerel CPU epoch 0 valid NDCG@10 = 0.0706 (iki paralel koşum birebir aynı)"},
        {"tur": "aralik", "varyant": "H03_len200", "alt": 0.035, "ust": 0.145, "kaynak": "türetilmiş: alt = baseline epoch0 0.0706 × 0.5; üst = tam eğitilmiş baseline valid 0.1426 + pay"},
        {"tur": "sure_orani", "referans": "baseline", "en_cok": 6.0}
      ]
    },
    "2": {
      "aciklama": "ÖN-UÇUŞ — Colab T4, seed 42 ve 1234, 3 epoch; baseline_kisa aynı ayarla. Süre ölçümü burada yapılır.",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "farkli_seedler_farkli"},
        {"tur": "kollar_farkli"},
        {"tur": "aralik", "varyant": "baseline_kisa", "alt": 0.09, "ust": 0.146, "kaynak": "önceki çalışma: epoch 1 valid 0.0995 (CPU); tam eğitim en iyi valid 0.1426±0.0012 (RAPOR §1), üst = ort + 3 std"},
        {"tur": "aralik", "varyant": "H03_len200", "alt": 0.05, "ust": 0.1776, "kaynak": "alt türetilmiş (kısa eğitim); üst = 0.1426 + 0.035 (literatur-cipa §5b İNCELE eşiği)"},
        {"tur": "tavan", "varyant": "H03_len200", "referans": "baseline_kisa", "en_cok": 0.035, "kaynak": "literatur-cipa §5b: uzunluk değişikliğinden >+0.035 (bildirilen en büyük +0.021'in ~1.7 katı) → İNCELE"},
        {"tur": "ikincil_aralik", "metrik": "epoch_sure_sn", "alt": 1, "ust": 252, "kaynak_not": "BÜTÇE KAPISI: 2.4 × baseline 105 s/epoch; kalan ~14.4 GPU-saat / (3 seed × 66 epoch)"},
        {"tur": "sure_orani", "referans": "baseline_kisa", "en_cok": 6.0}
      ]
    },
    "3": {
      "aciklama": "TAM — Colab T4, 3 seed {42,1234,2020}, erken durdurma P1 valid",
      "kurallar": [
        {"tur": "sonlu"},
        {"tur": "farkli_seedler_farkli"},
        {"tur": "min_kosum", "n": 3},
        {"tur": "aralik", "varyant": "H03_len200", "alt": 0.134, "ust": 0.1776, "kaynak": "alt: 0.1426 − 0.005 − 3×0.0012 (literatürle çelişki sınırı, kart kural 5); üst: 0.1426 + 0.035 (literatur-cipa §5b)"}
      ]
    }
  }
}
```

Not: `ikincil_aralik` kuralında `kaynak` alanı betikte okunmuyor. `kaynak_not` yalnız insan içindir.
`epoch_sure_sn` anahtarı koşucu tarafından yazılmazsa bu kural sessizce geçer. Bu yüzden K3 koşucusunda
bu anahtar zorunlu tutulmalı.

## Sonuç (koşumdan SONRA doldurulur — kart üstü değiştirilmez)

- Koşumlar: —
- Ölçülen: —
- Karar: (koşumdan sonra; öldürme kuralı 1 ve 5'e göre)
- Öğrenilen: —
