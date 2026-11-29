# SASRec · MovieLens-1M — Deney Sonuçları Özeti

Son güncelleme: 6 Ekim 2026, 23:30

## Kurulum

| | |
|---|---|
| Model | SASRec (RecBole 1.2.1 varsayılan hiperparametreleri) |
| Veri | MovieLens-1M (GroupLens'ten indirilip RecBole atomic biçimine dönüştürüldü) |
| Bölme | Zaman sırası (TO) + leave-one-out: her kullanıcının son etkileşimi test, sondan ikincisi validation |
| Değerlendirme | Full ranking (tüm filmler üzerinde sıralama), top-10 |
| Model seçimi | Validation NDCG@10; 10 epoch iyileşme yoksa erken durdurma (en fazla 300 epoch) |
| Donanım | Eğitim: Google Colab, Tesla T4 GPU, PyTorch 2.11.0+cu130. Sampled-100 değerlendirmesinin bir kısmı Mac CPU'da yapıldı (bkz. §2). |
| Tekrarlanabilirlik | Sabit seed, `reproducibility=True`, `torch.use_deterministic_algorithms(True)` |
| Seed'ler | 42, 1234, 2020 (her biri ayrı ayrı baştan eğitildi) |

**Kaynaklar:**
- Kod: `SASRec_ml1m_colab.ipynb` (çok seed'li son sürüm)
- Colab çıktıları:
  - `SASRec_ml1m_colab.ipynb - Colab.pdf`: seed'lerin tamamlandığı hesap
  - `ilkegitim.pdf`: tek seed'li ilk sürüm, seed 2020
  - `screenshots/`: 36 görsel
- Sampled-100 değerlendirmesi: `sonuclar/sampled100_degerlendirme.py`, `sonuclar/sampled100_3seed.json`
- Süreç ve gerekçeler: `sonuclar/SUREC-RAPORU.md`
- Sayısal sonuçlar: `sonuclar/sonuclar.json`

> **Not (6 Eki 22:52):** Ekran görüntüleri bir süre `screenshots/` klasöründe yoktu. Orijinalleri `~/Desktop/ss/` klasöründen tarihleri korunarak geri kopyalandı (36 görsel). Atıf yapılan görsellerin sayıları raporla karşılaştırıldı ve eşleşiyor.

## 1. Baseline: 3 seed, full ranking (test)

| Seed | NDCG@10 | Recall@10 | MRR@10 | Precision@10 |
|------|---------|-----------|--------|--------------|
| 42   | 0.1333  | 0.2508    | 0.0973 | 0.0251 |
| 1234 | 0.1368  | 0.2540    | 0.1011 | 0.0254 |
| 2020 | 0.1329  | 0.2485    | 0.0976 | 0.0249 |
| **Ort. ± std** | **0.1343 ± 0.0021** | **0.2511 ± 0.0028** | **0.0987 ± 0.0021** | **0.0251 ± 0.0003** |

Standart sapma örneklem standart sapmasıdır (`ddof=1`, n=3). Üç seed az olduğu için std tahmini kabadır.

Validation (en iyi epoch) ortalamaları: NDCG@10 0.1426 ± 0.0012, Recall@10 0.2717 ± 0.0003, MRR@10 0.1035 ± 0.0015.

Recall@10 ile Hit@10 bu protokolde aynıdır, çünkü her kullanıcının tek bir test etkileşimi vardır.

Eğitim uzunlukları (checkpoint'teki `epoch` kaydından):

| Seed | Toplam epoch | En iyi epoch (0'dan sayılarak) |
|---|---|---|
| 42 | 53 | 41 |
| 1234 | 61 | 49 |
| 2020 | 66 | 54 |

## 2. Değerlendirme protokolü karşılaştırması (aynı checkpoint'ler, yeniden eğitim yok)

### 2.1 Sampled-100: 3 seed

Her seed'in en iyi modeli, doğru film ve rastgele seçilen 100 negatif film arasında sıralandı (`uni100`). Veri bölmesi (TO + LOO) full ranking ile aynı.

| Seed | Valid NDCG@10 | Test NDCG@10 | Test Recall@10 | Test MRR@10 | Test Precision@10 | Nerede hesaplandı |
|---|---|---|---|---|---|---|
| 42 | 0.6088 | 0.5756 | 0.7829 | 0.5099 | 0.0783 | Colab T4 (`20.55.33`) ve Mac CPU, ikisi aynı |
| 1234 | 0.6111 | 0.5791 | 0.7853 | 0.5137 | 0.0785 | Mac CPU (6 Eki) |
| 2020 | 0.6117 | 0.5793 | 0.7858 | 0.5137 | 0.0786 | Colab T4 (`ilkegitim.pdf`, `01.36.16`) ve Mac CPU, ikisi aynı |
| **Ort. ± std** | **0.6105 ± 0.0015** | **0.5780 ± 0.0021** | **0.7847 ± 0.0016** | **0.5124 ± 0.0022** | **0.0785 ± 0.0002** | |

**Mac sonucunun doğrulanması:** Seed 1234'ün sampled-100 değerlendirmesi Colab'da hiç yapılmamıştı. Mac'te, notebook Bölüm 8 ile aynı ayarlarla hesaplandı (`sampled100_degerlendirme.py`). Aynı betik seed 42 ve 2020 için de çalıştırıldı ve Colab sonuçlarını beş metrikte birebir üretti. Bu yüzden seed 1234 sonucu Colab'da hesaplanmış olsaydı da aynı çıkacaktı. Kullanılan checkpoint'ler: Drive zip'indeki `seed_<seed>/SASRec-best.pth`.

### 2.2 Üç protokol yan yana (test NDCG@10)

| Protokol | Seed 42 | Seed 1234 | Seed 2020 | Ort. ± std |
|---|---|---|---|---|
| LOO · full ranking | 0.1333 | 0.1368 | 0.1329 | 0.1343 ± 0.0021 |
| LOO · sampled-100 | 0.5756 | 0.5791 | 0.5793 | 0.5780 ± 0.0021 |
| Zaman kesiti (%80/%10/%10) · full ranking, **sızıntılı** | 0.0950 | — | 0.0955 | (n=2, geçersiz) |

Zaman kesiti kaynakları: seed 42 `screenshots/…20.55.40.png` (Recall@10 0.1836, MRR@10 0.0682, Precision@10 0.0184), seed 2020 `screenshots/…2026-10-04 at 23.25.23.png` (Recall@10 0.1828, MRR@10 0.0691, Precision@10 0.0183). Her ikisinde de test etkileşimi 99.416 ve eğitimde görülme oranı %97.6.

## Bulgular

1. **Seed'ler arası değişkenlik küçük.** Full ranking test NDCG@10 0.1329 ile 0.1368 arasında, std (0.0021) ortalamanın yaklaşık %1.6'sı. Sampled-100'de de std aynı büyüklükte (0.0021).
2. **Sampled-100, full ranking'i 3 seed ortalamasında 4.3 kat yüksek gösteriyor** (NDCG@10: 0.5780 / 0.1343). Doğru film yalnızca 100 rastgele negatifle sıralandığında görev çok kolaylaşıyor. Sampled metrikler modellerin sıralamasını da her zaman korumaz (Krichene & Rendle, 2020). Bu yüzden sonuçlar raporlanırken protokol açıkça belirtilmelidir.
3. **Seed sıralaması protokolle küçük ölçüde değişiyor.** Full ranking'de en iyi seed 1234 (0.1368). Sampled-100'de en iyi seed 2020 (0.5793), 1234 çok yakın (0.5791). Farklar std mertebesinde olduğu için bu bir bulgu değil. "Protokol model sıralamasını değiştirir mi?" sorusu farklı modellerle sınanmalı (checklist H4).
4. **Zaman kesiti sonucu genelleme ölçmüyor.** Model, leave-one-out bölmesinin eğitim kümesiyle eğitildi. Zaman kesiti test kümesindeki 99.416 kullanıcı-film çiftinin **%97.6'sı** bu eğitim kümesinde yer alıyor. Bu oran yalnızca veri bölmelerine bağlıdır, modelden bağımsızdır: iki seed'de ve yerel çalıştırmada aynı değer çıktı. Geçerli bir zaman kesiti sonucu için model, zaman kesitinin eğitim kümesiyle yeniden eğitilmelidir.

## Tekrarlanabilirlik

**Doğrulanan:**
- Aynı seed ile ayrı süreçlerde yapılan 1 epoch'luk yerel (CPU) çalıştırmalar birebir aynı sonucu verdi (seed 42: test NDCG@10 0.0695; seed 1234: 0.0693).
- Checkpoint'ten devam ettirilen eğitim, kesintisiz eğitimle aynı sonucu verdi.
- Colab'da (GPU) eğitilen checkpoint'ler Mac'te (CPU) yeniden değerlendirildiğinde metrikler birebir aynı çıktı. Bu, full ranking için seed 42 ve 1234'te, sampled-100 için seed 42 ve 2020'de doğrulandı.
- **Seed 2020 Colab T4'te üç kez baştan eğitildi ve üçü aynı sonucu verdi.** Full ranking valid NDCG@10 0.1420, Recall@10 0.2717, MRR@10 0.1026; test NDCG@10 0.1329, Recall@10 0.2485, MRR@10 0.0976, Precision@10 0.0249. Üç eğitim:
  1. 4 Ekim gece, checkpoint/resume özelliği yokken (`screenshots/…2026-10-04 at 01.26.53.png`)
  2. 4 Ekim akşamı, oturum koptuktan sonra resume ile tamamlandı (`…21.16.34.png` → `…23.23.29.png`; `ilkegitim.pdf`)
  3. 6 Ekim, çok seed'li notebook sürümüyle (`SASRec_ml1m_colab.ipynb - Colab.pdf`)

  Bu, aynı GPU sınıfında (T4) ve aynı yazılım sürümlerinde uçtan uca tekrarlanabilirliği gösteriyor. Bu tekrarlanabilirlik kesintili eğitimi ve farklı notebook sürümlerini de kapsıyor. Farklı GPU modellerinde bit düzeyinde aynılık beklenmemelidir.

**Henüz doğrulanmayan / açık:**
- Seed 2020 eğitimlerinin `SASRec-best.pth` dosyalarının bit düzeyinde aynı olduğu. İlk hesabın checkpoint'i elde yok.
- **Seed 1234'ün kayda geçmemiş ikinci bir eğitimi var.** Bir eğitim GPU kotası bitince kısmen CPU'da koştu (`…2026-10-06 at 00.07.10.png`: epoch 47–48, epoch başına ~1 saat 18 dk; `00.08.12`: GPU yok) ve en az 72 epoch sürdü (`00.57.05`: son epoch indeksi 71). Raporlanan seed 1234 ise 61 epoch'ta bitti (checkpoint: `epoch=60`). Uzun eğitimin sonucu hiçbir yerde kayıtlı değil. CPU ve GPU arasında geçiş eğitimi farklılaştırmış olabilir. Bu bir varsayım, kanıt yok.
- **Son seed 42 modelinin hangi eğitimden geldiği belirsiz.** 3. hesapta 6 Ekim 14:03'te sıfırdan bir eğitim başladı (`14.03.16`, epoch 0–3). Eski `seed_42` klasörü kopyalanamadı (`14.07.00`: `FileExistsError`). Ardından seed 42, epoch 4'ten devam etti (`14.09.18`). Bu durumda son seed 42 modeli 3. hesapta yeniden eğitilmiş olabilir. Sonucu (53 epoch, valid NDCG@10 0.1419) 5 Ekim'deki 2. hesap eğitimiyle aynı. Böyleyse bu da bir tekrarlanabilirlik kanıtıdır, ama dosyanın kökeni kesinleştirilemedi.
