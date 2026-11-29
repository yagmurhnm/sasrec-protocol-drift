# Faz 1.5 G1 + G2: önceden yazılmış beklentiler ve seçim ölçütü

*2026-10-12T23:37+03:00 · deney-gelistirici · G1 ve G2 koşulmadan ÖNCE yazıldı. Bu dosya sonuç görüldükten sonra
değiştirilmez. Sonradan eklenen her not "SONRADAN" etiketiyle ayrı bir bölüme yazılır.*

Kapsam: kullanıcı 2026-10-12'de yalnız G1 ve G2'yi onayladı (G9a/G9b reddedildi). Yeniden eğitim yok. Yalnız mühürlü
checkpoint'lerle CPU'da valid çıkarımı yapılır. Test çağrılmaz.

## G1: L50/L200 (A100) checkpoint'leri için valid pop100

Yol: `varyantlar/H03_ortak/uni100_degerlendir.py` köprüsü değiştirilmeden kullanılır ve `--override
varyantlar/H01_pop100/override.yaml` ile çağrılır. Bu override H01 pop100'ün kullandığı dosyanın aynısıdır (RecBole 1.2.1
`RepeatableSampler`; popülerlik tüm veriden sayılır, yalnız hedef dışlanır, örnekleme yerine koyarak yapılır; bkz.
`varyantlar/H01_pop100/NOT.md`).

### Ölçekleme

1. **Duman / sınama:** ebeveyn `baseline_ithal_s42` (rakip/checkpoints/seed_42, MUHUR.json) aynı köprü ve pop100 override'ı
   ile değerlendirilir. Çıktı scratch dizinine yazılır, `runs/`'a yazılmaz.
2. **Ön-uçuş:** s42, iki kol (`baseline_L50_pop100_s42`, `H03_len200_pop100_s42`). Değerlendirme deterministik olduğu için
   bu run'lar aynı zamanda nihai s42 sonuçlarıdır.
3. **Tam:** s1234 ve s2020, iki kol. Kalan 4 run.

### P: mekanik denetimler

- P1 (sınama, kapı): ebeveyn s42 pop100 sonucu `runs/h01a3_pop100_s42` ile uyuşmalı. NDCG@10 0.4799, HR@10 0.7081,
  MRR@10 0.4080 birebir aynı çıkmalı. Kullanıcı başına `sira_0` 6040/6040 kullanıcıda eşit olmalı. `ort_aday_sayisi`
  97.177 olmalı. Bu sağlanmazsa G1 koşulmaz.
- P2: her run rc=0 bitmeli, `.done` ve `metrics.json` yazılmalı, `val_*` anahtarları bulunmalı.
- P3: kullanıcı bazında yeniden hesap RecBole değeriyle uyuşmalı (\|fark\| ≤ 1e-4). Köprü bunu rc=7 ile zaten zorlar.
- P4: aynı seed'de L50 ve L200 `negatif_sha256` değerleri eşit olmalı (negatifler sabit). Farklı seed'lerde farklı olmalı.
- P5: `n_valid` = 6040, `uzunluk_tutarsiz` = 0, `ort_aday_sayisi` 96–98 aralığında olmalı (H01 pop100: 97.1–97.2).
- P6: config farkı (yol ve cihaz hariç) yalnız `eval_args`, `valid_neg_sample_args` ve `test_neg_sample_args`
  anahtarlarında olabilir (köprü rc=6 ile zorlar).

### E: bilimsel beklenti (sonuca bakılmadan)

Bu ölçüm bir yöntem iddiasını sınamıyor. H03 full protokolde "öldürüldü" kararını aldı ve bu karar pop100 sonucuyla
değişmez. G1, Tablo 2 ve Şekil 1'deki "kol × protokol" ızgarasının boş hücresini doldurur. Beklentiler bu yüzden
aralık beklentisidir.

- E1: L50 pop100 NDCG@10 seed ortalaması ebeveyn pop100 ortalamasına (0.4832) yakın olmalı: [0.465, 0.500]. Gerekçe:
  L50 ile ebeveyn arasındaki fark full protokolde −0.0032, uni100'de −0.0032. İki model aynı mimariye ve aynı L'ye sahip,
  yalnız donanımları farklı (A100 ve T4).
- E2: L200−L50 pop100 NDCG@10 seed ortalaması farkı [−0.010, +0.005] aralığında olmalı. Gerekçe: aynı checkpoint
  çiftinde full Δ = −0.0041, uni100 Δ = +0.0005. Popülerlikle örneklenen negatifler uniform negatiflerden zordur, bu yüzden
  pop100'ün bu iki değerin arasında ya da yakınında kalması beklenir. Yön için ön-kayıtlı bir hipotez yok.
- E3: protokol sırası korunmalı. Her kolda ve her seed'de full < pop100 < uni100 olmalı (H01: 0.142 < 0.48 < 0.61).
- E4: HR@10 ≥ NDCG@10 ≥ MRR@10 olmalı (tanım gereği).

E1/E2 tutmazsa: önce köprü ve override doğrulanır (a). Ardından beklentinin dayanağı yeniden kontrol edilir (b). Bunlar
temizse sonuç bulgu olarak raporlanır (c). Sayı düzeltilmez.

### Analiz (önceden sabitlendi)

H03_ikincil.json `kullanici_esli_full` yöntemiyle aynıdır. Her kolda kullanıcı başına NDCG@10, HR@10 ve RR@10 değerlerinin
3 seed ortalaması alınır. Fark L200 − L50 olarak hesaplanır. %95 GA için kullanıcılar üzerinde yüzdelik bootstrap kullanılır
(B = 10000, `np.random.default_rng(20261012)`). Seed varyansı bu GA'ya girmez. Kırılım: tüm kullanıcılar ile geçmiş kovaları
(≤50, 51–200, >200). Ayrıca seed bazında eşli farklar verilir.

## G2: nitel panel. Kullanıcı seçim ölçütü (sonuca bakılmadan)

Model: ebeveyn `baseline_ithal_s42` (rakip/checkpoints/seed_42/SASRec-best.pth, MUHUR.json sha256 kontrolüyle).
Split: valid. Maske, kullanıcının train öğeleridir. Skor yolu ve geçmiş kuralı `maskeli_yeniden_puanla.py` ile aynıdır.
Tanımlar:

- `r_u` = maskesiz sıra (0 tabanlı), `m_u` = maskeli sıra.
- `d_u = r_u − m_u` = hedeften yüksek skorlu geçmiş öğesi sayısı (`gecmis_ustte`).
- `g_u` = maskesiz top-10'daki geçmiş öğesi sayısı.

Panel 4 kullanıcıdan oluşur. Seçim sırası ve kategoriler sabittir. RNG `np.random.default_rng(20261012)`. Seçimler
aşağıdaki sırayla yapılır ve her seçim, aday kümesi user_id'ye göre sıralandıktan sonra `rng.choice` ile yapılır.

1. **T1, T2: tipik (2 kullanıcı).** Aday kümesi `d_u == medyan(d)` ve `g_u == medyan(g)` koşullarını birlikte sağlayan
   kullanıcılardır. Medyan tam sayı değilse en yakın tam sayıya aşağı yuvarlanır. Bu küme 2'den küçükse koşul
   `|d_u − medyan(d)| ≤ 1` olarak genişletilir. Gerekçe: §A2 "saman adam yasak". Maskelemenin tipik etkisi kendi
   medyanındaki kullanıcıda gösterilir, en çarpıcı kullanıcıda gösterilmez.
2. **K: maske hedefi top-10'a sokuyor (1 kullanıcı).** Aday kümesi `r_u ≥ 10` ve `m_u < 10` olan kullanıcılardır. Bu,
   HR@10'daki maskeli artışı oluşturan kümedir. Bu kümeden en uç örnek değil, rastgele 1 kullanıcı seçilir. Kümenin
   büyüklüğü raporlanır.
3. **D: sıra değişmiyor (1 kullanıcı).** Aday kümesi `d_u == 0` olan kullanıcılardır: hedefin üstünde hiçbir geçmiş öğesi
   yok. Bu kontrol kullanıcısı maskelemenin her kullanıcının sırasını değiştirmediğini gösterir. `g_u > 0` olabilir; bu
   durumda liste hedefin altında değişir. Kümenin büyüklüğü raporlanır.

Seçilen kullanıcılar arasında tekrar olmaz: önceki seçimler sonraki aday kümelerinden çıkarılır.

Çıktı, kullanıcı başına maskesiz ve maskeli top-10 listeleridir. Her satırda öğe id'si, film adı ve yılı
(`data/ml-1m/ml-1m.item`), skor, öğenin geçmişte olup olmadığı ve hedef olup olmadığı yer alır. Ayrıca hedefin iki
protokoldeki sırası verilir.

Mekanik denetimler:
- (i) Yeniden hesaplanan `r_u`, `m_u`, `d_u` ve `g_u` değerleri `cikti/maskeli_baseline_ithal_s42.csv` ile 6040/6040
  kullanıcıda aynı olmalı.
- (ii) Maskesiz top-10, `runs/baseline_ithal_s42/preds_valid.csv` dosyasındaki `top10_item_id` ile aynı olmalı.
  Kayan nokta eşitliği nedeniyle küçük sapmalar sayılır ve raporlanır.
- (iii) Maskeli listede hiçbir geçmiş öğesi bulunmamalı.
