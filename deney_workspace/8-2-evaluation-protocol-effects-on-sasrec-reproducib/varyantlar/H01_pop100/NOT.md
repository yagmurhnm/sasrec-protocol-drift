# H01 pop100 — uygulama önkoşulu (kart §pop100): RecBole 1.2.1 popülerlik örnekleyicisi

*2026-10-09 · deney-yurutucu · pop100 koşumundan ÖNCE yazıldı (kod okuma + veri yüklemeli yoklama, model değerlendirmesi yok).*
Kod: `.venv/lib/python3.9/site-packages/recbole/` (recbole 1.2.1, değiştirilmedi).

## 1. Hangi örnekleyici
- Sıralı modelde `repeatable=True` zorunlu (`config/configurator.py` s. 380–384) → `data/utils.py::_create_sampler`
  `RepeatableSampler(phases, dataset, distribution, alpha)` kurar (s. 324–329). `train_neg_sample_args: None`
  olduğu için taban örnekleyici yok; valid/test örnekleyicisi doğrudan bu. `alpha` = 1.0 (varsayılan).
- `pop100` → `valid_neg_sample_args = {distribution: popularity, sample_num: 100}` (yoklamada doğrulandı).

## 2. Popülerlik hangi kümeden sayılıyor → TÜM VERİ (bölme öncesi), train değil
- `create_samplers(config, dataset, built_datasets)`'e giden `dataset`, `dataset.build()` öncesi tam veri kümesi
  (`data/utils.py` s. 166). `RepeatableSampler._get_candidates_list` = `self.dataset.inter_feat[item_id]`
  (`sampler/sampler.py` s. 399–400); `_build_alias_table` bu listeden `Counter` ile frekans çıkarır (s. 71–97).
- Yoklama (seed 42 config'i, pop100): aday listesi **994,169 satır** = 1,000,209 − 6,040. SequentialDataset'in
  satırı (önek → hedef) olduğundan her kullanıcının ilk etkileşimi hedef olarak sayılmaz. Liste train hedeflerinin
  yanında **valid ve test hedeflerini de içerir**. Farklı öğe sayısı **3,702** (3,706 öğeden 4'ü hiçbir zaman
  hedef olmadığı için pop100'de hiç negatif olamaz).
- Değerlendirme: model ağırlıklarına bilgi akmadığı için bu bir **sızıntı değildir**, yalnız negatif dağılımını
  belirler (kart: "yazılır"). Etkisi: popülerlik, valid/test hedefleri de sayılarak hesaplanıyor (fark ihmal
  edilebilir mertebede: 994,169 satırın 12,080'i valid+test).

## 3. Kullanıcı geçmişi negatiflerden dışlanıyor mu → HAYIR
- `RepeatableSampler.get_used_ids` her kullanıcı için boş küme döndürür (s. 402–408);
  `sample_by_user_ids` satır başına `used_ids = {hedef öğe}` kurar (s. 425–427). Yani **yalnız hedef öğe**
  dışlanır, kullanıcının izlediği filmler negatif olarak çekilebilir. Aynı kural uni100 için de geçerli.
- Örnekleme yerine koyarak yapılır (`_pop_sampling` / `_uni_sampling`): aynı negatif birden çok kez çekilebilir.
  `Trainer._neg_sample_batch_eval` skorları `scores[row_idx, col_idx]` matrisine yazdığı için tekrarlar tek aday
  sayılır. Etkin aday sayısı ≤ 101 olur (koşumda `ort_aday_sayisi` ve `neg_tekrar_oran` olarak ölçülür).
- Negatifler değerlendirme sırasında (`collate_fn` → `_neg_sampling`) numpy global RNG'den çekilir.
  `init_seed` + sabit çağrı sırası sayesinde tekrarlanabilir.
- Uniform: `np.random.randint(1, item_num)`, yani padding 0 hariç 3,706 öğenin tümü.

## 4. Sonuç (karta göre)
Kartın pop100 tanımı = RecBole 1.2.1'in `pop100` modu, olduğu gibi kullanılır. Kodun davranışı ayrıca
raporlanır: popülerlik tüm veriden (önek→hedef satırları) sayılır, geçmiş dışlanmaz, hedef dışlanır,
örnekleme yerine koyarak yapılır. Literatürdeki pop100 tanımları (Dallmann 2021, Petrov & Macdonald 2022)
geçmişi dışlıyor olabilir. Bu fark makalede protokol farkı olarak yazılmalı (çıpa §6-7 "doğrulanmadı" →
RecBole tarafı burada doğrulandı, kaynak makalelerin tarafı doğrulanmadı).
