# H04_betimsel: KIRMIZI kart, betimsel, iddia yok

**Etiket:** H04 kartı KIRMIZI kapandı (replikasyon kapısı üst uç; kullanıcı kararı KK-6, 2026-10-15). Bu klasör
GRU4Rec için protokol merdivenini **yalnız betimsel Ek** olarak hesaplar. **SINIF YOK. Karar kuralı (B-a, B-b, B-c, tam
ayrışma, τ eşikleri) uygulanmaz. Model sıralaması iddiası kurulmaz.** Ön-kayıt gerekmedi (kullanıcı kararı).

**Ebeveynden farkı (tek cümle):** Varyant değil. `H04_gru4rec_tam_s*` ve `baseline_L50_tam_s*` checkpoint'leri, mevcut
değerlendirme yollarıyla **valid**'de yeniden puanlanır. Eğitim yok, test yok, yerel CPU.

## Yöntem (hepsi mevcut yolların yeniden kullanımı; o betiklerin hiçbiri değiştirilmedi)
| basamak | yol | kimlik denetimi (koşum içinde, tutmazsa rc=9) |
|---|---|---|
| full | `H04_teshis/cikti/puan_<run>.csv` `sira_cpu` yeniden kullanılır | aynı checkpoint'ten tam skorlar `revizyon_kontrol.full_skorlar` (R12 yolu) ile yeniden hesaplanır, 6,040 kullanıcıda sıra birebir |
| maskeli | aynı csv, `sira_maskeli` (K3.5: train öğeleri aday dışı, hedef maskelenmez) | yeniden hesaplanan maskeli sıra birebir; maskeli ≤ full her kullanıcıda |
| pop100, uni100 | SINIR A1 hızlı skor yolu (`sinir_kontrol.a1_gecis`), ana negatif seed = model seed'i (`init_seed(s)`) | hızlı yol = RecBole `_neg_sample_batch_eval`, ilk 400 kullanıcıda birebir (iki kol); L50 = `runs/baseline_L50_{prot}_s*/preds_valid.csv` birebir + 4 hane; **K9**: GRU4Rec ve L50 negatif sha256'sı aynı, `SINIR_A1_hucre.csv` L50 ana çekilişiyle aynı |
| Kang | R12 yolu (Kang & McAuley `evaluate_valid`: 100 tekdüze negatif, geçmiş dışlanır, hedef dışlanmaz, tekrar sayılır; `RandomState(s_n)`), 5 çekiliş {s,101,202,303,404} ortalaması + analitik Binom beklentisi | aynı döngü ebeveyn checkpoint'inde `runs/HAKEM_R12_s*` kullanıcı sıralarını 5 çekilişte birebir üretir; Kang negatifleri üç kolda aynı |

- `HAKEM_ortak/ortak.py`, `HAKEM_ortak/revizyon_kontrol.py`, `SINIR_ortak/sinir_kontrol.py` DEĞİŞTİRİLMEDEN içe aktarılır.
  Çalışma anında yalnız: izin listesine `GRU4Rec` sınıfı, `KOL["G"]` (mühür `sonuclar/muhurlu/H04_MUHUR.json`). `ortak.kur`
  SASRec'e sabit olduğu için `kur_model` onun model-parametreli kopyasıdır (aynı denetimler: mühür, kısıtlı unpickler,
  ckpt config farkı yalnız `eval_args`/`*_neg_sample_args`, `enable_amp False`, test yükleyicisi oluşturulduğu anda silinir).
- Çıktılar: oranlar R = basamak/full (seed başına), iki modelin farkı G − S her basamakta (seed başına, nominal seed eşlemesi)
  ve kullanıcı düzeyi GA (kullanıcı başına NDCG 3 seed üzerinden ortalanır, eşli yüzdelik bootstrap, B=10,000, rng 20261014;
  seed varyansı hariç). Sağlama (karar değil): maskeli ≤ full, pop100 < uni100, Kang > uni100.

## Nasıl koşulur (DWS kökünden; her seed yerel CPU ~75 s)
```bash
V=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
for s in 42 1234 2020; do
  $V scripts/kosum.py --kok "$PWD" --run-id H04_betimsel_s$s --varyant H04_betimsel --seed $s \
    --kaynak-turu yeniden_degerlendirme --hipotez H04 --ebeveyn H04_gru4rec_tam_s$s --kuyruk h04-betimsel-yerel \
    --asama 3 --zaman-siniri-dk 10 --etiket 'H04 betimsel (KIRMIZI kart, KK-6): ...' \
    -- $V varyantlar/H04_betimsel/betimsel.py kos --seed $s --out '{RUN_DIR}/metrics.json'
done
$V varyantlar/H04_betimsel/betimsel.py birlestir   # → sonuclar/H04_betimsel.json, sonuclar/H04_betimsel.csv
```
`metrics.json` anahtarları `betimsel_` önekli (val_/test_ yok): leaderboard satırına girmez.
