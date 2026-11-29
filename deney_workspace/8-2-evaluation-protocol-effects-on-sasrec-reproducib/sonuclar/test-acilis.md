# K5 test kilidi: tek açılış kaydı

*deney-yurutucu (K5 modu) · açılış 2026-10-12T22:53:04, son damga 2026-10-13T00:23:13 (yerel saat) · yerel CPU (M3 Pro, arm64), yeniden eğitim yok*

## 1. Tek açılış beyanı
- Test kümesi bu çalışma alanında **bir kez** açıldı. Bu açılışta 36 koşum vardı (3 kol × 4 protokol × 3 seed), hepsi tek sürücüyle sırayla koştu (`varyantlar/K5_test/kos.sh`, günlük `varyantlar/K5_test/kos.log`). Hiçbir test koşumu yeniden koşulmadı. Test sonucuna bakıldıktan sonra hiçbir hiperparametre, protokol, checkpoint ya da kol seçimi değişmedi; arama yapılmadı.
- Açılıştan önce köprü bir duman ile sınandı (`--duman-yalniz-valid`). Dumanda yalnız valid değerlendirildi, test çağrılmadı. Duman 5 birleşimde önceki valid değerlerini birebir verdi. Çıktıları scratch'e yazıldı, `runs/`'a yazılmadı.
- Test sonuçları ne olursa olsun bu dosyaya ve `leaderboard-test.{md,csv}`'ye yazıldı (dongu-pipeline K5 madde 2).
- **Önceden bilinen test değerleri (beyan):** ebeveyn kolunun (`baseline_ithal`) test full ve test uni100 NDCG@10 değerleri bu çalışma alanından önceki çalışmada görülmüştü: `runs/baseline_ithal_s*/test_kilitli.json` ve `sonuclar/muhurlu/kaynak/onceki_sampled100_3seed.json`, önceki RAPOR 0.1343±0.0021 / 0.5780±0.0021. Bu açılış altı seed değerinin altısını da 4 ondalıkta birebir yeniden üretti (`leaderboard-test.md` §6). L50 ve L200 kolları ile ebeveynin maskeli ve pop100 testleri ilk kez görüldü.

## 2. Koşumlar ve checkpoint'ler
Run adı `<kol>-test_<protokol>_s<seed>`, varyant `<kol>_<protokol>-test`, hipotez `K5`, kuyruk etiketi `k5-test`, ebeveyn kolun valid koşumu. `kosum.py durum` sonucu: 36/36 `BİTTİ rc=0 metrics=var`. Her koşumun açılmadan önce mühürle sha256 eşleşmesi doğrulandı (uyuşmazlıkta rc=3 olurdu). Yükleme kısıtlı unpickler ile yapıldı (izin listesi H03 köprüsüyle aynı). Config farkı yalnız `eval_args`'ta (her koşumda `config_farki_yol_cihaz_haric = []`, `test_tani.json`).

| Kol | Seed | Checkpoint | sha256 (mühürle eşleşti) | config kaynağı sha256 (SASRec-last.pth) | Mühür | en iyi epoch |
|---|---|---|---|---|---|---|
| baseline_ithal | 42 | `rakip/checkpoints/seed_42/SASRec-best.pth` | `0e51d004e9a56ba255874613a6b59a4ba69875706a0d9ba3368d7bd3116cfae0` | `6588ed3b016992bd5fbbdf4fce9df5094f6aa956f1abd2f6a0c5ebbfea0412c5` | `sonuclar/muhurlu/MUHUR.json` | 41 |
| baseline_ithal | 1234 | `rakip/checkpoints/seed_1234/SASRec-best.pth` | `2a973105d36641d54374d78542559abd5d5bf2f8438c06bf10bd029d090f5e82` | `43a9c73511ec020d0c41e1bc9bc47ca45dcaf40d444f1ef57b517bbe92af26f3` | `sonuclar/muhurlu/MUHUR.json` | 49 |
| baseline_ithal | 2020 | `rakip/checkpoints/seed_2020/SASRec-best.pth` | `63c054fc5bd735f42b53f9261604d5ba96718cbc5f2951fa5d1c3fa737cb9809` | `075a56ffaf0a9d248510bcd4a70af5525a8c1f23cde584281613c1765c1b7872` | `sonuclar/muhurlu/MUHUR.json` | 54 |
| baseline_L50 | 42 | `ckpt/baseline_L50_tam_s42/SASRec-best.pth` | `c7b936e4ef3041ef4c54a06033860d6016090e20732c736e5a1c8a15b0e3419e` | — (`runs/…/h03_ayrinti.json`) | `sonuclar/muhurlu/H03_MUHUR.json` | 55 |
| baseline_L50 | 1234 | `ckpt/baseline_L50_tam_s1234/SASRec-best.pth` | `e8ce6aacf791c9573276843f1fa881e5dca2ace25f51329bd612a23f66e77160` | — | `sonuclar/muhurlu/H03_MUHUR.json` | 39 |
| baseline_L50 | 2020 | `ckpt/baseline_L50_tam_s2020/SASRec-best.pth` | `ff6ef90924d710cc85aad6308bd1df89d6b4d8f0f88b3f50195adc95e440501f` | — | `sonuclar/muhurlu/H03_MUHUR.json` | 22 |
| H03_len200 | 42 | `ckpt/H03_len200_tam_s42/SASRec-best.pth` | `351bb33550c87f7fd5caed1ab8f0a095f9f000611b02dfc1ade39b81d15b72d6` | — | `sonuclar/muhurlu/H03_MUHUR.json` | 49 |
| H03_len200 | 1234 | `ckpt/H03_len200_tam_s1234/SASRec-best.pth` | `7ffc54f329506ad1b1037d55f4a263898834d8a05926178647ae194da260fff2` | — | `sonuclar/muhurlu/H03_MUHUR.json` | 38 |
| H03_len200 | 2020 | `ckpt/H03_len200_tam_s2020/SASRec-best.pth` | `9802c399c22c347f23d95bdf7cb204a6f76f45b1eaa8458927e3e52a75795cfa` | — | `sonuclar/muhurlu/H03_MUHUR.json` | 47 |

**H02_P2 bu açılışta test edilmedi.** Tam aşama checkpoint'leri yerelde yok (`ckpt/`'ta H02 yok, yalnız duman checkpoint'i var). Açılış talimatı verildiğinde kart n=2'ydi (s1234 tamamlanmamıştı). O sırada orkestrasyon günlüğüne "H02 KAPANDI (v2 içe aktarım, n=3)" satırı eklendi, ama bu açılışın kapsamı değişmedi. H02 testi checkpoint'ler yerele gelince **ayrı bir açılış** olarak yapılacak ve makalede beyan edilecek. Seed'ler aynı kalacak, protokoller bu dosyadaki dördü olacak.

## 3. Protokol tanımları
Köprü `varyantlar/K5_test/test_degerlendir.py`. Sıra önceki çalışma ve H01/H03 köprüleriyle aynı: PYTHONHASHSEED=0 → Config → init_seed → create_dataset → data_preparation → model → Trainer → evaluate(valid) → evaluate(test).
- **full:** RecBole 1.2.1 sıralı full ranking, maskesiz (`history_index=None`). Valid'deki full ile aynı yoldur.
- **maskeli (geçmiş-maskeli full):** skorlar full ile aynıdır. Testte kullanıcının **test hedefinden önceki tüm etkileşimlerinin öğeleri (train öğeleri ve valid öğesi)** aday kümesinden çıkarılır. Geçmiş girdi penceresine (L) kırpılmaz. Hedef öğe maskelenmez (9 koşumun hepsinde `hedef_gecmiste_n = 0`). Padding zaten −inf. Geçmiş ham `ml-1m.inter`'den P1 bağ kuralıyla kurulur (kullanıcı içinde float32 timestamp'e göre kararlı sıralama, eşitlikte dosya sırası). Her kullanıcıda doğrulandı: son öğe = RecBole test hedefi, sondan ikinci öğe = valid hedefi, RecBole girdi dizisi = geçmişin son min(n, L) öğesi (36 koşumda uyuşmazlık 0). Valid kontrolünde maske train öğeleridir (K3.5 `maskeli_yeniden_puanla.py` tanımı). Kullanıcı başına maskeli valid sırası K3.5 CSV'leriyle 9/9 koşumda 0 farkla aynı.
- **pop100 / uni100:** RecBole `pop100` ve `uni100` (override `varyantlar/H01_pop100`, `varyantlar/H01_uni100`). 100 negatif, yerine koyarak çekilir. Yalnız hedef dışlanır, kullanıcı geçmişi dışlanmaz. Popülerlik tüm veriden sayılır (`varyantlar/H01_pop100/NOT.md`). Test negatifleri seed başına sabittir ve üç kolda aynıdır: 6/6 (protokol, seed) için test negatif sha256'ları 3 kolda eşit. Valid negatifleri de eşit. Seed'ler arasında negatifler farklı (`leaderboard-test.md` §5).

## 4. Ana sonuç (test NDCG@10, ort ± std, n=3)
| Protokol | ebeveyn (T4, L50) | L50 (A100) | L200 (A100) |
|---|---|---|---|
| full | 0.1343 ± 0.0021 | 0.1341 ± 0.0034 | 0.1290 ± 0.0013 |
| maskeli | 0.1808 ± 0.0014 | 0.1780 ± 0.0030 | 0.1758 ± 0.0021 |
| pop100 | 0.4550 ± 0.0015 | 0.4520 ± 0.0057 | 0.4481 ± 0.0027 |
| uni100 | 0.5780 ± 0.0021 | 0.5751 ± 0.0018 | 0.5767 ± 0.0028 |

HR@10, MRR@10, kol farkları ve %95 GA'ları, merdiven oranları ve valid↔test tablosu `sonuclar/leaderboard-test.md` §1–§4'te. Makine okunur hâli `sonuclar/test-acilis.json`'da.

Merdiven (test NDCG@10, seed başına oran, ort ± std): maskeli/full ebeveyn ×1.346±0.013, L50 ×1.328±0.011, L200 ×1.363±0.005. pop100/full ×3.388±0.048, ×3.372±0.068, ×3.474±0.033. uni100/full ×4.303±0.064, ×4.291±0.102, ×4.472±0.067. Valid oranları bunlara yakın (§3 tablosu).

## 5. Ölçüm gözlemleri (karar değil; karar deney-tahlilci'nin)
- **Valid ile işaret ve sıra çelişkisi yok.** Dört protokolün hepsinde kol sırası valid ve test'te aynı. Üç kol farkının (L200−L50, L200−ebeveyn, L50−ebeveyn) işareti 12/12 korunuyor. Test/valid oranı her hücrede 0.934–0.957.
- **Büyüklük valid'den ayrışıyor:**
  - maskeli L200−L50: valid −0.0007 (K3.5 GA [−0.0035, +0.0020]), test −0.0022 [−0.0049, +0.0004]. Test GA'sı da sıfırı kapsıyor.
  - maskeli L200−ebeveyn: valid −0.0021, test −0.0050 [−0.0076, −0.0024]. Test GA'sı sıfırı kapsamıyor. K3.5'teki "maske L200 kaybını siliyor" okuması testte yalnız donanım-eşli karşılaştırmada (L200−L50) geçerli. Ebeveyne göre geçerli değil.
- **full:** L200−L50 −0.0051 [−0.0074, −0.0028] (valid −0.0041 [−0.0066, −0.0017], H03_ikincil). L200−ebeveyn −0.0053 [−0.0077, −0.0030]. L50−ebeveyn −0.0003 [−0.0023, +0.0018]. H03'ün valid bulgusu testte aynı yönde ve biraz daha büyük.
- **L50−ebeveyn (A100 − T4 donanım farkı):** valid full'de GA sıfırı kapsıyordu (−0.0005 [−0.0024, +0.0015]). Testte full'de yine kapsıyor (−0.0003). Maskeli (−0.0028 [−0.0048, −0.0006]), pop100 (−0.0030 [−0.0050, −0.0011]) ve uni100'de (−0.0030 [−0.0048, −0.0011]) **kapsamıyor**. Seed farkları üç protokolde de s42'de pozitif, s1234/s2020'de negatif. Seed-eşli t p = 0.29–0.52. Bu GA seed varyansını içermez. Kullanıcı düzeyi GA'nın dar olması, n=3 seed belirsizliğini göstermez.
- **Protokol etkileşimi:** uni100'de L200−L50 HR@10 +0.0061 [+0.0025, +0.0097] (L200 daha iyi). Full'de aynı fark −0.0052 [−0.0096, −0.0006] (L200 daha kötü). Aynı checkpoint çifti için HR@10 farkının işareti protokole göre dönüyor. NDCG@10'da uni100 farkı +0.0016 [−0.0008, +0.0040]. Valid uni100 farkı +0.0005 (H03).
- **Merdiven kola bağlı:** uni100/full oranı L200'de ×4.47, L50/ebeveynde ×4.29–4.30 (valid: ×4.40 ve ×4.27–4.28). Örneklenmiş protokol L200'nin full'deki kaybını gizliyor.
- Seed-eşli t testlerinin hiçbiri p<0.05 değil, tek istisna full L200−L50 MRR@10 (p=0.038). n=3.

## 6. Ek beyanlar
- pop100'ün L50 ve L200 kollarında valid değeri bu açılıştan önce ölçülmemişti, bu süreçte ölçüldü. Başka bir süreç aynı gece bağımsız valid-only koşumlarla aynı değerleri üretti: `runs/H03_len200_pop100_s42` 0.4726 ve `runs/baseline_L50_pop100_s42` 0.4818, negatif sha256 `177d56de…`. Değerler bu açılıştakiyle birebir aynı.
- `H03_len200-test_pop100_s2020` koşumu 1755.8 sn sürdü (eşleri ~429 sn). Neden, aynı CPU'da eşzamanlı koşan dış bir değerlendirme sürecidir (`H03_len200_pop100_s42`, `uni100_degerlendir.py`). Koşum 30 dk zaman sınırının altında rc=0 ile bitti. Valid kontrolü tuttu, sonuç etkilenmedi.
- Ortam: Python 3.9.6, torch 2.8.0, RecBole 1.2.1, numpy 1.26.4, deterministik algoritmalar açık, PYTHONHASHSEED=0. Toplam koşum süresi 5,408 sn (≈90 dk duvar saati).
- `leaderboard.py --test yalniz` varsayılan çıktısı da `sonuclar/leaderboard-test.{csv,md}`'dir. O komut koşulursa bu dosyalar silinir (GA, merdiven ve valid↔test bölümleri kaybolur). Yeniden üretmek için `varyantlar/K5_test/analiz.py` kullanılmalıdır.
