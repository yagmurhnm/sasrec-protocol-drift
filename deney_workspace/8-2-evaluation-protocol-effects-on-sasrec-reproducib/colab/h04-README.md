# H04 (GRU4Rec, ikinci model): Colab A100 paketi

Kart: `hipotezler/H04.md`. Defter: `colab/h04-gru4rec-a100.ipynb`. Paket: `colab/h04-paket.zip` (defter de içinde).
Üretici: `scripts/h04_defter_yap.py`. Koşucu: `scripts/h04_egit.py`. Aşama 1 (duman) yerel CPU'da yapıldı ve geçti;
raporu pakette (`sonuclar/beklenti-h04-gru4rec-asama1.md`, `sonuclar/h04-k2-duman.json`).

## Colab'da yapılacaklar
1. Google Drive'da `MyDrive/yzl516_h04/` klasörünü açın, `h04-paket.zip` dosyasını içine yükleyin (açmayın).
2. Defteri açın: `colab/h04-gru4rec-a100.ipynb` (ya da Drive'a yüklediğiniz kopyası).
3. `Çalışma zamanı → Çalışma zamanı türünü değiştir → A100 GPU` (varsa "Yüksek RAM").
4. `Çalışma zamanı → Tümünü çalıştır`. Drive izni sorulunca verin.
   - İlk hücre GPU A100 değilse durur; çalışma zamanını değiştirip yeniden başlatın.
   - Bölüm 8 (ön-uçuş, ≈10–15 dk) bitince kapı sonucu yazılır. "DUR" görürseniz durun ve çıktıyı Claude'a verin.
   - "K5 ORTAM FARKI" yazısı DUR değildir; defter kendiliğinden devam eder.
   - Bölüm 9 (tam, 3 seed sırayla) saatler sürer; sekmeyi açık tutun.
5. Son hücre `h04-sonuc.zip` dosyasını indirir (Drive'da `MyDrive/yzl516_h04/h04-sonuc.zip` olarak da durur).
   Dosyayı `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/` klasörüne koyun.

## Süre (A100, kartın tahmini; henüz ölçülmedi)
- Ön-uçuş: ≈0.15 sa (GRU4Rec 2 seed × 3 epoch + SASRec 1 × 3 epoch, sıralı).
- Tam: merkez ≈2.8 sa, aralık 0.9–6.3 sa (3 seed × 35–150 epoch × 30–70 s/epoch). Gerçek tahmini bölüm 8 ön-uçuşta
  ölçülen s/epoch'la yazdırır.
- Üst sınır: H04 toplamı 8.0 sa (K7). Aşılırsa defter çalışan koşumu durdurur ve DURUR.

## Oturum koparsa ya da durdurursanız
- Defteri yeniden açın, A100 seçin, `Tümünü çalıştır`. Baştan başlamaz: biten koşumlar atlanır, yarım koşum
  `ckpt/<id>/GRU4Rec-last.pth`'den kaldığı epoch'tan sürer; yarım run klasörü `runs_kesik/` altına taşınır.
- Kopuştan hemen sonra (90 sn içinde) yeniden çalıştırırsanız "hâlâ çalışıyor" uyarısı çıkabilir: 2 dk bekleyip
  `Çalışma zamanı → Oturumu yeniden başlat` ve yeniden `Tümünü çalıştır`.
- Oturum A100 dışında bir GPU ile açılırsa defter ilk hücrede durur; devam için mutlaka A100 seçin
  (karışık donanım olmasın).
- `.done` dosyalarına ve `ckpt/` klasörüne elle dokunmayın, silmeyin.
- K7 (8.0 sa) ya da başka bir DUR görürseniz devam ettirmeyin; `h04-sonuc.zip` için son hücreyi tek başına çalıştırıp
  dosyayı ve hata çıktısını getirin.

## Defterin yapmadıkları
- Test kümesini hiç değerlendirmez (koşucu test yükleyicisini oluşturduğu anda siler; `kosum.py` `test_` anahtarını reddeder).
- Replikasyon kapısını koşmaz: `replikasyon_kapisi.py` çıktıyı sabit `sonuclar/replikasyon.md`'ye yazar ve SASRec
  kaydını ezerdi. Kapı içe aktarımda yerelde, yalnız `H04_gru4rec_tam_s*` kopyalarını içeren scratch kökte koşulur,
  çıktı `sonuclar/replikasyon-h04.md`.
- Merdiveni (maskeli, pop100, uni100, Kang) koşmaz; o yerel CPU'da, eğitimsiz.
