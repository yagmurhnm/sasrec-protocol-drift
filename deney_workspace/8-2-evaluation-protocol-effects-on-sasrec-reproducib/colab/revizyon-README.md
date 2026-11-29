# Hakem tur 1 ek kontrolleri (R11, R12, R14): Colab A100 talimatı

**Etiket: hakem sonrası, test sonrası ek kontrol.** Eğitim yok, test yok, yalnız valid. Mühürlü checkpoint'ler yalnız değerlendirilir.

## Drive'a yükleme
1. `revizyon-paket.zip` dosyasını Google Drive'da **`MyDrive/yzl516_revizyon/`** klasörüne yükleyin (klasör yoksa oluşturun). Zip'i **açmayın**; defter kendisi açar.
2. Defteri açın: `revizyon-kontrol.ipynb`. Bu dosya zip'in içinde de var; isterseniz doğrudan Colab'a yükleyin.

## Colab'da
3. `Çalışma zamanı → Çalışma zamanı türünü değiştir → A100 GPU`.
4. `Tümünü çalıştır`. Drive bağlantısı için izin isteyecek.
   - İlk hücre `torch.cuda.is_available()` ve GPU adını damgalar.
   - A100 yoksa durur.
   - TF32 ve AMP kapalıdır.
5. Toplam süre ~15–30 dk (tahmin). Sıra: R14 → R12 → R11.
6. Oturum koparsa yeniden `Tümünü çalıştır` deyin. Biten koşumlar atlanır.
7. Bir koşum `rc≠0` ile durursa, `runs/HAKEM_*/stdout.log` dosyasını Claude'a verin. `rc=9` kimlik denetiminin tutmadığı anlamına gelir; o koşum sonuç üretmez.

## Bitince
8. Son hücre `revizyon-sonuc.zip` dosyasını indirir. Aynı dosya `MyDrive/yzl516_revizyon/` altında da durur.
9. Dosyayı `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/revizyon-sonuc.zip` olarak koyun. İçe aktarma (mühür, `kosum.py durum`, okuma) yerelde yapılır.
