"""H03 Colab paketini (zip) ve A100 defterini üretir. Kullanım: python h03_defter_yap.py <WS>"""
import hashlib, json, sys, zipfile
from pathlib import Path

WS = Path(sys.argv[1]).resolve()
PAKET = ['scripts/h03_egit.py', 'scripts/kosum.py', 'scripts/split_dogrula.py', 'scripts/veri_hazirla.py',
         'scripts/beklenti_kontrol.py', 'data/splits/ml-1m_P1_LOO.json', 'kuyruk/h03-len200.beklenti.json',
         'varyantlar/H03_len200/override.yaml', 'varyantlar/H03_len200/README.md',
         'varyantlar/baseline_L50/override.yaml', 'varyantlar/baseline_L50/README.md']
sha = {p: hashlib.sha256((WS / p).read_bytes()).hexdigest() for p in PAKET}
DEFTER = 'h03-len200-a100.ipynb'
zp = WS / 'colab' / 'h03-paket.zip'

cells = []
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})

md('''
# H03: dizi uzunluğu L=50 (baseline) ve L=200, Colab A100

Kart: `hipotezler/H03.md`. Tek değişken `MAX_ITEM_LIST_LENGTH` (50 → 200). Bölme (P1 LOO, valid 6,040 kullanıcı), kayıp (CE), batch 2048, dropout, lr ve seed'ler baseline'la aynıdır. **Test kümesi hiç değerlendirilmez**; `metrics.json` dosyasına yalnızca `val_*` yazılır.

**İki kol, üç seed (42, 1234, 2020):**
- `H03_len200`: L=200.
- `baseline_L50`: L=50, baseline'ın aynısı, A100'de yeniden eğitilir. Kartın ebeveyni (`baseline_ithal_s*`) T4'te eğitildi. Bu kol donanım-eşli kontroldür; Δ hem ebeveyne hem bu kola göre raporlanır.

**A100 için ne yapıldı, ne yapılmadı**
- **Yapıldı:** Tam aşamada altı koşum aynı GPU'da **eşzamanlı** koşar. Zamanlayıcı GPU belleğine ve RAM'e göre kaç koşumun birlikte sığacağını hesaplar. Model küçük (d=64), tek koşum A100'ü doyurmaz; eşzamanlılık sonuçları değiştirmez (her koşum ayrı süreç, kendi seed'i, deterministik algoritmalar).
- **Yapılmadı:** TF32 ve AMP **kapalı**. İkisi de sayısal yolu T4 baseline'ından ayırır, yani ikinci bir değişken olurdu (kart: `enable_amp: False` korunur). Batch 2048 sabit.

| Aşama | Ne | Süre (A100, kaba tahmin) |
|---|---|---|
| 1 · Duman | `H03_len200` ve `baseline_L50`, seed 2020, 1 epoch, sıralı | ~5–10 dk |
| 2 · Ön-uçuş | `H03_len200` ve `baseline_kisa`, seed 42 ve 1234, 3 epoch, **sıralı** (temiz süre ölçümü) | ~20–35 dk |
| 3 · Tam | iki kol × 3 seed, en fazla 300 epoch, erken durdurma 10, **eşzamanlı** | ~4–8 saat (ön-uçuştan sonra yeniden tahmin edilir) |

Her aşamanın sonunda kapı `beklenti_kontrol.py` ile **betikle** denetlenir; geçmezse defter durur.

**Başlamadan önce**
1. `h03-paket.zip` dosyasını Google Drive'da **`MyDrive/yzl516_h03/`** klasörüne yükleyin.
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → A100 GPU` seçin (varsa "Yüksek RAM" de). Ardından `Tümünü çalıştır`.
3. Tam aşama saatler sürer: tarayıcı sekmesini açık tutun (Colab Pro'da arka planda yürütme de olur).

**Oturum koparsa** defteri yeniden açıp `Tümünü çalıştır` deyin, baştan başlamaz:
- Biten koşumlar atlanır.
- Yarım kalan koşum, Drive'a her epoch sonunda yazılan kayıttan devam eder. Model, optimizer, erken durdurma sayacı ve tüm rastgele sayı üreteci durumları geri yüklenir. Kesilme bir epoch'un ortasındaysa yalnız o epoch baştan koşar.
- Bölüm 6, hangi koşumun nereden devam edeceğini yazdırır.
- Hücreyi elle durdurursanız (■) çalışan koşumlar da durdurulur; yeniden çalıştırınca kaldıkları epoch'tan sürer.

**Bitince** son hücre `h03-sonuc.zip` dosyasını indirir. Bu dosyayı `deney_workspace/8-2-.../sonuclar/` klasörüne koyun. Aynı dosya Drive'da da durur.
''')
code('''
import torch, platform, os, psutil
print('Python', platform.python_version(), '| PyTorch', torch.__version__)
assert torch.cuda.is_available(), 'GPU YOK: Çalışma zamanı türünü A100 GPU yapın ve yeniden başlatın.'
GPU_ADI = torch.cuda.get_device_name(0)
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
RAM_GB = psutil.virtual_memory().total / 2**30
print(f'GPU: {GPU_ADI} ({GPU_GB:.1f} GB) | RAM: {RAM_GB:.1f} GB | CPU: {os.cpu_count()}')
# Bütün koşumlar aynı GPU türünde olmalı (karşılaştırma donanım-eşli). Başka GPU ile bilerek koşacaksanız True yapın.
DIGER_GPU_IZNI = False
assert 'A100' in GPU_ADI or DIGER_GPU_IZNI, f'Bu defter A100 içindir, gelen GPU: {GPU_ADI}. Çalışma zamanı türünü A100 yapın.'
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
''')
md("## 1. Drive ve paket\nÇalışma alanı (`WS`) Drive'da tutulur. Koşumlar, checkpoint'ler ve kapı raporları oturum kopsa da kaybolmaz. Paketteki her dosyanın sha256 değeri, yerelde mühürlenen değerle karşılaştırılır.")
code(f'''
import zipfile, hashlib, json
from google.colab import drive
drive.mount('/content/drive')

KOK = '/content/drive/MyDrive/yzl516_h03'
WS = f'{{KOK}}/ws'
PAKET_ZIP = f'{{KOK}}/h03-paket.zip'
PAKET_SHA = {json.dumps(sha, indent=4)}

assert os.path.exists(PAKET_ZIP), f'{{PAKET_ZIP}} yok: h03-paket.zip dosyasını Drive\\'da MyDrive/yzl516_h03/ altına yükleyin.'
os.makedirs(WS, exist_ok=True)
with zipfile.ZipFile(PAKET_ZIP) as z:
    z.extractall(WS)
for p, h in PAKET_SHA.items():
    assert hashlib.sha256(open(f'{{WS}}/{{p}}', 'rb').read()).hexdigest() == h, f'{{p}} sha256 uyuşmuyor: paket bozuk ya da eski.'
print('Paket doğrulandı:', len(PAKET_SHA), 'dosya ->', WS)
''')
md("## 2. Kurulum\nH02 defteriyle aynı kurulum. RecBole `--no-deps` ile kurulur, bağımlılıkları ayrıca yüklenir. Sürümler kilit dosyasına yazılır.")
code('''
!pip install -q --no-deps recbole==1.2.1
!pip install -q "ray[tune]" colorlog==4.7.2 colorama==0.4.4 thop tabulate texttable psutil
os.makedirs(f'{WS}/env', exist_ok=True)
!pip freeze > "{WS}/env/requirements-colab-h03.lock" && grep -iE '^(recbole|torch|numpy|pandas|scipy)==' "{WS}/env/requirements-colab-h03.lock"
''')
md('''
## 2b. Uyumluluk yamaları

H02 defterindeki yamaların aynısı:
- **NumPy 2:** RecBole, NumPy 2'de kaldırılan `np.float_` gibi adları kullanıyor. Bu adlar geri ekleniyor.
- **PyTorch ≥ 2.6:** `torch.load` varsayılan olarak `weights_only=True` kullanıyor. Kendi checkpoint'lerimizi yüklediğimiz için `weights_only=False` güvenli.

Eğitim ve bölme doğrulaması ayrı süreçlerde çalışır; `scripts/h03_egit.py` ve `scripts/split_dogrula.py` aynı yamayı kendi içinde uygular. Hücrenin sonundaki denetim bunu ayrı bir süreçte sınar.
''')
code('''
import functools, subprocess, sys
import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name, alias in [('float_', np.float64), ('complex_', np.complex128),
                    ('unicode_', np.str_), ('bool8', np.bool_)]:
    if not hasattr(np, name):
        setattr(np, name, alias)
torch.load = functools.partial(torch.load, weights_only=False)

import recbole
print('NumPy', np.__version__, '| RecBole', recbole.__version__)

r = subprocess.run([sys.executable, '-I', '-c',
    'import runpy, sys; sys.argv = ["x"]; '
    f'g = runpy.run_path("{WS}/scripts/split_dogrula.py", run_name="yama_denetimi"); '
    'from recbole.config import Config; print("alt süreç: RecBole Config içe aktarıldı")'],
    capture_output=True, text=True)
print(r.stdout.strip() or r.stderr[-1500:])
assert r.returncode == 0, 'DUR: alt süreçte NumPy 2 yaması çalışmadı (yukarıdaki hata).'
''')
md("## 3. Veri\nHam veri GroupLens'ten indirilir ve baseline'daki dönüşümle `ml-1m.inter` dosyasına çevrilir. sha256 değeri baseline verisiyle birebir aynı olmalı.")
code('''
import urllib.request
INTER = f'{WS}/data/ml-1m/ml-1m.inter'
BEKLENEN = 'e943abb91013a54c385828fdf5ab4ce49e957ca3a772adb30cde2a7d5539b389'
if not (os.path.exists(INTER) and hashlib.sha256(open(INTER, 'rb').read()).hexdigest() == BEKLENEN):
    if not os.path.exists('ml-1m.zip'):
        urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', 'ml-1m.zip')
    with zipfile.ZipFile('ml-1m.zip') as z:
        z.extractall('.')
    os.makedirs(os.path.dirname(INTER), exist_ok=True)
    with open('ml-1m/ratings.dat', encoding='latin-1') as f, open(INTER, 'w') as o:
        o.write('user_id:token\\titem_id:token\\trating:float\\ttimestamp:float\\n')
        for line in f.read().splitlines():
            o.write('\\t'.join(line.split('::')) + '\\n')
h = hashlib.sha256(open(INTER, 'rb').read()).hexdigest()
assert h == BEKLENEN, f'Veri dosyası baseline ile AYNI DEĞİL ({h}), durun.'
print('Veri baseline ile birebir aynı:', INTER)
''')
md("## 4. Bölme doğrulaması\nRecBole'un bu ortamda ürettiği P1 (LOO) bölmesi, yerelde kaydedilen parmak iziyle birebir aynı olmalı. Değişken bölmeyi etkilememeli (kart, uygulama notu). Farklıysa defter durur.")
code('''
r = subprocess.run([sys.executable, '-I', f'{WS}/scripts/split_dogrula.py', '--ws', WS, '--protokol', 'P1_LOO'],
                   capture_output=True, text=True)
print('P1_LOO rc =', r.returncode, '| aynı =', '"ayni": true' in r.stdout)
assert r.returncode == 0, f'DUR: P1 bölmesi kayıtlı parmak iziyle aynı değil.\\n{r.stdout[-2000:]}{r.stderr[-2000:]}'
''')
md('''
## 5. Koşum yardımcısı ve eşzamanlı zamanlayıcı

Her koşum `kosum.py` ile sarmalanır: run klasörü, log, kalp atışı ve `.done` damgası. `epoch_sure_sn` ve `tepe_bellek_mb` `metrics.json`'da **zorunlu** anahtarlardır.

- Damgası `rc=0` olan koşum atlanır.
- Yarım kalan ya da başarısız koşumun klasörü `runs_kesik/<id>_kesikN` altına taşınır (kapı hesabına karışmaz). Koşum aynı `ckpt/<id>` klasöründen devam eder.
- **Kopya koruması:** kalp atışı 90 saniyeden yeniyse koşum hâlâ yaşıyor demektir (ör. önceki hücre arka planda sürüyor). Aynı checkpoint'e iki süreç yazmasın diye o koşum başlatılmaz.
- **Zamanlayıcı:** her koşum için GPU belleği ve RAM payı ayrılır (L=200: T4 dumanında ölçülen 9.5 GB tepe + pay; L=50: 1.9 GB + pay). Yeni koşum ancak pay toplamı bütçeye sığıyorsa başlar.
- **OOM:** eşzamanlı koşum sırasında bellek taşarsa (çıkış 6) koşum tek başına yeniden kuyruğa alınır ve kaldığı yerden sürer. Tek başınayken de taşarsa bu kartın öldürme kuralı 2'dir: defter durur (batch küçültmek ikinci değişken olur).
''')
code('''
import glob, shutil, time
from IPython.display import clear_output

KUYRUK = 'h03-len200'
ASAMA_AD = {1: 'duman', 2: 'onucus', 3: 'tam'}
L_DEGERI = {'H03_len200': 200, 'baseline_L50': 50, 'baseline_kisa': 50}
# Koşum başına pay (GB). GPU: T4 dumanı tepe ayrılan bellek (9.5 / 1.9 GB) + CUDA bağlamı ve pay.
GPU_PAY = {200: 11.0, 50: 2.5}
RAM_PAY = {200: 9.0, 50: 4.5}
GPU_BUTCE = 0.90 * GPU_GB
RAM_BUTCE = 0.80 * RAM_GB
os.makedirs(f'{WS}/logs', exist_ok=True)

def run_adi(varyant, seed, asama):
    return f'{varyant}_{ASAMA_AD[asama]}_s{seed}'

def damga(run_id):
    p = f'{WS}/runs/{run_id}/.done'
    return json.load(open(p)) if os.path.exists(p) else None

def bitti(run_id):
    d = damga(run_id)
    return bool(d and d.get('rc') == 0)

def canli(run_id):
    hb = f'{WS}/runs/{run_id}/.heartbeat'
    return os.path.exists(hb) and not damga(run_id) and time.time() - os.path.getmtime(hb) < 90

def ckpt_durumu(run_id):
    p = f'{WS}/ckpt/{run_id}/SASRec-last.pth'
    if not os.path.exists(p):
        return 'başlanmamış, sıfırdan başlayacak'
    ck = torch.load(p, map_location='cpu')
    if ck['finished']:
        return f"eğitim bitmiş ({ck['epoch'] + 1} epoch), yalnız değerlendirme yapılacak"
    return (f"epoch {ck['epoch'] + 1} bitmiş, epoch {ck['epoch'] + 2}'den DEVAM edecek "
            f"(en iyi epoch {ck['best_epoch'] + 1 if ck['best_epoch'] is not None else '-'}, "
            f"en iyi valid {ck['best_valid_score']:.4f}, cihaz {ck.get('cihazlar')})")

def son_epoch(run_id):
    log = f'{WS}/runs/{run_id}/stdout.log'
    if not os.path.exists(log):
        return 'veri hazırlanıyor'
    sat = [s for s in open(log, encoding='utf-8', errors='replace') if s.startswith('[h03] epoch')]
    if not sat:
        return 'veri hazırlanıyor / ilk epoch'
    e = json.loads(sat[-1].split('epoch', 1)[1])
    return f"epoch {e['epoch'] + 1} | valid {e.get('valid_ndcg@10', float('nan')):.4f} | {e['egitim_sn'] + e.get('valid_sn', 0):.0f} s/epoch"

def hazirla(varyant, seed, epochs, asama, paralel):
    run_id = run_adi(varyant, seed, asama)
    print(f'{run_id}: {ckpt_durumu(run_id)}')
    if os.path.exists(f'{WS}/runs/{run_id}'):
        # runs/ dışına alınır: beklenti_kontrol.py yalnız runs/ altını okur, kesik koşum kapıya karışmaz
        os.makedirs(f'{WS}/runs_kesik', exist_ok=True)
        n = len(glob.glob(f'{WS}/runs_kesik/{run_id}_kesik*')) + 1
        shutil.move(f'{WS}/runs/{run_id}', f'{WS}/runs_kesik/{run_id}_kesik{n}')
        print(f'{run_id}: yarım/başarısız koşum runs_kesik/{run_id}_kesik{n} altına alındı; ckpt\\'tan devam')
    return run_id, [
        sys.executable, f'{WS}/scripts/kosum.py', '--kok', WS, '--varyant', varyant, '--seed', str(seed),
        '--hipotez', 'H03', '--kuyruk', KUYRUK, '--asama', str(asama), '--run-id', run_id, '--gpu-zorunlu',
        '--etiket', f'H03 {ASAMA_AD[asama]} {GPU_ADI} L={L_DEGERI[varyant]} {epochs} epoch paralel={paralel}',
        '--zorunlu-anahtar', 'epoch_sure_sn', 'tepe_bellek_mb', '--',
        sys.executable, f'{WS}/scripts/h03_egit.py', '--ws', WS, '--L', str(L_DEGERI[varyant]), '--seed', str(seed),
        '--epochs', str(epochs), '--ckpt-dir', f'{WS}/ckpt/{run_id}', '--out-dir', '{RUN_DIR}', '--gpu-zorunlu',
        '--paralel', str(paralel)]

def kos_hepsi(isler, asama, en_cok):
    """isler: [(varyant, seed, epochs)]. En fazla en_cok koşumu, GPU/RAM payı bütçeye sığdıkça birlikte koşturur."""
    bekleyen = []
    for v, s, e in isler:
        rid = run_adi(v, s, asama)
        if bitti(rid):
            print(f'{rid}: bitmiş (rc=0), atlanıyor')
        elif canli(rid):
            raise RuntimeError(f'{rid} hâlâ çalışıyor (kalp atışı taze). Önceki hücre arka planda sürüyor olabilir: '
                               'Çalışma zamanı → Oturumu yeniden başlat, sonra Tümünü çalıştır.')
        else:
            bekleyen.append({'v': v, 's': s, 'e': e, 'tekil': False})
    calisan = {}
    env = {**os.environ, 'OMP_NUM_THREADS': str(max(1, (os.cpu_count() or 2) // max(1, min(en_cok, len(bekleyen) or 1))))}
    son_yazim = 0
    try:
        while bekleyen or calisan:
            for rid, c in list(calisan.items()):
                if c['p'].poll() is None:
                    continue
                c['f'].close(); del calisan[rid]
                d = damga(rid); rc = d and d.get('rc')
                print(f'{rid}: rc={rc}', '' if rc == 0 else f'(log: runs/{rid}/stdout.log)')
                if rc == 6 and not c['is']['tekil']:
                    print(f'{rid}: eşzamanlı koşumda OOM, tek başına yeniden kuyruğa alındı')
                    bekleyen.insert(0, {**c['is'], 'tekil': True})
                elif rc == 6:
                    raise RuntimeError(f'DUR: {rid} tek başınayken de CUDA OOM (kart öldürme kuralı 2). Batch değiştirilmez.')
                elif rc != 0:
                    raise RuntimeError(f'DUR: {rid} başarısız (rc={rc}). runs_kesik/ ve logs/ altındaki logu Claude\\'a verin.')
            while bekleyen:
                i = bekleyen[0]; L = L_DEGERI[i['v']]
                g = sum(GPU_PAY[c['L']] for c in calisan.values()); r = sum(RAM_PAY[c['L']] for c in calisan.values())
                tekil_var = any(c['is']['tekil'] for c in calisan.values())
                if calisan and (i['tekil'] or tekil_var or len(calisan) >= en_cok
                                or g + GPU_PAY[L] > GPU_BUTCE or r + RAM_PAY[L] > RAM_BUTCE):
                    break
                bekleyen.pop(0)
                paralel = 1 if i['tekil'] else min(en_cok, len(calisan) + 1 + len(bekleyen))
                rid, komut = hazirla(i['v'], i['s'], i['e'], asama, paralel)
                f = open(f'{WS}/logs/{rid}.kosum.log', 'a')
                calisan[rid] = {'p': subprocess.Popen(komut, stdout=f, stderr=subprocess.STDOUT, env=env),
                                'f': f, 'L': L, 'is': i, 't0': time.time()}
                print(f'{rid}: BAŞLADI (eşzamanlı {len(calisan)})')
            if calisan and time.time() - son_yazim > 60:
                son_yazim = time.time()
                clear_output(wait=True)
                kul = torch.cuda.mem_get_info()
                print(time.strftime('%H:%M:%S'), f'| GPU kullanılan {(kul[1] - kul[0]) / 2**30:.1f}/{GPU_GB:.0f} GB',
                      f'| RAM boş {psutil.virtual_memory().available / 2**30:.0f} GB | bekleyen {len(bekleyen)}')
                for rid, c in calisan.items():
                    print(f'  {rid:<26} {(time.time() - c["t0"]) / 60:6.1f} dk | {son_epoch(rid)}')
            time.sleep(15)
    except KeyboardInterrupt:
        for rid, c in calisan.items():
            c['p'].terminate()
        for rid, c in calisan.items():
            try:
                c['p'].wait(timeout=60)
            except subprocess.TimeoutExpired:
                c['p'].kill()
        print('Durduruldu. Çalışan koşumlar kapatıldı; yeniden çalıştırınca son epoch kaydından sürerler.')
        raise

def kapi(asama):
    r = subprocess.run([sys.executable, f'{WS}/scripts/beklenti_kontrol.py', '--kok', WS, '--kuyruk', KUYRUK,
                        '--asama', str(asama)], capture_output=True, text=True)
    rapor = f'{WS}/sonuclar/beklenti-{KUYRUK}-asama{asama}.md'
    metin = open(rapor, encoding='utf-8').read() if os.path.exists(rapor) else r.stdout[-3000:] + r.stderr[-1000:]
    print(metin)
    return r.returncode, metin

PLAN = ([('baseline_L50', 2020, 1, 1), ('H03_len200', 2020, 1, 1)]
        + [(v, s, 3, 2) for s in [42, 1234] for v in ['H03_len200', 'baseline_kisa']]
        + [(v, s, 300, 3) for v in ['H03_len200', 'baseline_L50'] for s in [42, 1234, 2020]])
print(f'GPU bütçesi {GPU_BUTCE:.1f} GB, RAM bütçesi {RAM_BUTCE:.1f} GB -> tam aşamada aynı anda en fazla '
      f'{min(int(GPU_BUTCE // GPU_PAY[200]), int(RAM_BUTCE // RAM_PAY[200]))} adet L=200 koşumu')
''')
md("## 6. Devam durumu\nHer koşumun durumu: bitmiş (atlanır), kaldığı epoch'tan devam edecek ya da sıfırdan başlayacak.")
code('''
for v, s, e, a in PLAN:
    rid = run_adi(v, s, a)
    print(f'{rid:<26}', 'BİTMİŞ (rc=0), atlanacak' if bitti(rid) else ('ÇALIŞIYOR (kalp atışı taze)' if canli(rid) else ckpt_durumu(rid)))
''')
md("## 7. Aşama 1: duman\n`baseline_L50` ve `H03_len200`, seed 2020, 1 epoch, sıralı. Kapı: değerler sonlu, beklenen aralıkta, süre oranı ≤ 6.0 (FLOP modeli ×5.4; T4'te ×4.56 ölçüldü). Aşama 1 kartta yerel CPU'ydu; CPU'da süre oranı bellek bant genişliği yüzünden 9.65 çıktığı ve kural 3 FLOP modelini sınadığı için burada A100'de koşulur (beklenti dosyasının `_aciklama` alanında kayıtlı; eşikler değişmedi).")
code('''
kos_hepsi([(v, s, e) for v, s, e, a in PLAN if a == 1], asama=1, en_cok=1)
rc1, _ = kapi(1)
assert rc1 in (0, 1), f'DUR: aşama 1 kapısı GEÇMEDİ (rc={rc1}). Raporu Claude\\'a verin.'
print('Aşama 1 kapısı GEÇTİ.')
''')
md("## 8. Aşama 2: ön-uçuş\n`H03_len200` ve `baseline_kisa` (L=50), seed 42 ve 1234, 3'er epoch. **Sıralı** koşar: bütçe kapısı (öldürme kuralı 4) epoch süresine dayanır ve eşzamanlı koşum bu süreyi şişirir.\n\nBütçe kapısı (`epoch_sure_sn` ≤ 252 s) T4'te ihlal edilmişti ve 2026-10-09'da kararınız (a) oldu: bütçe uzatıldı, L=200 koşulacak. Bu yüzden İHLAL'lerin **tamamı** bu kuraldansa defter bunu kayda geçirip devam eder. Başka herhangi bir İHLAL varsa durur.")
code('''
kos_hepsi([(v, s, e) for v, s, e, a in PLAN if a == 2], asama=2, en_cok=1)
rc2, rapor2 = kapi(2)
ihlaller = [s for s in rapor2.splitlines() if s.startswith('| 🔴')]
yalniz_butce = bool(ihlaller) and all('ikincil_aralik' in s and 'epoch_sure_sn' in s for s in ihlaller)
assert rc2 in (0, 1) or yalniz_butce, f'DUR: aşama 2 kapısı GEÇMEDİ (rc={rc2}). Tam aşama başlatılmadı; raporu Claude\\'a verin.'
if yalniz_butce:
    print('Yalnız bütçe kapısı İHLAL; kullanıcı kararı (a) 2026-10-09 gereği devam ediliyor.')
L200 = [damga(run_adi('H03_len200', s, 2))['metrics']['epoch_sure_sn'] for s in [42, 1234]]
L50 = [damga(run_adi('baseline_kisa', s, 2))['metrics']['epoch_sure_sn'] for s in [42, 1234]]
o200, o50 = sum(L200) / 2, sum(L50) / 2
print(f'A100 epoch süresi: L=200 {o200:.0f} s, L=50 {o50:.0f} s (oran ×{o200 / o50:.2f}; T4: 335.7 / 73.6 s, ×4.56)')
print(f'Tek tek koşulsaydı tam aşama (60 epoch varsayımı): L=200 3 seed ≈ {3 * 60 * o200 / 3600:.1f} saat, '
      f'L=50 3 seed ≈ {3 * 60 * o50 / 3600:.1f} saat. Eşzamanlı koşum bunu kısaltır; kazanç ölçülecek.')
''')
md("## 9. Aşama 3: tam eğitim\nİki kol × 3 seed; en fazla 300 epoch, P1 valid üzerinde erken durdurma (10). Önce L=200 koşumları başlar (en uzunlar), L=50 koşumları boşalan yere girer. Hücre her dakika ilerleme tablosu yazar. Oturum koparsa `Tümünü çalıştır` deyin, kaldıkları epoch'tan sürer.")
code('''
kos_hepsi([(v, s, e) for v, s, e, a in PLAN if a == 3], asama=3, en_cok=6)
rc3, _ = kapi(3)
print('Aşama 3 kapısı rc =', rc3, '(0 GEÇTİ · 1 UYARI · 2 İHLAL)')
''')
md('''
## 10. Özet (bilgi amaçlı)

Resmî karar, sonuçlar yerelde içe aktarıldıktan sonra kartın Sonuç bölümüne yazılır. Burada kartın kuralları **bilgi amaçlı** hesaplanır:
- **Kural 1:** ortalama Δ ≤ +0.003 → ÖLDÜR.
- **Kural 5:** Δ > +0.035, herhangi bir mutlak değer > 0.20 ya da Δ < −0.005 → İNCELE.

Δ iki referansa göre verilir: kartın ebeveyni (`baseline_ithal_s*`, T4: 0.1419 / 0.1440 / 0.1420) ve donanım-eşli `baseline_L50` (A100). Mekanizma testi: geçmiş uzunluğu kovalarına göre Δ (kazanç >50 kovalarında yoğunlaşmalı). Kullanıcı düzeyinde eşleştirilmiş bootstrap %95 GA (6,040 kullanıcı, seed ortalaması üzerinden).
''')
code('''
import csv, statistics as st
T4 = {42: 0.1419, 1234: 0.1440, 2020: 0.1420}
SEED = [42, 1234, 2020]
M = {}
for v in ['H03_len200', 'baseline_L50']:
    for s in SEED:
        d = damga(run_adi(v, s, 3))
        if d and d.get('rc') == 0:
            M[(v, s)] = d['metrics']
eksik = [(v, s) for v in ['H03_len200', 'baseline_L50'] for s in SEED if (v, s) not in M]
assert not eksik, f'Eksik tam koşumlar: {eksik}'
for s in SEED:
    a_, b_ = M[('H03_len200', s)], M[('baseline_L50', s)]
    print(f"seed {s}: L200 {a_['val_ndcg@10']:.4f} | L50-A100 {b_['val_ndcg@10']:.4f} | L50-T4 {T4[s]:.4f} | "
          f"Δ(eş) {a_['val_ndcg@10'] - b_['val_ndcg@10']:+.4f} | epoch en iyi/toplam {a_['en_iyi_epoch']}/{a_['toplam_epoch']} "
          f"ve {b_['en_iyi_epoch']}/{b_['toplam_epoch']} | {a_['epoch_sure_sn']:.0f} / {b_['epoch_sure_sn']:.0f} s/epoch | "
          f"tepe {a_['tepe_bellek_mb']} MB | devam {a_['devam_sayisi']}/{b_['devam_sayisi']}")
h = [M[('H03_len200', s)]['val_ndcg@10'] for s in SEED]
b = [M[('baseline_L50', s)]['val_ndcg@10'] for s in SEED]

def karar(delta, degerler):
    if delta > 0.035 or max(degerler) > 0.20 or delta < -0.005:
        return 'İNCELE (kural 5)'
    return 'ÖLDÜR (kural 1: Δ ≤ +0.003)' if delta <= 0.003 else 'kill tetiklenmedi (TUT adayı)'

print(f'\\nL200 {st.mean(h):.4f} ± {st.stdev(h):.4f} | L50-A100 {st.mean(b):.4f} ± {st.stdev(b):.4f} | '
      f'L50-T4 {st.mean(T4.values()):.4f} ± {st.stdev(T4.values()):.4f}')
for ad, ref in [('kart ebeveyni (T4)', T4), ('donanım-eşli (A100)', dict(zip(SEED, b)))]:
    dd = [M[('H03_len200', s)]['val_ndcg@10'] - ref[s] for s in SEED]
    print(f'Δ vs {ad}: {st.mean(dd):+.4f} (seed başına {", ".join(f"{x:+.4f}" for x in dd)}) -> {karar(st.mean(dd), h)}')
print('A100 L50 − T4 L50 (donanım farkı):', f'{st.mean(b) - st.mean(T4.values()):+.4f}')

print('\\nGeçmiş uzunluğu kırılımı (seed ortalaması, val NDCG@10):')
for k in ['gecmis_le50', 'gecmis_51_200', 'gecmis_gt200']:
    hh = st.mean(M[('H03_len200', s)]['alt_grup'][f'val_ndcg@10_{k}'] for s in SEED)
    bb = st.mean(M[('baseline_L50', s)]['alt_grup'][f'val_ndcg@10_{k}'] for s in SEED)
    n = M[('H03_len200', 42)]['alt_grup'][f'n_{k}']
    print(f'  {k:<14} n={n:<5} L200 {hh:.4f} | L50-A100 {bb:.4f} | Δ {hh - bb:+.4f}')
print('uzunluk tutarsızlığı (beklenen 0):', {f'{v}/s{s}': M[(v, s)]['uzunluk_tutarsiz'] for v, s in M})

def kullanici_ndcg(v):
    t = {}
    for s in SEED:
        for row in csv.DictReader(open(f'{WS}/runs/{run_adi(v, s, 3)}/preds_valid.csv', encoding='utf-8')):
            t.setdefault(row['user_id'], []).append(float(row['ndcg@10']))
    return {u: sum(x) / len(x) for u, x in t.items()}
ka, kb = kullanici_ndcg('H03_len200'), kullanici_ndcg('baseline_L50')
fark = np.array([ka[u] - kb[u] for u in sorted(ka)])
rng = np.random.default_rng(0)
boot = fark[rng.integers(0, len(fark), size=(2000, len(fark)))].mean(1)
print(f'\\nEşleştirilmiş bootstrap (A100 kolları, {len(fark)} kullanıcı): Δ {fark.mean():+.4f}, '
      f'%95 GA [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]')
''')
md("## 11. Sonuçları paketle\n`runs/`, `runs_kesik/`, kapı raporları, kilit dosyası, koşum logları ve tam aşamanın en iyi checkpoint'leri (`SASRec-best.pth`, kartın ikincil uni100 değerlendirmesi için) `h03-sonuc.zip` olarak indirilir. Bu dosyayı `deney_workspace/8-2-.../sonuclar/` klasörüne koyun.")
code('''
out = f'{KOK}/h03-sonuc.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for kok_dir in ['runs', 'runs_kesik', 'sonuclar', 'env', 'logs']:
        for p in glob.glob(f'{WS}/{kok_dir}/**/*', recursive=True) + glob.glob(f'{WS}/{kok_dir}/**/.*', recursive=True):
            if os.path.isfile(p) and '/log_tensorboard/' not in p and not p.endswith('.pth'):
                z.write(p, os.path.relpath(p, WS))
    for p in glob.glob(f'{WS}/ckpt/*_tam_s*/SASRec-best.pth'):
        z.write(p, os.path.relpath(p, WS))
print('Paket:', out, f'({os.path.getsize(out) / 2**20:.1f} MB)')
from google.colab import files
files.download(out)
''')

nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'A100', 'machine_shape': 'hm', 'provenance': []},
      'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 0}
for c in nb['cells']:
    c['source'] = c['source'].splitlines(keepends=True)
(WS / 'colab' / DEFTER).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in PAKET:
        z.write(WS / p, p)
    z.write(WS / 'colab' / DEFTER, DEFTER)  # defter de pakette (Drive'dan Colab'da açılabilir; sha listesinde değil)
print('yazıldı:', zp, WS / 'colab' / DEFTER)
print(json.dumps(sha, indent=1))
