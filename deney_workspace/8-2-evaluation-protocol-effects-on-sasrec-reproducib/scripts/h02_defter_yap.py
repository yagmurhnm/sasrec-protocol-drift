"""H02 Colab paketini (zip) ve defterini üretir. Kullanım: python h02_defter_yap.py <WS>"""
import hashlib, json, sys, zipfile
from pathlib import Path

WS = Path(sys.argv[1]).resolve()
PAKET = ['scripts/h02_egit.py', 'scripts/kosum.py', 'scripts/split_dogrula.py', 'scripts/veri_hazirla.py',
         'scripts/beklenti_kontrol.py', 'data/splits/ml-1m_P1_LOO.json', 'data/splits/ml-1m_P2_TO_RS811.json',
         'kuyruk/h02-p2-split.beklenti.json']
sha = {p: hashlib.sha256((WS / p).read_bytes()).hexdigest() for p in PAKET}
zp = WS / 'colab' / 'h02-paket.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in PAKET:
        z.write(WS / p, p)

cells = []
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})

md('''
# H02: bölme protokolü P1 (LOO) → P2 (global zamansal %80/%10/%10), T4

Kart: `hipotezler/H02.md`. SASRec, **P2 bölmesinde sıfırdan** eğitilir. Diğer bütün ayarlar baseline'la aynıdır (RecBole 1.2.1, aynı `BASE_CONFIG`, aynı determinizm). **Test kümesi hiç değerlendirilmez.** `metrics.json` dosyasına yalnızca `val_*` yazılır.

Defter, kartın aşamalarını sırayla koşar ve her aşamanın sonunda kapıyı **betikle** denetler. Kapı geçmezse durur:

| Aşama | Ne | Süre (T4, tahmini) |
|---|---|---|
| 2 · Ön-uçuş | `H02_P2` ve `baseline_kisa` (P1), seed 42 ve 1234, 3'er epoch | ~20–30 dk |
| Kapı | `beklenti_kontrol.py` (aşama 2) ve bütçe kuralı: H02 epoch süresi ≤ 105 s | — |
| 3 · Tam | `H02_P2`, seed 42, 1234 ve 2020, en fazla 300 epoch, erken durdurma 10 | ~3–5 saat |

(Aşama 1, yani duman testi, yerelde CPU üzerinde yapıldı.)

**Başlamadan önce**
1. `h02-paket.zip` dosyasını (projede `deney_workspace/8-2-.../colab/` altında) Google Drive'da **`MyDrive/yzl516_h02/`** klasörüne yükleyin.
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin, ardından `Tümünü çalıştır` deyin.

**Oturum koparsa** defteri yeniden açıp `Tümünü çalıştır` deyin, baştan başlamaz:
- Biten koşumlar atlanır.
- Yarım kalan koşum, Drive'a her epoch sonunda yazılan kayıttan devam eder. Model, optimizer, erken durdurma sayacı ve tüm rastgele sayı üreteci durumları geri yüklenir; sonuç kesintisiz eğitimle aynıdır. Kesilme bir epoch'un ortasındaysa yalnızca o epoch baştan koşar.
- Bölüm 5b, hangi koşumun nereden devam edeceğini yazdırır.
- Bir koşumu gerçekten sıfırdan başlatmak isterseniz Drive'da `yzl516_h02/ws/ckpt/<koşum>` ve `ws/runs/<koşum>` klasörlerini silin.

**Bitince** son hücre `h02-sonuc.zip` dosyasını indirir. Bu dosyayı `deney_workspace/8-2-.../sonuclar/` klasörüne koyun. Aynı dosya Drive'da da durur.
''')
code('''
import torch, platform
print('Python', platform.python_version(), '| PyTorch', torch.__version__)
assert torch.cuda.is_available(), 'GPU YOK: Çalışma zamanı türünü T4 GPU yapın ve yeniden başlatın.'
print('GPU:', torch.cuda.get_device_name(0))
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
''')
md("## 1. Drive ve paket\nÇalışma alanı (`WS`) Drive'da tutulur. Böylece koşumlar, checkpoint'ler ve kapı raporları oturum kopsa da kaybolmaz. Paketteki her dosyanın sha256 değeri, yerelde mühürlenen değerle karşılaştırılır.")
code(f'''
import os, zipfile, hashlib, json
from google.colab import drive
drive.mount('/content/drive')

KOK = '/content/drive/MyDrive/yzl516_h02'
WS = f'{{KOK}}/ws'
PAKET_ZIP = f'{{KOK}}/h02-paket.zip'
PAKET_SHA = {json.dumps(sha, indent=4)}

assert os.path.exists(PAKET_ZIP), f'{{PAKET_ZIP}} yok: h02-paket.zip dosyasını Drive\\'da MyDrive/yzl516_h02/ altına yükleyin.'
os.makedirs(WS, exist_ok=True)
with zipfile.ZipFile(PAKET_ZIP) as z:
    z.extractall(WS)
for p, h in PAKET_SHA.items():
    assert hashlib.sha256(open(f'{{WS}}/{{p}}', 'rb').read()).hexdigest() == h, f'{{p}} sha256 uyuşmuyor: paket bozuk ya da eski.'
print('Paket doğrulandı:', len(PAKET_SHA), 'dosya ->', WS)
''')
md("## 2. Kurulum\nH03 duman defteriyle aynı kurulum. RecBole `--no-deps` ile kurulur, bağımlılıkları ayrıca yüklenir. Sürümler kilit dosyasına yazılır.")
code('''
!pip install -q --no-deps recbole==1.2.1
!pip install -q "ray[tune]" colorlog==4.7.2 colorama==0.4.4 thop tabulate texttable psutil
os.makedirs(f'{WS}/env', exist_ok=True)
!pip freeze > "{WS}/env/requirements-colab-h02.lock" && grep -iE '^(recbole|torch|numpy|pandas|scipy)==' "{WS}/env/requirements-colab-h02.lock"
''')
md('''
## 2b. Uyumluluk yamaları

İlk eğitim defterindeki yamalar (RecBole 1.2.1 ile yeni kütüphaneler):
- **NumPy 2:** RecBole, NumPy 2'de kaldırılan `np.float_` gibi adları kullanıyor. Bu adlar geri ekleniyor.
- **PyTorch ≥ 2.6:** `torch.load` varsayılan olarak `weights_only=True` kullanıyor. Kendi checkpoint'lerimizi yüklediğimiz için `weights_only=False` güvenli.

Bu hücre defterin kendi çekirdeği içindir. Eğitim ve bölme doğrulaması ayrı süreçlerde çalışır. Bu yüzden aynı yamayı `scripts/h02_egit.py` ve `scripts/split_dogrula.py` kendi içinde, RecBole'u içe aktarmadan önce uygular. Hücrenin sonundaki denetim de bunu ayrı bir süreçte sınar.
''')
code('''
import functools, subprocess, sys
import numpy as np
import torch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name, alias in [('float_', np.float64), ('complex_', np.complex128),
                    ('unicode_', np.str_), ('bool8', np.bool_)]:
    if not hasattr(np, name):
        setattr(np, name, alias)
torch.load = functools.partial(torch.load, weights_only=False)

import recbole
print('NumPy', np.__version__, '| RecBole', recbole.__version__)

# Ayrı süreçte denetim: split_dogrula.py'nin yaması RecBole Config'i NumPy 2'de ayağa kaldırabiliyor mu?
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
md("## 4. Bölme doğrulaması (kart, öldürme kuralı 1)\nRecBole'un bu ortamda ürettiği P1 ve P2 bölmeleri, yerelde kaydedilen parmak izleriyle birebir aynı olmalı. Biri farklıysa defter durur.")
code('''
import subprocess, sys
for prot in ['P1_LOO', 'P2_TO_RS811']:
    r = subprocess.run([sys.executable, '-I', f'{WS}/scripts/split_dogrula.py', '--ws', WS, '--protokol', prot],
                       capture_output=True, text=True)
    print(prot, 'rc =', r.returncode, '| aynı =', '"ayni": true' in r.stdout)
    assert r.returncode == 0, f'DUR: {prot} bölmesi kayıtlı parmak iziyle aynı değil (kill 1).\\n{r.stdout[-2000:]}{r.stderr[-2000:]}'
''')
md("## 5. Koşum yardımcısı\nHer koşum `kosum.py` ile sarmalanır: run klasörü, log, kalp atışı ve `.done` damgası. Eğitim süresi ve tepe bellek `metrics.json` dosyasında **zorunlu** anahtarlardır. Damgası `rc=0` olan koşum atlanır. Yarım kalan ya da başarısız koşumun klasörü `runs_kesik/<id>_kesikN` altına taşınır (kapı hesabına karışmaz) ve koşum aynı `ckpt/<id>` klasöründen devam eder.")
code('''
import glob, shutil
KUYRUK = 'h02-p2-split'

def damga(run_id):
    p = f'{WS}/runs/{run_id}/.done'
    return json.load(open(p)) if os.path.exists(p) else None

PLAN = [('H02_P2', 'P2', 42, 3, 2), ('baseline_kisa', 'P1', 42, 3, 2),
        ('H02_P2', 'P2', 1234, 3, 2), ('baseline_kisa', 'P1', 1234, 3, 2),
        ('H02_P2', 'P2', 42, 300, 3), ('H02_P2', 'P2', 1234, 300, 3), ('H02_P2', 'P2', 2020, 300, 3)]

def run_adi(varyant, seed, asama):
    return f"{varyant}_{ {2: 'onucus', 3: 'tam'}[asama] }_s{seed}"

def ckpt_durumu(run_id):
    p = f'{WS}/ckpt/{run_id}/SASRec-last.pth'
    if not os.path.exists(p):
        return 'başlanmamış, sıfırdan başlayacak'
    ck = torch.load(p, map_location='cpu')
    if ck['finished']:
        return f"eğitim bitmiş ({ck['epoch'] + 1} epoch), yalnız değerlendirme yapılacak"
    return (f"epoch {ck['epoch'] + 1} bitmiş, epoch {ck['epoch'] + 2}'den DEVAM edecek "
            f"(en iyi epoch {ck['best_epoch'] + 1 if ck['best_epoch'] is not None else '-'}, "
            f"en iyi valid {ck['best_valid_score']:.4f})")

def durum():
    for varyant, _, seed, _, asama in PLAN:
        r = run_adi(varyant, seed, asama)
        d = damga(r)
        print(f'{r:<28}', 'BİTMİŞ (rc=0), atlanacak' if d and d.get('rc') == 0 else ckpt_durumu(r))

def kos(varyant, protokol, seed, epochs, asama):
    ad = {2: 'onucus', 3: 'tam'}[asama]
    run_id = run_adi(varyant, seed, asama)
    d = damga(run_id)
    if d and d.get('rc') == 0:
        print(f'{run_id}: bitmiş (rc=0), atlanıyor'); return d
    print(f'{run_id}: {ckpt_durumu(run_id)}')
    if os.path.exists(f'{WS}/runs/{run_id}'):
        # runs/ dışına alınır: beklenti_kontrol.py yalnız runs/ altını okur, kesik koşum kapıya karışmaz
        os.makedirs(f'{WS}/runs_kesik', exist_ok=True)
        n = len(glob.glob(f'{WS}/runs_kesik/{run_id}_kesik*')) + 1
        shutil.move(f'{WS}/runs/{run_id}', f'{WS}/runs_kesik/{run_id}_kesik{n}')
        print(f'{run_id}: yarım/başarısız koşum runs_kesik/{run_id}_kesik{n} altına alındı; ckpt\\'tan devam')
    komut = [sys.executable, f'{WS}/scripts/kosum.py', '--kok', WS, '--varyant', varyant, '--seed', str(seed),
             '--hipotez', 'H02', '--kuyruk', KUYRUK, '--asama', str(asama), '--run-id', run_id, '--gpu-zorunlu',
             '--etiket', f'H02 {ad} T4 {epochs} epoch', '--zorunlu-anahtar', 'epoch_sure_sn', 'tepe_bellek_mb', '--',
             sys.executable, f'{WS}/scripts/h02_egit.py', '--ws', WS, '--protokol', protokol, '--seed', str(seed),
             '--epochs', str(epochs), '--ckpt-dir', f'{WS}/ckpt/{run_id}', '--out-dir', '{RUN_DIR}', '--gpu-zorunlu']
    subprocess.run(komut)
    log = f'{WS}/runs/{run_id}/stdout.log'
    if os.path.exists(log):
        satirlar = [s for s in open(log, encoding='utf-8', errors='replace') if s.startswith('[h02]')]
        print(''.join(satirlar[-4:]))
    d = damga(run_id)
    print(f'{run_id}: rc={d and d.get("rc")}')
    return d

def kapi(asama):
    r = subprocess.run([sys.executable, f'{WS}/scripts/beklenti_kontrol.py', '--kok', WS, '--kuyruk', KUYRUK,
                        '--asama', str(asama)], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-1000:])
    rapor = f'{WS}/sonuclar/beklenti-{KUYRUK}-asama{asama}.md'
    if os.path.exists(rapor):
        print(open(rapor, encoding='utf-8').read())
    return r.returncode
''')
md("## 5b. Devam durumu\nHer koşumun durumu: bitmiş (atlanır), kaldığı epoch'tan devam edecek ya da sıfırdan başlayacak. Kayıt her epoch sonunda Drive'a yazılır; kesilme bir epoch'un ortasındaysa yalnızca o epoch baştan koşar.")
code('''
durum()
''')
md("## 6. Aşama 2: ön-uçuş\nH02_P2 ve baseline_kisa (P1), seed 42 ve 1234, 3'er epoch. Ardından kart kapısı gelir: `beklenti_kontrol.py` 0 (GEÇTİ) ya da 1 (UYARI) dönmeli, ayrıca **bütçe kuralı (kill 4)** sağlanmalı: H02 epoch süresi ≤ 105 s. Kapı geçmezse defter durur. Tam aşama başlamaz ve karar sizindir.")
code('''
for seed in [42, 1234]:
    kos('H02_P2', 'P2', seed, 3, asama=2)
    kos('baseline_kisa', 'P1', seed, 3, asama=2)

rc = kapi(2)
h02_epoch = [damga(f'H02_P2_onucus_s{s}')['metrics']['epoch_sure_sn'] for s in [42, 1234]]
print('H02 ön-uçuş epoch süresi (s):', h02_epoch, '| bütçe sınırı 105 s (kart kill 4)')
assert rc in (0, 1), f'DUR: aşama 2 kapısı GEÇMEDİ (rc={rc}). Tam aşama başlatılmadı; raporu Claude\\'a verin.'
assert max(h02_epoch) <= 105, 'DUR: bütçe kapısı (kill 4) ihlali, epoch > 105 s. Tam aşama başlatılmadı; kullanıcı kararı gerekir.'
print('Aşama 2 kapısı GEÇTİ, tam aşamaya geçiliyor.')
''')
md("## 7. Aşama 3: tam eğitim\nH02_P2, seed 42, 1234 ve 2020; en fazla 300 epoch, P2 valid üzerinde erken durdurma (10). Oturum koparsa `Tümünü çalıştır` deyin, kalan epoch'tan devam eder.")
code('''
for seed in [42, 1234, 2020]:
    kos('H02_P2', 'P2', seed, 300, asama=3)
rc3 = kapi(3)
print('Aşama 3 kapısı rc =', rc3, '(0 GEÇTİ · 1 UYARI · 2 İHLAL)')
''')
md("## 8. Özet (bilgi amaçlı)\nKartın bulgu kuralı (5) ve İNCELE eşikleri burada **bilgi amaçlı** hesaplanır. Resmî karar, sonuçlar yerelde içe aktarıldıktan sonra kartın Sonuç bölümüne yazılır. P1 valid değerleri `baseline_ithal_s*` koşumlarından alınır (0.1419 / 0.1440 / 0.1420).")
code('''
import statistics as st
P1 = {42: 0.1419, 1234: 0.1440, 2020: 0.1420}
satir = []
for s in [42, 1234, 2020]:
    d = damga(f'H02_P2_tam_s{s}')
    if not (d and d.get('rc') == 0):
        print(f'seed {s}: tam koşum yok/başarısız'); continue
    m = d['metrics']
    satir.append((s, m['val_ndcg@10'], m['val_ndcg@10_kullanici_ort'], m['en_iyi_epoch'], m['toplam_epoch'], m['epoch_sure_sn']))
    print(f"seed {s}: val NDCG@10 P2 {m['val_ndcg@10']:.4f} (kullanıcı-ort {m['val_ndcg@10_kullanici_ort']:.4f}) | P1 {P1[s]:.4f} | "
          f"en iyi/toplam epoch {m['en_iyi_epoch']}/{m['toplam_epoch']} | {m['epoch_sure_sn']} s/epoch | devam {m['devam_sayisi']}")
if len(satir) == 3:
    p2 = [x[1] for x in satir]; delta = st.mean(p2) - st.mean(P1.values())
    sinif = ('bölme etkisi saptanmadı (≥0.01 iddiası ÇÜRÜDÜ)' if abs(delta) < 0.003 else
             'küçük etki (iddia çürüdü, etki var)' if abs(delta) < 0.01 else 'iddia TUTTU (|Δ| ≥ 0.01)')
    print(f'\\nP2 ort {st.mean(p2):.4f} ± {st.stdev(p2):.4f} | P1 ort {st.mean(P1.values()):.4f} | Δ = {delta:+.4f} -> {sinif}')
    if st.mean(p2) > 0.1726 or max(p2) > 0.20 or min(p2) < 0.02:
        print('UYARI: İNCELE eşiği aşıldı (kart: >P1+0.03, >0.20 ya da <0.02)')
''')
md("## 9. Sonuçları paketle\n`runs/` (checkpoint'ler hariç), kapı raporları ve kilit dosyası `h02-sonuc.zip` olarak indirilir. Bu dosyayı `deney_workspace/8-2-.../sonuclar/` klasörüne koyun.")
code('''
out = f'{KOK}/h02-sonuc.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for kok_dir in ['runs', 'runs_kesik', 'sonuclar', 'env']:
        for p in glob.glob(f'{WS}/{kok_dir}/**/*', recursive=True) + glob.glob(f'{WS}/{kok_dir}/**/.*', recursive=True):
            rel = os.path.relpath(p, WS)
            if os.path.isfile(p) and '/ckpt/' not in p and '/log_tensorboard/' not in p and not p.endswith('.pth'):
                z.write(p, rel)
print('Paket:', out, f'({os.path.getsize(out)/2**20:.1f} MB)')
from google.colab import files
files.download(out)
''')

nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
      'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 0}
for c in nb['cells']:
    c['source'] = c['source'].splitlines(keepends=True)
(WS / 'colab' / 'h02-p2-bolme.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print('yazıldı:', zp, WS / 'colab' / 'h02-p2-bolme.ipynb')
print(json.dumps(sha, indent=1))
