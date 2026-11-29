"""H04 Colab paketini (zip) ve A100 defterini üretir. Kullanım: python h04_defter_yap.py <WS>

Yapı colab/h03-len200-a100.ipynb'yi izler (h03_defter_yap.py). Farklar (kart H04 + orkestratör görevi):
  - aşama 1 yerelde koşulur; defter yalnız yerel aşama 1 kapı raporunu (pakette) doğrular,
  - aşama 2 ve 3 SIRALI (paralel = 1), eşzamanlı zamanlayıcı yok,
  - K4 süre kapısı (≤ 80 s/epoch), K5 ortam eşliği BAYRAĞI, K7 kümülatif bütçe 8.0 sa → DUR,
  - devam GRU4Rec-last.pth / SASRec-last.pth'den; yarım run runs_kesik/'e; .done yalnız kosum.py yazar,
  - replikasyon kapısı defterde KOŞULMAZ (yerelde scratch kökte, kart §Replikasyon kapısı).
Ortam değişkeni H04_DEFTER_SINAMA=1 yalnız yerel CPU sınaması içindir (Colab'da ayarlanmaz).
"""
import hashlib, json, sys, zipfile
from pathlib import Path

WS = Path(sys.argv[1]).resolve()
PAKET = ['scripts/h04_egit.py', 'scripts/kosum.py', 'scripts/split_dogrula.py', 'scripts/veri_hazirla.py',
         'scripts/beklenti_kontrol.py', 'data/splits/ml-1m_P1_LOO.json', 'kuyruk/h04-gru4rec.beklenti.json',
         'varyantlar/H04_gru4rec/override.yaml', 'varyantlar/H04_gru4rec/README.md',
         'varyantlar/H04ref_SASRec/override.yaml', 'varyantlar/H04ref_SASRec/README.md',
         'sonuclar/beklenti-h04-gru4rec-asama1.md', 'sonuclar/h04-k2-duman.json']
sha = {p: hashlib.sha256((WS / p).read_bytes()).hexdigest() for p in PAKET}
ZIP_SHA = hashlib.sha256((WS / 'data/raw/grouplens_ml-1m.zip').read_bytes()).hexdigest()
DEFTER = 'h04-gru4rec-a100.ipynb'
zp = WS / 'colab' / 'h04-paket.zip'

cells = []
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})

md('''
# H04: ikinci model GRU4Rec (RecBole 1.2.1 varsayılanları), Colab A100

Kart: `hipotezler/H04.md` (BULGU kartı, KULLANICI ONAYI 2026-10-14 B1). Tek değişken: `model: SASRec → GRU4Rec`. Bölme (P1 LOO, valid 6,040 kullanıcı), veri, L=50, batch 2048, erken durdurma (valid full NDCG@10, sabır 10, en çok 300 epoch) `baseline_L50` ile aynı. **Test kümesi hiç değerlendirilmez**; `metrics.json` dosyasına yalnızca `val_*` yazılır.

**Kollar**
- `H04_gru4rec`: GRU4Rec (embedding 64, hidden 128, 1 katman, dropout 0.3, CE). Seed 42, 1234, 2020.
- `H04ref_SASRec`: SASRec, `baseline_L50` ile birebir aynı. **Yalnız ön-uçuşta** ortam eşliği kontrolü (K5). Tam aşamada koşmaz.

**Sayısal yol:** TF32 kapalı (matmul **ve** cuDNN; cuDNN'in GRU'su TF32 kullanabilir), AMP kapalı, deterministik algoritmalar açık. Her koşum torch/CUDA/GPU adını damgalar.

| Aşama | Ne | Süre (A100, kartın tahmini, ölçülmedi) |
|---|---|---|
| 1 · Duman | yerelde yapıldı (CPU); defter yalnız raporu doğrular | 0 |
| 2 · Ön-uçuş | `H04_gru4rec` s42 ve s1234 × 3 epoch, `H04ref_SASRec` s42 × 3 epoch, **sıralı** | ≈0.15 sa (≈10–15 dk) |
| 3 · Tam | `H04_gru4rec` × 3 seed, **sıralı** (biri bitince öteki) | merkez ≈2.8 sa, aralık 0.9–6.3 sa |

**Kapılar (betikle, `beklenti_kontrol.py`):**
- **K4 süre kapısı:** ön-uçuşta `epoch_sure_sn` > 80 s ise tam aşama başlamaz (sizin kararınız gerekir).
- **K5 ortam eşliği:** `H04ref_SASRec` 3 epoch değeri 0.1092 ± 0.003 dışında ise **ORTAM FARKI bayrağı** yazılır; bu DUR değildir, defter bayrakla devam eder.
- **K7 bütçe:** H04'ün kümülatif A100 süresi 8.0 saati geçerse çalışan koşum durdurulur ve defter DURUR (sizin kararınız gerekir).
- Başka her İHLAL defteri durdurur.

**Başlamadan önce**
1. `h04-paket.zip` dosyasını Google Drive'da **`MyDrive/yzl516_h04/`** klasörüne yükleyin (klasörü siz açın).
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → A100 GPU`. Ardından `Tümünü çalıştır`. İlk hücre A100 değilse durur.
3. Tarayıcı sekmesini açık tutun.

**Oturum koparsa** defteri yeniden açıp `Tümünü çalıştır` deyin, baştan başlamaz:
- Bitmiş koşumlar (`.done` rc=0) atlanır.
- Yarım koşumun klasörü `runs_kesik/<id>_kesikN` altına taşınır; koşum `ckpt/<id>/GRU4Rec-last.pth` kaydından, kaldığı epoch'tan sürer (model, optimizer, erken durdurma sayacı, bütün RNG durumları).
- Hücreyi elle durdurursanız (■) çalışan koşum da durdurulur (`.done` rc=130); yeniden çalıştırınca kaldığı epoch'tan sürer.
- `.done` dosyalarına **elle dokunmayın** (yalnız `kosum.py` yazar).

**Bitince** son hücre `h04-sonuc.zip` dosyasını indirir (Drive'da da durur). Dosyayı `deney_workspace/8-2-.../sonuclar/` klasörüne koyun. Replikasyon kapısı ve merdiven değerlendirmesi yerelde yapılır.
''')
code('''
import os, sys, json, time, platform, subprocess, signal
import torch
SINAMA = os.environ.get('H04_DEFTER_SINAMA') == '1'  # YALNIZ yerel CPU sınaması; Colab'da hiçbir zaman ayarlanmaz
print('Python', platform.python_version(), '| PyTorch', torch.__version__, '| CUDA', torch.version.cuda)
print('torch.cuda.is_available() =', torch.cuda.is_available())
if SINAMA:
    GPU_ADI, GPU_GB = 'cpu (yerel sinama)', 0.0
    print('*** YEREL SINAMA KİPİ: GPU denetimi atlandı; sonuçlar kart sayısı değildir ***')
else:
    assert torch.cuda.is_available(), 'DUR: GPU YOK. Çalışma zamanı türünü A100 GPU yapın ve yeniden başlatın.'
    GPU_ADI = torch.cuda.get_device_name(0)
    GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
    assert 'A100' in GPU_ADI, f'DUR: bu defter yalnız A100 içindir, gelen GPU: {GPU_ADI}. Çalışma zamanı türünü A100 yapın.'
ORTAM = {'zaman': time.strftime('%Y-%m-%dT%H:%M:%S'), 'gpu_adi': GPU_ADI, 'gpu_gb': round(GPU_GB, 1),
         'torch': torch.__version__, 'cuda': torch.version.cuda,
         'cudnn': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
         'python': platform.python_version(), 'makine': platform.node(), 'sinama': SINAMA}
print(json.dumps(ORTAM, ensure_ascii=False))
if not SINAMA:
    print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'],
                         capture_output=True, text=True).stdout)
''')
md("## 1. Drive ve paket\nÇalışma alanı (`WS`) Drive'da tutulur; koşumlar, checkpoint'ler ve kapı raporları oturum kopsa da kaybolmaz. Paketteki her dosyanın sha256 değeri yerelde mühürlenen değerle karşılaştırılır. Oturumun GPU damgası `sonuclar/h04-ortam.jsonl` dosyasına eklenir.")
code(f'''
import zipfile, hashlib, glob, shutil
if SINAMA:
    KOK = os.environ['H04_SINAMA_KOK']
else:
    from google.colab import drive
    drive.mount('/content/drive')
    KOK = '/content/drive/MyDrive/yzl516_h04'
WS = f'{{KOK}}/ws'
PAKET_ZIP = f'{{KOK}}/h04-paket.zip'
PAKET_SHA = {json.dumps(sha, indent=4)}

assert os.path.exists(PAKET_ZIP), f'{{PAKET_ZIP}} yok: h04-paket.zip dosyasını Drive\\'da MyDrive/yzl516_h04/ altına yükleyin.'
os.makedirs(WS, exist_ok=True)
with zipfile.ZipFile(PAKET_ZIP) as z:
    for ad in PAKET_SHA:
        z.extract(ad, WS)
for p, h in PAKET_SHA.items():
    assert hashlib.sha256(open(f'{{WS}}/{{p}}', 'rb').read()).hexdigest() == h, f'{{p}} sha256 uyuşmuyor: paket bozuk ya da eski.'
os.makedirs(f'{{WS}}/sonuclar', exist_ok=True)
with open(f'{{WS}}/sonuclar/h04-ortam.jsonl', 'a', encoding='utf-8') as f:
    f.write(json.dumps(ORTAM, ensure_ascii=False) + '\\n')
print('Paket doğrulandı:', len(PAKET_SHA), 'dosya ->', WS)
''')
md("## 2. Kurulum\nH03 defteriyle aynı kurulum: RecBole 1.2.1 `--no-deps`, bağımlılıklar ayrıca. Sürümler `env/requirements-colab-h04.lock` dosyasına yazılır.")
code('''
if not SINAMA:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'recbole==1.2.1'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ray[tune]', 'colorlog==4.7.2', 'colorama==0.4.4',
                    'thop', 'tabulate', 'texttable', 'psutil'], check=True)
os.makedirs(f'{WS}/env', exist_ok=True)
LOCK = f'{WS}/env/requirements-colab-h04.lock'
dondur = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True).stdout
open(LOCK, 'w').write(f'# {ORTAM["zaman"]} {GPU_ADI} torch {torch.__version__} cuda {torch.version.cuda}\\n' + dondur)
print('\\n'.join(s for s in dondur.splitlines() if s.lower().split('==')[0] in ('recbole', 'torch', 'numpy', 'pandas', 'scipy')))
''')
md('''
## 2b. Uyumluluk yamaları

H03 defterindeki yamaların aynısı: NumPy 2'de kaldırılan `np.float_` gibi adlar geri eklenir; PyTorch ≥ 2.6'da `torch.load` kendi checkpoint'lerimiz için `weights_only=False` ile çağrılır. Koşucu (`scripts/h04_egit.py`) ve bölme doğrulaması aynı yamayı kendi içinde uygular; hücrenin sonundaki denetim bunu ayrı bir süreçte sınar.
''')
code('''
import functools
import numpy as np
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name, alias in [('float_', np.float64), ('complex_', np.complex128), ('unicode_', np.str_), ('bool8', np.bool_)]:
    if not hasattr(np, name):
        setattr(np, name, alias)
torch.load = functools.partial(torch.load, weights_only=False)
import recbole
print('NumPy', np.__version__, '| RecBole', recbole.__version__)
assert recbole.__version__ == '1.2.1', f'DUR: RecBole {recbole.__version__} (1.2.1 olmalı)'
r = subprocess.run([sys.executable, '-I', '-c',
    'import runpy, sys; sys.argv = ["x"]; '
    f'g = runpy.run_path("{WS}/scripts/split_dogrula.py", run_name="yama_denetimi"); '
    'from recbole.config import Config; print("alt süreç: RecBole Config içe aktarıldı")'],
    capture_output=True, text=True)
print(r.stdout.strip() or r.stderr[-1500:])
assert r.returncode == 0, 'DUR: alt süreçte NumPy 2 yaması çalışmadı (yukarıdaki hata).'
''')
md("## 3. Veri (K1)\nHam veri GroupLens'ten indirilir ve baseline'daki dönüşümle `ml-1m.inter` dosyasına çevrilir. `ml-1m.inter` sha256 değeri baseline verisiyle birebir aynı olmalı (`e943abb9…`), değilse defter durur. İndirilen zip'in sha256'sı da yerel kopyayla karşılaştırılır (bilgi; belirleyici olan `ml-1m.inter`).")
code(f'''
import urllib.request
INTER = f'{{WS}}/data/ml-1m/ml-1m.inter'
BEKLENEN = 'e943abb91013a54c385828fdf5ab4ce49e957ca3a772adb30cde2a7d5539b389'
ZIP_BEKLENEN = '{ZIP_SHA}'
HAM = f'{{KOK}}/ham' if SINAMA else '/content/h04_ham'
os.makedirs(HAM, exist_ok=True)
def sha_dosya(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()
if not (os.path.exists(INTER) and sha_dosya(INTER) == BEKLENEN):
    zp_ = f'{{HAM}}/ml-1m.zip'
    if not os.path.exists(zp_):
        urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', zp_)
    zs = sha_dosya(zp_)
    print('GroupLens zip sha256', zs, '(yerel kopyayla', 'AYNI)' if zs == ZIP_BEKLENEN else 'FARKLI — bilgi; belirleyici ml-1m.inter)')
    with zipfile.ZipFile(zp_) as z:
        z.extractall(HAM)
    os.makedirs(os.path.dirname(INTER), exist_ok=True)
    with open(f'{{HAM}}/ml-1m/ratings.dat', encoding='latin-1') as f, open(INTER, 'w') as o:
        o.write('user_id:token\\titem_id:token\\trating:float\\ttimestamp:float\\n')
        for line in f.read().splitlines():
            o.write('\\t'.join(line.split('::')) + '\\n')
h = sha_dosya(INTER)
assert h == BEKLENEN, f'DUR (K1): veri dosyası baseline ile AYNI DEĞİL ({{h}}).'
print('K1 veri: ml-1m.inter sha256 baseline ile birebir aynı:', INTER)
''')
md("## 4. Bölme doğrulaması (K1)\nRecBole'un bu ortamda ürettiği P1 (LOO) bölmesi kayıtlı parmak iziyle birebir aynı olmalı. Hedef sayıları (982,089 / 6,040 / 6,040) ve sızıntı (0) her koşumda koşucu tarafından ayrıca denetlenir (tutmazsa rc 8 / 4).")
code('''
r = subprocess.run([sys.executable, '-I', f'{WS}/scripts/split_dogrula.py', '--ws', WS, '--protokol', 'P1_LOO'],
                   capture_output=True, text=True)
print('P1_LOO rc =', r.returncode, '| aynı =', '"ayni": true' in r.stdout)
assert r.returncode == 0, f'DUR (K1): P1 bölmesi kayıtlı parmak iziyle aynı değil.\\n{r.stdout[-2000:]}{r.stderr[-2000:]}'
''')
md('''
## 5. Koşum yardımcısı (sıralı) ve bütçe sayacı

Her koşum `kosum.py` ile sarmalanır: run klasörü, log, kalp atışı, `.done` damgası. `metrics.json`'da `epoch_sure_sn`, `epoch_egitim_sn`, `egitim_sure_sn`, `tepe_bellek_mb`, `param_sayisi` **zorunlu**. Canlı erken durdurma (`--kural`): NaN/inf, 3. epoch'tan sonra şans düzeyi (val NDCG@10 < 0.005), 30 dk ilerleme yok.

- `.done` rc=0 olan koşum atlanır. Kalp atışı 90 sn'den yeniyse koşum hâlâ yaşıyordur, ikinci kopya başlatılmaz.
- Yarım ya da başarısız koşumun klasörü `runs_kesik/<id>_kesikN` altına taşınır, koşum aynı `ckpt/<id>`'den devam eder.
- **K7 bütçe sayacı:** `runs/` ve `runs_kesik/` altındaki bütün H04 koşumlarının duvar süresi (`.done` → `sure_sn`, damgasızsa son kalp atışı) toplanır. 8.0 saati geçerse çalışan koşuma kesme sinyali gönderilir (`kosum.py` rc=130 damgalar) ve defter DURUR.
''')
code('''
import yaml
from IPython.display import clear_output

KUYRUK = 'h04-gru4rec'
ASAMA_AD = {1: 'duman', 2: 'onucus', 3: 'tam'}
MODEL = {v: yaml.safe_load(open(f'{WS}/varyantlar/{v}/override.yaml'))['model'] for v in ['H04_gru4rec', 'H04ref_SASRec']}
assert MODEL == {'H04_gru4rec': 'GRU4Rec', 'H04ref_SASRec': 'SASRec'}, MODEL
BUTCE_SA = 8.0          # kart K7; değiştirmek kullanıcı kararıdır ve kayda geçer
EPOCH_SINIRI_SN = 80    # kart K4 (beklenti aşama 2 ikincil_aralik)
PARAM_BEKLENEN = {'GRU4Rec': 319232, 'SASRec': 340544}
KURAL = {'nan_kes': True, 'min_adim': 2, 'alt_sinir': {'val_ndcg@10': 0.005}, 'sabit_sn': 1800, 'ilerleme_zorunlu_sn': 1800}
ZORUNLU = ['epoch_sure_sn', 'epoch_egitim_sn', 'egitim_sure_sn', 'tepe_bellek_mb', 'param_sayisi']
SINAMA_ADIM = int(os.environ.get('H04_SINAMA_ADIM', '5')) if SINAMA else 0
SINAMA_TAM_EPOCH = int(os.environ.get('H04_SINAMA_TAM_EPOCH', '2')) if SINAMA else None
if SINAMA:
    BUTCE_SA = float(os.environ.get('H04_SINAMA_BUTCE_SA', BUTCE_SA))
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

def ckpt_durumu(run_id, model):
    p = f'{WS}/ckpt/{run_id}/{model}-last.pth'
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
    sat = [s for s in open(log, encoding='utf-8', errors='replace') if s.startswith('[h04] epoch')]
    if not sat:
        return 'veri hazırlanıyor / ilk epoch'
    e = json.loads(sat[-1].split('epoch', 1)[1])
    return f"epoch {e['epoch'] + 1} | valid {e.get('valid_ndcg@10', float('nan')):.4f} | {e['egitim_sn'] + e.get('valid_sn', 0):.0f} s/epoch"

def h04_sure_sa():
    """K7: runs/ ve runs_kesik/ altındaki bütün H04 koşumlarının duvar süresi (saat)."""
    top = 0.0
    for d in glob.glob(f'{WS}/runs/*/') + glob.glob(f'{WS}/runs_kesik/*/'):
        try:
            if json.load(open(f'{d}config.json')).get('hipotez') != 'H04':
                continue
        except (OSError, ValueError):
            continue
        if os.path.exists(f'{d}.done'):
            top += float(json.load(open(f'{d}.done')).get('sure_sn') or 0)
        elif os.path.exists(f'{d}.heartbeat'):
            try:
                top += float(json.load(open(f'{d}.heartbeat')).get('gecen_sn') or 0)
            except ValueError:
                pass
    return top / 3600

def hazirla(varyant, seed, epochs, asama):
    run_id = run_adi(varyant, seed, asama)
    model = MODEL[varyant]
    print(f'{run_id}: {ckpt_durumu(run_id, model)}')
    if os.path.exists(f'{WS}/runs/{run_id}'):
        os.makedirs(f'{WS}/runs_kesik', exist_ok=True)
        n = len(glob.glob(f'{WS}/runs_kesik/{run_id}_kesik*')) + 1
        shutil.move(f'{WS}/runs/{run_id}', f'{WS}/runs_kesik/{run_id}_kesik{n}')
        print(f'{run_id}: yarım/başarısız koşum runs_kesik/{run_id}_kesik{n} altına alındı; ckpt\\'tan devam')
    gpu = [] if SINAMA else ['--gpu-zorunlu']
    ebeveyn = ['--ebeveyn', f'baseline_L50_tam_s{seed}'] if (asama == 3 and varyant == 'H04_gru4rec') else []
    sinama = ['--adim-siniri', str(SINAMA_ADIM)] if SINAMA_ADIM else []
    return run_id, [
        sys.executable, f'{WS}/scripts/kosum.py', '--kok', WS, '--varyant', varyant, '--seed', str(seed),
        '--hipotez', 'H04', '--kuyruk', KUYRUK, '--asama', str(asama), '--run-id', run_id, *gpu, *ebeveyn,
        '--etiket', f'H04 {ASAMA_AD[asama]} {GPU_ADI} {model} L=50 {epochs} epoch paralel=1' + (' SINAMA' if SINAMA else ''),
        '--zorunlu-anahtar', *ZORUNLU, '--kural', json.dumps(KURAL), '--',
        sys.executable, f'{WS}/scripts/h04_egit.py', '--ws', WS, '--model', model, '--seed', str(seed),
        '--epochs', str(epochs), '--ckpt-dir', f'{WS}/ckpt/{run_id}', '--out-dir', '{RUN_DIR}', *gpu,
        '--paralel', '1', *sinama]

def butce_dur(mesaj):
    raise RuntimeError(f'DUR (K7): {mesaj}. H04 kümülatif A100 süresi {h04_sure_sa():.2f} sa > {BUTCE_SA} sa. '
                       'Tam aşama kullanıcı kararı olmadan sürdürülmez; durumu Claude\\'a bildirin.')

def kos_sirali(isler, asama):
    """isler: [(varyant, seed, epochs)] — TEK TEK, sırayla (paralel = 1)."""
    for v, s, e in isler:
        rid = run_adi(v, s, asama)
        if bitti(rid):
            print(f'{rid}: bitmiş (rc=0), atlanıyor')
            continue
        if canli(rid):
            raise RuntimeError(f'{rid} hâlâ çalışıyor (kalp atışı taze). Önceki hücre arka planda sürüyor olabilir: '
                               'Çalışma zamanı → Oturumu yeniden başlat, sonra Tümünü çalıştır.')
        if h04_sure_sa() > BUTCE_SA:
            butce_dur(f'{rid} başlatılmadı')
        rid, komut = hazirla(v, s, e, asama)
        f = open(f'{WS}/logs/{rid}.kosum.log', 'a')
        p = subprocess.Popen(komut, stdout=f, stderr=subprocess.STDOUT)
        t0, son = time.time(), 0
        print(f'{rid}: BAŞLADI ({time.strftime("%H:%M:%S")})')
        try:
            while p.poll() is None:
                time.sleep(15)
                if h04_sure_sa() > BUTCE_SA and p.poll() is None and not damga(rid):
                    p.send_signal(signal.SIGINT)  # kosum.py çocuğu durdurur ve .done rc=130 yazar
                    try:
                        p.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    f.close()
                    d = damga(rid)
                    butce_dur(f'{rid} durduruldu (damga rc={d and d.get("rc")}; ckpt\\'tan devam edebilir)')
                if time.time() - son > 60:
                    son = time.time()
                    clear_output(wait=True)
                    print(time.strftime('%H:%M:%S'), f'| {rid} {(time.time() - t0) / 60:6.1f} dk | {son_epoch(rid)} '
                          f'| H04 kümülatif {h04_sure_sa():.2f} / {BUTCE_SA} sa')
        except KeyboardInterrupt:
            p.send_signal(signal.SIGINT)
            try:
                p.wait(timeout=180)
            except subprocess.TimeoutExpired:
                p.kill()
            f.close()
            print('Durduruldu. Koşum rc=130 damgalandı; yeniden çalıştırınca son epoch kaydından sürer.')
            raise
        f.close()
        d = damga(rid); rc = d and d.get('rc')
        print(f'{rid}: rc={rc}', '' if rc == 0 else f'(log: runs/{rid}/stdout.log, logs/{rid}.kosum.log)')
        if rc != 0:
            raise RuntimeError(f'DUR: {rid} başarısız (rc={rc}). runs/{rid}/stdout.log dosyasını Claude\\'a verin.')

def kapi(asama):
    r = subprocess.run([sys.executable, f'{WS}/scripts/beklenti_kontrol.py', '--kok', WS, '--kuyruk', KUYRUK,
                        '--asama', str(asama)], capture_output=True, text=True)
    rapor = f'{WS}/sonuclar/beklenti-{KUYRUK}-asama{asama}.md'
    metin = open(rapor, encoding='utf-8').read() if os.path.exists(rapor) else r.stdout[-3000:] + r.stderr[-1000:]
    print(metin)
    return r.returncode, metin

def ihlaller(metin):
    return [s for s in metin.splitlines() if s.startswith('| 🔴')]

PLAN = ([('H04_gru4rec', 42, 3, 2), ('H04_gru4rec', 1234, 3, 2), ('H04ref_SASRec', 42, 3, 2)]
        + [('H04_gru4rec', s, SINAMA_TAM_EPOCH or 300, 3) for s in [42, 1234, 2020]])
print(f'Plan: {len(PLAN)} koşum, sıralı. Bütçe {BUTCE_SA} sa; şu ana kadar H04 {h04_sure_sa():.2f} sa.')
''')
md("## 6. Devam durumu\nHer koşum: bitmiş (atlanır), kaldığı epoch'tan devam edecek ya da sıfırdan başlayacak.")
code('''
for v, s, e, a in PLAN:
    rid = run_adi(v, s, a)
    print(f'{rid:<28}', 'BİTMİŞ (rc=0), atlanacak' if bitti(rid) else ('ÇALIŞIYOR (kalp atışı taze)' if canli(rid) else ckpt_durumu(rid, MODEL[v])))
print(f'H04 kümülatif süre: {h04_sure_sa():.2f} / {BUTCE_SA} sa')
''')
md("## 7. Aşama 1 (yerelde yapıldı): rapor denetimi\nAşama 1 duman kartın gereği yerel CPU'da koşuldu (`H04_gru4rec_duman_s2020`, `H04ref_SASRec_duman_s2020`). Kapı raporu ve K2 config denetimi pakettedir; ikisi de GEÇTİ değilse defter durur.")
code('''
r1 = open(f'{WS}/sonuclar/beklenti-{KUYRUK}-asama1.md', encoding='utf-8').read()
k2 = json.load(open(f'{WS}/sonuclar/h04-k2-duman.json', encoding='utf-8'))
print(r1.splitlines()[0]); print('K2:', k2['karar'], '| param', k2['param_sayisi'])
assert '→ **GEÇTİ' in r1.splitlines()[0], 'DUR: yerel aşama 1 kapısı GEÇTİ değil.'
assert k2['karar'] == 'GEÇTİ', 'DUR: K2 config/param denetimi GEÇTİ değil.'
''')
md('''
## 8. Aşama 2: ön-uçuş (sıralı)
`H04_gru4rec` s42 ve s1234, `H04ref_SASRec` s42; 3'er epoch, **tek tek**. Kapı:
- **K4:** `epoch_sure_sn` ≤ 80 s (değilse tam aşama başlamaz, sizin kararınız). val NDCG@10 ∈ [0.04, 0.16]. İki seed bit-bit aynı olmamalı.
- **K5:** `H04ref_SASRec` ∈ [0.1062, 0.1122]; dışındaysa **ORTAM FARKI** bayrağı (DUR değil).
- `param_sayisi` 319,232 (GRU4Rec), TF32/AMP kapalı, GPU A100.
''')
code('''
kos_sirali([(v, s, e) for v, s, e, a in PLAN if a == 2], asama=2)
rc2, rapor2 = kapi(2)
ih = ihlaller(rapor2)
k5 = [s for s in ih if '| aralik |' in s and 'H04ref_SASRec' in s]
diger = [s for s in ih if s not in k5]
K5_ORTAM_FARKI = bool(k5)
M2 = {(v, s): damga(run_adi(v, s, 2))['metrics'] for v, s, e, a in PLAN if a == 2}
denetim = []
for (v, s), m in M2.items():
    if m['param_sayisi'] != PARAM_BEKLENEN[MODEL[v]]:
        denetim.append(f'{v}/s{s} param_sayisi {m["param_sayisi"]} ≠ {PARAM_BEKLENEN[MODEL[v]]} (K2 İNCELE)')
    if m['tf32_matmul'] or m['tf32_cudnn'] or m['amp']:
        denetim.append(f'{v}/s{s} TF32/AMP açık: matmul {m["tf32_matmul"]} cudnn {m["tf32_cudnn"]} amp {m["amp"]}')
    if not SINAMA and 'A100' not in str(m.get('gpu_adi')):
        denetim.append(f'{v}/s{s} GPU {m.get("gpu_adi")} (A100 değil)')
    if m['paralel_kosum'] != 1:
        denetim.append(f'{v}/s{s} paralel {m["paralel_kosum"]} (ön-uçuş sıralı olmalı)')
for (v, s), m in M2.items():
    print(f'{v}/s{s}: val {m["val_ndcg@10"]:.4f} | {m["epoch_sure_sn"]:.1f} s/epoch (eğitim {m["epoch_egitim_sn"]:.1f}) '
          f'| tepe {m["tepe_bellek_mb"]} MB | param {m["param_sayisi"]:,} | {m["cihaz"]}')
g_ep = sum(M2[('H04_gru4rec', s)]['epoch_sure_sn'] for s in [42, 1234]) / 2
kullanilan = h04_sure_sa()
tahmin = {'merkez_sa': 3 * 75 * g_ep / 3600, 'alt_sa': 3 * 35 * g_ep / 3600, 'ust_sa': 3 * 150 * g_ep / 3600}
tam_izni = (rc2 in (0, 1) or not diger) and not denetim
kayit = {'zaman': time.strftime('%Y-%m-%dT%H:%M:%S'), 'gpu': GPU_ADI, 'rc_beklenti': rc2, 'ihlaller': ih,
         'K5_ORTAM_FARKI': K5_ORTAM_FARKI, 'k5_satirlari': k5, 'diger_ihlaller': diger, 'ek_denetim': denetim,
         'gru4rec_epoch_sure_sn_ort': round(g_ep, 2), 'h04_kumulatif_sa': round(kullanilan, 3),
         'tam_tahmin_sa': {k: round(x, 2) for k, x in tahmin.items()}, 'tam_izni': tam_izni, 'sinama': SINAMA}
json.dump(kayit, open(f'{WS}/sonuclar/h04-kapi-asama2.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(kayit, indent=1, ensure_ascii=False))
if K5_ORTAM_FARKI:
    print('\\n*** K5 ORTAM FARKI bayrağı: SASRec referansı 0.1092 ± 0.003 dışında. DUR değil; karşılaştırmalar '
          '"donanım-eşli, ortam-eşli değil" diye etiketlenecek. Defter devam ediyor. ***')
print(f'\\nTam aşama tahmini (ölçülen {g_ep:.1f} s/epoch × 3 seed × 35/75/150 epoch): '
      f'{tahmin["alt_sa"]:.1f} / {tahmin["merkez_sa"]:.1f} / {tahmin["ust_sa"]:.1f} sa; şu ana kadar {kullanilan:.2f} sa, bütçe {BUTCE_SA} sa.')
if SINAMA and not tam_izni:
    print('SINAMA: aşama 2 kapısı zorlanmadı (yerel sınamada değerler kart aralığında olamaz).')
else:
    assert tam_izni, (f'DUR: aşama 2 kapısı GEÇMEDİ. İHLAL: {diger} | ek denetim: {denetim}. '
                      'Tam aşama başlatılmadı; sonuclar/h04-kapi-asama2.json ve raporu Claude\\'a verin.')
    print('Aşama 2 kapısı GEÇTİ' + (' (K5 ORTAM FARKI bayrağıyla)' if K5_ORTAM_FARKI else '') + '. Tam aşama başlayabilir.')
''')
md("## 9. Aşama 3: tam eğitim (sıralı)\n`H04_gru4rec` × 3 seed (42 → 1234 → 2020), en çok 300 epoch, valid full NDCG@10 ile erken durdurma (sabır 10). Biri bitmeden öteki başlamaz. Hücre her dakika ilerleme ve kümülatif bütçe yazar. Oturum koparsa `Tümünü çalıştır` deyin.")
code('''
k2_ = json.load(open(f'{WS}/sonuclar/h04-kapi-asama2.json', encoding='utf-8'))
assert k2_['tam_izni'] or (SINAMA and k2_['sinama']), 'DUR: aşama 2 kapısı tam aşamaya izin vermedi (bölüm 8).'
kos_sirali([(v, s, e) for v, s, e, a in PLAN if a == 3], asama=3)
rc3, rapor3 = kapi(3)
kayit3 = {'zaman': time.strftime('%Y-%m-%dT%H:%M:%S'), 'gpu': GPU_ADI, 'rc_beklenti': rc3, 'ihlaller': ihlaller(rapor3),
          'h04_kumulatif_sa': round(h04_sure_sa(), 3), 'K5_ORTAM_FARKI': k2_['K5_ORTAM_FARKI'], 'sinama': SINAMA}
json.dump(kayit3, open(f'{WS}/sonuclar/h04-kapi-asama3.json', 'w'), indent=1, ensure_ascii=False)
print('Aşama 3 kapısı rc =', rc3, '(0 GEÇTİ · 1 UYARI · 2 İHLAL). İHLAL burada defteri durdurmaz: '
      'aralık kuralı replikasyon YEŞİL bandı (SARI/KIRMIZI ayrımı yerelde), egitim_sure_sn > 9000 s İHLAL kaydıdır.')
''')
md("## 10. Özet (bilgi amaçlı)\nResmî kapı (replikasyon, `replikasyon_kapisi.py`) ve merdiven (maskeli, pop100, uni100, Kang) **yerelde** yapılır; burada yalnız seed başına valid full NDCG@10 ve süreler yazılır. Test hiç çağrılmadı: hiçbir `metrics.json`'da `test_` anahtarı olmamalı.")
code('''
import statistics as st
SEED = [42, 1234, 2020]
sizan = [p for p in glob.glob(f'{WS}/runs/*/metrics.json') if any(k.startswith('test_') for k in json.load(open(p)))]
assert not sizan, f'DUR: test metriği bulundu: {sizan}'
M = {s: damga(run_adi('H04_gru4rec', s, 3))['metrics'] for s in SEED if bitti(run_adi('H04_gru4rec', s, 3))}
for s, m in M.items():
    print(f"seed {s}: val NDCG@10 {m['val_ndcg@10']:.4f} | HR@10 {m['val_hit@10']:.4f} | MRR@10 {m['val_mrr@10']:.4f} | "
          f"en iyi/toplam epoch {m['en_iyi_epoch']}/{m['toplam_epoch']} | {m['epoch_sure_sn']:.1f} s/epoch | "
          f"eğitim {m['egitim_sure_sn'] / 3600:.2f} sa | tepe {m['tepe_bellek_mb']} MB | devam {m['devam_sayisi']} | {m['cihaz']}")
if len(M) == 3:
    v = [M[s]['val_ndcg@10'] for s in SEED]
    print(f'\\nGRU4Rec val NDCG@10 {st.mean(v):.4f} ± {st.stdev(v):.4f} (n=3). Bilgi: YEŞİL bandı [0.0601, 0.1718], '
          'SARI [0.0531, 0.1788]; resmî kapı yerelde.')
print(f'H04 kümülatif A100 süresi: {h04_sure_sa():.2f} sa (bütçe {BUTCE_SA} sa)')
''')
md("## 11. Sonuçları paketle\n`runs/`, `runs_kesik/`, `ckpt/` (bütün `GRU4Rec-*.pth` ve `SASRec-*.pth`), kapı raporları (`sonuclar/`), kilit dosyası (`env/`) ve koşum logları (`logs/`) `h04-sonuc.zip` olarak indirilir. Dosyayı `deney_workspace/8-2-.../sonuclar/` klasörüne koyun.")
code('''
out = f'{KOK}/h04-sonuc.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for kok_dir in ['runs', 'runs_kesik', 'ckpt', 'sonuclar', 'env', 'logs']:
        for p in sorted(set(glob.glob(f'{WS}/{kok_dir}/**/*', recursive=True) + glob.glob(f'{WS}/{kok_dir}/**/.*', recursive=True))):
            if os.path.isfile(p) and '/log_tensorboard/' not in p and not p.endswith('.tmp'):
                z.write(p, os.path.relpath(p, WS))
print('Paket:', out, f'({os.path.getsize(out) / 2**20:.1f} MB)')
if not SINAMA:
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
    z.write(WS / 'colab' / DEFTER, DEFTER)  # defter de pakette (sha listesinde değil)
print('yazıldı:', zp, WS / 'colab' / DEFTER)
print(json.dumps(sha, indent=1))
