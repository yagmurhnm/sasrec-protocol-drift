"""Hakem tur 1 revizyon kontrolleri (R11, R12, R14) için Colab paketini ve A100 defterini üretir.
Kullanım: python revizyon_defter_yap.py <WS>
Çıktılar: colab/revizyon-kontrol.ipynb, colab/revizyon-paket.zip (+ paket içinde defter ve README)."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

WS = Path(sys.argv[1]).resolve()
S = (42, 1234, 2020)
PAKET = (['scripts/kosum.py',
          'varyantlar/HAKEM_ortak/ortak.py', 'varyantlar/HAKEM_ortak/revizyon_kontrol.py',
          'varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt',
          'varyantlar/HAKEM_R11/BEKLENTI.md', 'varyantlar/HAKEM_R11/README.md',
          'varyantlar/HAKEM_R12/BEKLENTI.md', 'varyantlar/HAKEM_R12/README.md',
          'varyantlar/HAKEM_R14/BEKLENTI.md', 'varyantlar/HAKEM_R14/README.md',
          'varyantlar/baseline_full_reeval/override.yaml', 'varyantlar/H01_pop100/override.yaml',
          'varyantlar/H01_uni100/override.yaml',
          'sonuclar/muhurlu/MUHUR.json', 'sonuclar/muhurlu/H03_MUHUR.json']
         + [f'rakip/checkpoints/seed_{s}/SASRec-{k}.pth' for s in S for k in ('best', 'last')]
         + [f'ckpt/H03_len200_tam_s{s}/SASRec-best.pth' for s in S])
# referans: önceki valid koşumlarının ürünleri (kimlik denetimi için); pakette referans/ altına konur
REFERANS = ([f'runs/baseline_ithal_s{s}/{f}' for s in S for f in ('metrics.json', 'preds_valid.csv')]
            + [f'runs/h01a3_{p}_s{s}/{f}' for p in ('uni100', 'pop100') for s in S for f in ('metrics.json', 'preds_valid.csv')]
            + [f'runs/H03_len200_tam_s{s}/{f}' for s in S for f in ('metrics.json', 'preds_valid.csv', 'h03_ayrinti.json')]
            + [f'runs/baseline_L50_tam_s{s}/preds_valid.csv' for s in S]
            + [f'runs/D2_teshis_s{s}/teshis_kullanici.csv' for s in S]
            + [f'sonuclar/hata-analizi-betik/cikti/maskeli_baseline_ithal_s{s}.csv' for s in S]
            + ['sonuclar/HAKEM_R9.json'])
sha = {p: hashlib.sha256((WS / p).read_bytes()).hexdigest() for p in PAKET}
sha.update({f'referans/{p}': hashlib.sha256((WS / p).read_bytes()).hexdigest() for p in REFERANS})
DEFTER = 'revizyon-kontrol.ipynb'
zp = WS / 'colab' / 'revizyon-paket.zip'

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})


md('''
# Hakem tur 1, ek kontroller R11 / R12 / R14 (Colab A100)

**Etiket: hakem sonrası, test sonrası ek kontrol.** Kullanıcı onayı KK-5, 2026-10-13.
- **Eğitim yok.** Mühürlü checkpoint'ler yalnız değerlendirilir.
- **Test yok.** `test_data` oluşturulduğu anda silinir; yalnız valid kullanılır.
- Her checkpoint'in sha256'sı mühürle eşlenir ve dosyalar izin listeli unpickler ile açılır.
- Her koşum önce eski valid sonucunu yeniden üretir (kimlik). Tutmazsa durur (rc=9).
- Ön-kayıtlar pakettedir: `varyantlar/HAKEM_R{11,12,14}/BEKLENTI.md`, mühür `varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt`.

| Kontrol | Ne yapılır | Koşum | Süre (A100, CPU ölçümünden tahmin) |
|---|---|---|---|
| R14 | L200 checkpoint'leri; son-sorgu konumu kaydırma (V0, K50@49, K50@99, K50@199, K100@99, K200@199) | 3 | ~1–3 dk |
| R12 | Ebeveyn; özgün Kang & McAuley protokolü (100 tekdüze negatif, geçmiş dışlanır), 5 negatif seed + analitik beklenti | 3 | ~1–3 dk |
| R11 | Ebeveyn; pop100 ve uni100, 5 negatif seed (ana seed dahil, birebir yeniden üretilir) | 3 | ~8–20 dk |

Kurulum ve veri indirme ~3–5 dk ekler. Toplam ~15–30 dk.

**Başlamadan önce**
1. `revizyon-paket.zip` dosyasını Google Drive'da **`MyDrive/yzl516_revizyon/`** klasörüne yükleyin.
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → A100 GPU` seçin, sonra `Tümünü çalıştır`.

**Oturum koparsa** `Tümünü çalıştır` deyin. Biten koşumlar (`.done` rc=0) atlanır, yarım kalanlar `runs_kesik/` altına alınıp baştan koşulur. Koşumlar kısa olduğu için epoch içi devam gerekmez.

**Bitince** son hücre `revizyon-sonuc.zip` dosyasını indirir. Aynı dosya Drive'da da durur. Bu dosyayı `deney_workspace/8-2-.../sonuclar/revizyon-sonuc.zip` olarak koyun.
''')
code('''
import os, sys, platform, json, time, subprocess, hashlib, zipfile, glob, shutil
YEREL_DUMAN = os.environ.get('REVIZYON_YEREL_DUMAN') == '1'   # yalnız yerel CPU dumanı içindir; Colab'da 0
import torch
print('Python', platform.python_version(), '| PyTorch', torch.__version__)
CUDA = torch.cuda.is_available()
print('torch.cuda.is_available() =', CUDA)
DIGER_GPU_IZNI = False   # A100 dışı bir GPU ile bilerek koşacaksanız True yapın (karşılaştırma için kaydedilir)
if YEREL_DUMAN:
    GPU_ADI, CIHAZ = 'yok (yerel CPU dumanı)', 'cpu'
else:
    assert CUDA, 'GPU YOK: Çalışma zamanı türünü A100 GPU yapın ve yeniden başlatın.'
    GPU_ADI, CIHAZ = torch.cuda.get_device_name(0), 'cuda'
    assert 'A100' in GPU_ADI or DIGER_GPU_IZNI, f'Bu defter A100 içindir, gelen GPU: {GPU_ADI}.'
# TF32 kapalı (betik de her süreçte kapatır); AMP kapalı (config enable_amp=False betikte denetlenir)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DAMGA = {'zaman_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'cuda': CUDA, 'gpu': GPU_ADI,
         'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32,
         'amp': False, 'torch': torch.__version__, 'python': platform.python_version(), 'yerel_duman': YEREL_DUMAN}
print(json.dumps(DAMGA, ensure_ascii=False))
''')
md("## 1. Drive ve paket\nÇalışma alanı (`WS`) Drive'da tutulur. Paketteki her dosyanın sha256 değeri, yerelde yazılan değerle karşılaştırılır. Checkpoint'lerin mühür denetimi ayrıca her koşumda yapılır.")
code(f'''
if YEREL_DUMAN:
    KOK = os.environ['REVIZYON_KOK']
else:
    from google.colab import drive
    drive.mount('/content/drive')
    KOK = '/content/drive/MyDrive/yzl516_revizyon'
WS = f'{{KOK}}/ws'
PAKET_ZIP = f'{{KOK}}/revizyon-paket.zip'
PAKET_SHA = {json.dumps(sha, indent=4)}
assert os.path.exists(PAKET_ZIP), f'{{PAKET_ZIP}} yok: revizyon-paket.zip dosyasını Drive\\'da MyDrive/yzl516_revizyon/ altına yükleyin.'
os.makedirs(WS, exist_ok=True)
with zipfile.ZipFile(PAKET_ZIP) as z:
    z.extractall(WS)
for p, h in PAKET_SHA.items():
    assert hashlib.sha256(open(f'{{WS}}/{{p}}', 'rb').read()).hexdigest() == h, f'{{p}} sha256 uyuşmuyor: paket bozuk ya da eski.'
os.makedirs(f'{{WS}}/sonuclar', exist_ok=True)
json.dump(DAMGA, open(f'{{WS}}/sonuclar/revizyon_ortam_damgasi.json', 'w'), ensure_ascii=False, indent=1)
print('Paket doğrulandı:', len(PAKET_SHA), 'dosya ->', WS)
''')
md("## 2. Kurulum\nÖnceki H02/H03 defterleriyle aynı kurulum: RecBole `--no-deps`, bağımlılıklar ayrıca. Sürümler kilit dosyasına yazılır. NumPy 2 ve `torch.load` uyumu betiğin içinde (`ortak.py`).")
code('''
if not YEREL_DUMAN:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'recbole==1.2.1'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ray[tune]', 'colorlog==4.7.2', 'colorama==0.4.4',
                    'thop', 'tabulate', 'texttable', 'psutil'], check=True)
os.makedirs(f'{WS}/env', exist_ok=True)
kilit = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
open(f'{WS}/env/requirements-colab-revizyon.lock', 'w').write(kilit)
print('\\n'.join(s for s in kilit.splitlines() if s.lower().split('==')[0] in ('recbole', 'torch', 'numpy', 'pandas', 'scipy')))
r = subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, "{WS}/varyantlar/HAKEM_ortak"); import ortak; '
                    'import recbole; print("alt süreç: ortak + RecBole", recbole.__version__)'], capture_output=True, text=True)
print(r.stdout.strip() or r.stderr[-1500:])
assert r.returncode == 0, 'DUR: alt süreçte RecBole/ortak içe aktarılamadı (yukarıdaki hata).'
''')
md("## 3. Veri\nHam veri GroupLens'ten indirilir ve baseline dönüşümüyle `ml-1m.inter` dosyasına çevrilir. sha256 baseline ile birebir aynı olmalı.")
code('''
import urllib.request
INTER = f'{WS}/data/ml-1m/ml-1m.inter'
BEKLENEN = 'e943abb91013a54c385828fdf5ab4ce49e957ca3a772adb30cde2a7d5539b389'
def _sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()
if not (os.path.exists(INTER) and _sha(INTER) == BEKLENEN):
    os.makedirs(os.path.dirname(INTER), exist_ok=True)
    if YEREL_DUMAN and os.environ.get('REVIZYON_VERI'):
        shutil.copy(os.environ['REVIZYON_VERI'], INTER)
    else:
        if not os.path.exists('ml-1m.zip'):
            urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', 'ml-1m.zip')
        with zipfile.ZipFile('ml-1m.zip') as z:
            z.extractall('.')
        with open('ml-1m/ratings.dat', encoding='latin-1') as f, open(INTER, 'w') as o:
            o.write('user_id:token\\titem_id:token\\trating:float\\ttimestamp:float\\n')
            for line in f.read().splitlines():
                o.write('\\t'.join(line.split('::')) + '\\n')
h = _sha(INTER)
assert h == BEKLENEN, f'Veri dosyası baseline ile AYNI DEĞİL ({h}), durun.'
print('Veri baseline ile birebir aynı:', INTER)
''')
md('''
## 4. Koşum yardımcısı ve plan

Her koşum `kosum.py` ile sarmalanır: run klasörü, log, kalp atışı ve `.done` damgası.
- Damgası `rc=0` olan koşum atlanır.
- Yarım kalan ya da başarısız koşumun klasörü `runs_kesik/<id>_kesikN` altına taşınır, koşum baştan yapılır.
- Kalp atışı 90 saniyeden yeniyse koşum hâlâ yaşıyor demektir; ikinci kopya başlatılmaz.
''')
code('''
SEEDLER = [42] if YEREL_DUMAN else [42, 1234, 2020]
DUMAN_N = int(os.environ.get('REVIZYON_DUMAN_N', '300')) if YEREL_DUMAN else 0
EBEVEYN = {'R11': 'h01a3_uni100_s{}', 'R12': 'baseline_ithal_s{}', 'R14': 'H03_len200_tam_s{}'}
ACIKLAMA = {'R11': 'negatif çekiliş varyansı (ebeveyn, pop100+uni100, 5 negatif seed)',
            'R12': 'özgün Kang & McAuley evaluate_valid protokolü (ebeveyn, 5 negatif seed + analitik)',
            'R14': 'L200 son-sorgu konumu kaydırma (6 kol)'}
os.makedirs(f'{WS}/logs', exist_ok=True)

def damga(rid):
    p = f'{WS}/runs/{rid}/.done'
    return json.load(open(p)) if os.path.exists(p) else None

def canli(rid):
    hb = f'{WS}/runs/{rid}/.heartbeat'
    return os.path.exists(hb) and not damga(rid) and time.time() - os.path.getmtime(hb) < 90

def kos(kontrol, seed):
    rid = f'HAKEM_{kontrol}_s{seed}'
    d = damga(rid)
    if d and d.get('rc') == 0:
        print(f'{rid}: bitmiş (rc=0), atlanıyor'); return 0
    if canli(rid):
        raise RuntimeError(f'{rid} hâlâ çalışıyor (kalp atışı taze): Çalışma zamanı → Oturumu yeniden başlat, sonra Tümünü çalıştır.')
    if os.path.exists(f'{WS}/runs/{rid}'):
        os.makedirs(f'{WS}/runs_kesik', exist_ok=True)
        n = len(glob.glob(f'{WS}/runs_kesik/{rid}_kesik*')) + 1
        shutil.move(f'{WS}/runs/{rid}', f'{WS}/runs_kesik/{rid}_kesik{n}')
        print(f'{rid}: yarım/başarısız koşum runs_kesik/{rid}_kesik{n} altına alındı, baştan koşuluyor')
    komut = [sys.executable, f'{WS}/scripts/kosum.py', '--kok', WS, '--run-id', rid, '--varyant', f'HAKEM_{kontrol}',
             '--seed', str(seed), '--kaynak-turu', 'yeniden_degerlendirme', '--hipotez', 'HAKEM',
             '--ebeveyn', EBEVEYN[kontrol].format(seed), '--kuyruk', 'hakem-revizyon', '--asama', '1' if YEREL_DUMAN else '3',
             '--zaman-siniri-dk', '60',
             '--etiket', f'Hakem {kontrol} (hakem sonrası, test sonrası ek kontrol): {ACIKLAMA[kontrol]}; yalnız valid, '
                         f'eğitim yok, test yok; {GPU_ADI}' + (f'; DUMAN {DUMAN_N} kullanıcı' if YEREL_DUMAN else '')]
    if not YEREL_DUMAN:
        komut.append('--gpu-zorunlu')
    komut += ['--', sys.executable, f'{WS}/varyantlar/HAKEM_ortak/revizyon_kontrol.py', kontrol.lower(), '--seed', str(seed),
              '--cihaz', CIHAZ, '--out', '{RUN_DIR}/metrics.json'] + (['--duman', str(DUMAN_N)] if YEREL_DUMAN else [])
    t0 = time.time()
    with open(f'{WS}/logs/{rid}.kosum.log', 'a') as f:
        r = subprocess.run(komut, stdout=f, stderr=subprocess.STDOUT)
    d = damga(rid) or {}
    print(f'{rid}: rc={d.get("rc")} ({time.time() - t0:.0f} s)')
    satir = [s for s in open(f'{WS}/runs/{rid}/stdout.log', encoding='utf-8', errors='replace') if s.startswith('[r1')] \\
        if os.path.exists(f'{WS}/runs/{rid}/stdout.log') else []
    print(''.join(satir[-12:]))
    if d.get('rc') != 0:
        raise RuntimeError(f'DUR: {rid} başarısız (rc={d.get("rc")}). runs/{rid}/stdout.log dosyasını Claude\\'a verin. '
                           'rc=9 kimlik denetimi tutmadı demektir; sonuç üretilmedi.')
    return 0

SURE = {}
for k in ('R14', 'R12', 'R11'):
    for s in SEEDLER:
        rid = f'HAKEM_{k}_s{s}'
        d = damga(rid)
        print(f'{rid:<18}', 'BİTMİŞ (rc=0), atlanacak' if d and d.get('rc') == 0 else
              ('ÇALIŞIYOR' if canli(rid) else 'koşulacak'))
''')
md("## 5. R14: L200 konum kaydırma\nÖn-kayıt: `varyantlar/HAKEM_R14/BEKLENTI.md`. Kimlikler: V0 ile `H03_len200_tam` preds, K50@49 ile D-2 kırpık (k≥50), K200@199 ile V0 (k≥200).")
code('''
t0 = time.time()
for s in SEEDLER:
    kos('R14', s)
SURE['R14'] = round(time.time() - t0)
''')
md("## 6. R12: özgün Kang & McAuley protokolü\nÖn-kayıt: `varyantlar/HAKEM_R12/BEKLENTI.md`. Kimlikler: full sıra (ebeveyn preds) ve geçmiş-maskeli sıra (K3.5).")
code('''
t0 = time.time()
for s in SEEDLER:
    kos('R12', s)
SURE['R12'] = round(time.time() - t0)
''')
md("## 7. R11: negatif çekiliş varyansı\nÖn-kayıt: `varyantlar/HAKEM_R11/BEKLENTI.md`. Kimlik: ana negatif seed H01 sonucunu yeniden üretmeli. Kullanıcı başına negatif parmak izi birebir, sıra A100 toleransında.")
code('''
t0 = time.time()
for s in SEEDLER:
    kos('R11', s)
SURE['R11'] = round(time.time() - t0)
print('Süreler (s):', SURE)
''')
md("## 8. Birleştirme (ön-kayıtlı okuma, bilgi amaçlı)\nResmî yorum, sonuçlar yerele getirildikten sonra yapılır (deney-tahlilci). Burada yalnız ön-kayıtlı kuralların mekanik çıktısı yazdırılır.")
code('''
for k in ('R14', 'R12', 'R11'):
    r = subprocess.run([sys.executable, f'{WS}/varyantlar/HAKEM_ortak/revizyon_kontrol.py', 'birlestir', '--kontrol', k,
                        '--kok', WS], capture_output=True, text=True)
    print(r.stdout[-1500:] or r.stderr[-1500:])
    assert r.returncode == 0, f'DUR: {k} birleştirme başarısız'
R14 = json.load(open(f'{WS}/sonuclar/HAKEM_R14.json'))
for ad, c in R14['karsilastirma'].items():
    print(f"R14 {ad:<26} Δ {c['fark']:+.4f} GA [{c['ga95'][0]:+.4f}, {c['ga95'][1]:+.4f}] → {c['sinif']}")
print('R14 okuma:', R14['okuma'], '|', R14['O1_sinamasi'])
R12 = json.load(open(f'{WS}/sonuclar/HAKEM_R12.json'))
print(f"R12 Kang-valid NDCG@10 {R12['kang_ndcg@10_ort']:.4f} | okuma: {R12['okuma']} | analitik z {R12['analitik_denetim']['z']}")
R11 = json.load(open(f'{WS}/sonuclar/HAKEM_R11.json'))
for p, v in R11['protokol'].items():
    print(f"R11 {p}: sd_neg NDCG {v['ndcg@10']['sd_neg']:.4f} | sd_model_ana {v['ndcg@10'].get('sd_model_ana')} | {v.get('okuma')}")
''')
md("## 9. Sonuçları paketle\n`runs/HAKEM_*`, `runs_kesik/HAKEM_*`, birleştirme JSON'ları, ortam damgası, kilit dosyası ve loglar `revizyon-sonuc.zip` olarak indirilir. Checkpoint ve referans dosyaları zip'e girmez. Dosyayı `deney_workspace/8-2-.../sonuclar/revizyon-sonuc.zip` olarak koyun.")
code('''
DAMGA['sure_sn'] = SURE
json.dump(DAMGA, open(f'{WS}/sonuclar/revizyon_ortam_damgasi.json', 'w'), ensure_ascii=False, indent=1)
out = f'{KOK}/revizyon-sonuc.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    yollar = (glob.glob(f'{WS}/runs/HAKEM_*/**/*', recursive=True) + glob.glob(f'{WS}/runs/HAKEM_*/.*')
              + glob.glob(f'{WS}/runs_kesik/HAKEM_*/**/*', recursive=True) + glob.glob(f'{WS}/runs_kesik/HAKEM_*/.*')
              + glob.glob(f'{WS}/sonuclar/HAKEM_R1[124].json') + [f'{WS}/sonuclar/revizyon_ortam_damgasi.json',
                 f'{WS}/env/requirements-colab-revizyon.lock', f'{WS}/runs/BILDIRIM.log'] + glob.glob(f'{WS}/logs/HAKEM_*'))
    for p in sorted(set(yollar)):
        if os.path.isfile(p) and '/log_tensorboard/' not in p and not p.endswith('.pth'):
            z.write(p, os.path.relpath(p, WS))
print('Paket:', out, f'({os.path.getsize(out) / 2**20:.1f} MB)')
if not YEREL_DUMAN:
    from google.colab import files
    files.download(out)
''')

nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'A100', 'provenance': []},
      'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 0}
for c in nb['cells']:
    c['source'] = c['source'].splitlines(keepends=True)
(WS / 'colab' / DEFTER).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in PAKET:
        z.write(WS / p, p)
    for p in REFERANS:
        z.write(WS / p, f'referans/{p}')
    z.write(WS / 'colab' / DEFTER, DEFTER)
    z.write(WS / 'colab' / 'revizyon-README.md', 'README.md')
print('yazıldı:', zp, f'({zp.stat().st_size / 2**20:.1f} MB)', WS / 'colab' / DEFTER, len(sha), 'dosya sha256')
