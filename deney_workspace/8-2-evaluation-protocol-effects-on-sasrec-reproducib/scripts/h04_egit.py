#!/usr/bin/env python3
"""H04 koşucusu — RecBole 1.2.1 sıralı modelini (GRU4Rec ya da SASRec referansı) P1 (LOO) bölmesinde SIFIRDAN eğitir.

Kart: hipotezler/H04.md. scripts/h03_egit.py'nin `--model` alan kopyasıdır. L = 50 sabittir (H03'ün --L argümanı
yoktur). Tek değişken modeldir: `config_dict` baseline_L50 ile birebir aynıdır; model hiperparametreleri config_dict'e
YAZILMAZ, RecBole'un kendi model yaml'ından gelir (GRU4Rec.yaml: embedding_size 64, hidden_size 128, num_layers 1,
dropout_prob 0.3, loss_type CE). Test kümesi HİÇ değerlendirilmez (M4): test yükleyicisi oluşturulduğu anda silinir,
metrics.json'a yalnız val_* yazılır.

    python scripts/h04_egit.py --ws . --model GRU4Rec --seed 42 --epochs 300 \
        --ckpt-dir ckpt/H04_gru4rec_tam_s42 --out-dir {RUN_DIR} [--gpu-zorunlu] [--paralel 1]

Sayısal yol: TF32 kapalı (matmul VE cuDNN; cuDNN RNN'i TF32 kullanabildiği için GRU'da kritik), AMP kapalı
(enable_amp False), deterministik algoritmalar açık, PYTHONHASHSEED = seed (süreç başında yeniden exec).

Devam: --ckpt-dir'de <Model>-last.pth varsa eğitim bir sonraki epoch'tan sürer; model/optimizer/erken durdurma
sayacı/tüm RNG durumları (eğitim yükleyicisinin üreteci dahil) geri yüklenir (h03_egit.py ile aynı yöntem).
Ek güvenlik (h03'te yoktu): kayıt "bitmedi" diyor ama erken durdurma sayacı eşiği aşmış ya da son epoch'a
ulaşılmışsa eğitim bitmiş sayılır (fit() yeniden çağrılıp en iyi checkpoint'in üzerine yazılmasın diye).

Çıktılar ({out-dir}):
  metrics.json          val_* (RecBole resmî) + alt_grup + süre/bellek + ortam damgası + model hiperparametreleri
  preds_valid.csv       valid hedef başına sıra, girdi/geçmiş uzunluğu, top-10 (h03 biçimi)
  valid_per_sample.csv  valid hedef başına sıra (h02 biçimi)
  h04_ayrinti.json      epoch kaydı, config_dict, final_config_dict (K2 denetimi için), hedef sayıları, sürümler
  progress.json         her epoch sonunda {adim, kayip, val_ndcg@10} (kosum.py --kural canlı erken durdurma)
Çıkış kodu: 0 tamam · 4 sızıntı > 0 · 5 GPU yok (--gpu-zorunlu) · 6 CUDA OOM ya da model hiperparametresi
yanlış (K2) · 7 zorunlu metrik alanı eksik · 8 hedef sayıları P1 ile tutmuyor (K1) · 9 sonlu olmayan kayıp (K3)

--adim-siniri N: YALNIZ defterin yerel CPU sınaması içindir (her epoch'ta ilk N eğitim batch'i). Colab defteri ve
kuyruk satırları bunu hiç vermez. Verilirse metrics.json'a "adim_siniri" yazılır ve koşum kart sayısı değildir.
"""
import os
import sys

# PYTHONHASHSEED süreç başında sabitlenmeli (h02/h03 ile aynı yöntem): eğitimde PYTHONHASHSEED = seed
_seed = sys.argv[sys.argv.index('--seed') + 1] if '--seed' in sys.argv else '2020'
if os.environ.get('PYTHONHASHSEED') != _seed:
    os.environ['PYTHONHASHSEED'] = _seed
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import csv
import datetime as dt
import functools
import itertools
import json
import math
import platform
import random
import time

import numpy as np
import pandas as pd
import torch

for name, alias in [('float_', np.float64), ('complex_', np.complex128),
                    ('unicode_', np.str_), ('bool8', np.bool_)]:
    if not hasattr(np, name):
        setattr(np, name, alias)
torch.load = functools.partial(torch.load, weights_only=False)  # kendi checkpoint'lerimiz
torch.use_deterministic_algorithms(True)
# TF32 kapalı: matmul ve cuDNN (GRU için kritik). Yeni PyTorch eski ayarlayıcıyı reddederse fp32_precision API'si.
try:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
except Exception:
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.fp32_precision = 'ieee'

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import GRU4Rec, SASRec
from recbole.trainer import Trainer
from recbole.utils import init_logger, init_seed

MODELLER = {'GRU4Rec': GRU4Rec, 'SASRec': SASRec}
# Kart K2: GRU4Rec.yaml (RecBole 1.2.1) nihai değerleri; config_dict'e yazılmaz, yalnız denetlenir
GRU4REC_BEKLENEN = {'embedding_size': 64, 'hidden_size': 128, 'num_layers': 1, 'dropout_prob': 0.3, 'loss_type': 'CE'}
SASREC_ANAHTAR = ['n_layers', 'n_heads', 'hidden_size', 'inner_size', 'hidden_dropout_prob', 'attn_dropout_prob',
                  'hidden_act', 'layer_norm_eps', 'initializer_range', 'loss_type']
PARAM_BEKLENEN = {'GRU4Rec': 319232, 'SASRec': 340544}  # kart (GRU4Rec) · baseline_L50 metrics.json (SASRec)
HEDEF_BEKLENEN = {'train': 982089, 'valid': 6040, 'test': 6040}  # kart K1
L_SABIT = 50

ap = argparse.ArgumentParser()
ap.add_argument('--ws', required=True, help='deney workspace kökü (data/ml-1m/ml-1m.inter burada)')
ap.add_argument('--model', required=True, choices=sorted(MODELLER))
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--epochs', type=int, default=300)
ap.add_argument('--ckpt-dir', required=True)
ap.add_argument('--out-dir', required=True)
ap.add_argument('--gpu-zorunlu', action='store_true')
ap.add_argument('--paralel', type=int, default=1, help='aynı GPU\'daki eşzamanlı koşum sayısı (yalnız kayıt)')
ap.add_argument('--adim-siniri', type=int, default=0, help='YALNIZ yerel defter sınaması: epoch başına batch sınırı')
a = ap.parse_args()

if a.gpu_zorunlu and not torch.cuda.is_available():
    print('HATA: --gpu-zorunlu verildi ama CUDA yok.', flush=True)
    sys.exit(5)

WS = os.path.abspath(a.ws)
CKPT = os.path.abspath(a.ckpt_dir)
OUT = os.path.abspath(a.out_dir)
os.makedirs(CKPT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)  # RecBole log/ ve log_tensorboard/ dizinlerini cwd'ye açar → run klasöründe kalsın
CIHAZ = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f'cpu ({platform.machine()})'
ETIKET = '[h04]'

# baseline_L50 (h03_egit.py --L 50) ile birebir aynı config_dict; model hiperparametresi YOK
BASE_CONFIG = {
    'reproducibility': True,
    'data_path': os.path.join(WS, 'data') + '/',
    'load_col': {'inter': ['user_id', 'item_id', 'timestamp']},
    'train_neg_sample_args': None,
    'epochs': a.epochs,
    'stopping_step': 10,
    'metrics': ['Recall', 'MRR', 'NDCG', 'Hit', 'Precision'],
    'topk': [10],
    'valid_metric': 'NDCG@10',
}
config_dict = {**BASE_CONFIG, 'MAX_ITEM_LIST_LENGTH': L_SABIT, 'train_batch_size': 2048, 'enable_amp': False,
               'seed': a.seed, 'checkpoint_dir': CKPT, 'show_progress': False}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def atomic_save(state, path):
    torch.save(state, path + '.tmp', pickle_protocol=4)
    os.replace(path + '.tmp', path)


def atomic_json(obj, path):
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(path + '.tmp', path)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


class _SinirliYukleyici:
    """--adim-siniri için: eğitim yükleyicisinin ilk N batch'ini verir (yalnız yerel sınama)."""

    def __init__(self, dl, n):
        self.dl, self.n = dl, n

    def __iter__(self):
        return itertools.islice(iter(self.dl), self.n)

    def __len__(self):
        return min(self.n, len(self.dl))

    def __getattr__(self, k):
        return getattr(self.dl, k)


class ResumableTrainer(Trainer):
    """h03_egit.py'deki ResumableTrainer; dosya adları modele göre (<Model>-best.pth / <Model>-last.pth)."""

    def __init__(self, config, model, train_data):
        super().__init__(config, model)
        self.saved_model_file = os.path.join(CKPT, f'{a.model}-best.pth')
        self.last_file = os.path.join(CKPT, f'{a.model}-last.pth')
        self.train_data = train_data
        self.last_epoch = -1
        self.finished = False
        self.best_epoch = None
        self.devam_sayisi = 0
        self.cihazlar = [CIHAZ]
        self.epoch_kaydi = []  # {epoch, egitim_sn, valid_sn, valid_ndcg@10, kayip, paralel}
        self._cur = {}

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        if a.adim_siniri > 0:
            train_data = _SinirliYukleyici(train_data, a.adim_siniri)
        sync(); t0 = time.perf_counter()
        loss = super()._train_epoch(train_data, epoch_idx, loss_func=loss_func, show_progress=show_progress)
        sync()
        kayip = float(sum(loss)) if isinstance(loss, tuple) else float(loss)
        self._cur = {'epoch': epoch_idx, 'egitim_sn': round(time.perf_counter() - t0, 2),
                     'kayip': round(kayip, 4) if math.isfinite(kayip) else kayip, 'paralel': a.paralel}
        return loss

    def _valid_epoch(self, valid_data, show_progress=False):
        sync(); t0 = time.perf_counter()
        score, result = super()._valid_epoch(valid_data, show_progress=show_progress)
        sync()
        self._cur.update({'valid_sn': round(time.perf_counter() - t0, 2), 'valid_ndcg@10': round(float(score), 6)})
        return score, result

    def _save_checkpoint(self, epoch, verbose=True, **kwargs):
        super()._save_checkpoint(epoch, verbose=False, saved_model_file=self.saved_model_file + '.tmp')
        os.replace(self.saved_model_file + '.tmp', self.saved_model_file)
        self.best_epoch = epoch

    def save_last(self, epoch_idx, finished=False):
        if self._cur and (not self.epoch_kaydi or self.epoch_kaydi[-1]['epoch'] != self._cur['epoch']):
            self.epoch_kaydi.append(self._cur)
            print(ETIKET, 'epoch', json.dumps(self._cur), flush=True)
            atomic_json({'adim': self._cur['epoch'], 'kayip': self._cur.get('kayip'),
                         'val_ndcg@10': self._cur.get('valid_ndcg@10'),
                         'zaman': dt.datetime.now().isoformat(timespec='seconds')},
                        os.path.join(OUT, 'progress.json'))
        self.last_epoch = epoch_idx
        atomic_save({
            'config_dict': config_dict,
            'model': a.model,
            'epoch': epoch_idx,
            'finished': finished,
            'cur_step': self.cur_step,
            'best_valid_score': self.best_valid_score,
            'best_valid_result': self.best_valid_result,
            'best_epoch': self.best_epoch,
            'epoch_kaydi': self.epoch_kaydi,
            'devam_sayisi': self.devam_sayisi,
            'cihazlar': self.cihazlar,
            'state_dict': self.model.state_dict(),
            'other_parameter': self.model.other_parameter(),
            'optimizer': self.optimizer.state_dict(),
            'rng': {
                'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'train_loader': self.train_data.generator.get_state(),
            },
        }, self.last_file)

    def resume_last(self):
        ck = torch.load(self.last_file, map_location='cpu')
        if ck['config_dict'] != config_dict or ck.get('model') != a.model:
            raise ValueError(f'{self.last_file} farklı bir config_dict/model ile kaydedilmiş; ckpt klasörünü değiştirin.')
        self.model.load_state_dict(ck['state_dict'])
        self.model.load_other_parameter(ck.get('other_parameter'))
        self.optimizer.load_state_dict(ck['optimizer'])
        self.start_epoch = ck['epoch'] + 1
        self.last_epoch = ck['epoch']
        self.cur_step = ck['cur_step']
        # erken durdurma eşiği aşılmış ya da son epoch'a ulaşılmışsa eğitim bitmiştir (fit en iyi kaydı ezmesin)
        self.finished = bool(ck['finished'] or self.cur_step > self.stopping_step or self.start_epoch >= self.epochs)
        self.best_valid_score = ck['best_valid_score']
        self.best_valid_result = ck['best_valid_result']
        self.best_epoch = ck['best_epoch']
        self.epoch_kaydi = ck['epoch_kaydi']
        self.devam_sayisi = ck['devam_sayisi'] + (0 if ck['finished'] else 1)
        self.cihazlar = ck.get('cihazlar', []) + ([] if CIHAZ in ck.get('cihazlar', []) else [CIHAZ])
        rng = ck['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
        self.train_data.generator.set_state(rng['train_loader'])
        print(f'{ETIKET} devam: {self.last_file} epoch {self.start_epoch} '
              f'({"bitmiş" if self.finished else "sürüyor"}) | cihazlar {self.cihazlar}', flush=True)


def tf32_durumu():
    try:
        return {'matmul': bool(torch.backends.cuda.matmul.allow_tf32), 'cudnn': bool(torch.backends.cudnn.allow_tf32)}
    except Exception:
        return {'matmul': torch.backends.cuda.matmul.fp32_precision != 'ieee',
                'cudnn': torch.backends.cudnn.fp32_precision != 'ieee'}


def pairs(ds):
    f = ds.inter_feat
    return set(zip(f[ds.uid_field].tolist(), f[ds.iid_field].tolist()))


t_basla = time.time()
config = Config(model=a.model, dataset='ml-1m', config_dict=config_dict)
init_seed(config['seed'], config['reproducibility'])
init_logger(config)

# K2 (koşucu tarafı): GRU4Rec anahtarları 64 / 128 / 1 / 0.3 / CE olmalı
if a.model == 'GRU4Rec':
    hiper = {k: config[k] for k in GRU4REC_BEKLENEN}
    if hiper != GRU4REC_BEKLENEN:
        print(f'{ETIKET} DUR (K2): GRU4Rec nihai anahtarları {hiper} ≠ {GRU4REC_BEKLENEN}', flush=True)
        sys.exit(6)
else:
    hiper = {k: config[k] for k in SASREC_ANAHTAR}
if config['enable_amp'] is not False or int(config['MAX_ITEM_LIST_LENGTH']) != L_SABIT:
    print(f'{ETIKET} DUR (K2): enable_amp={config["enable_amp"]} L={config["MAX_ITEM_LIST_LENGTH"]}', flush=True)
    sys.exit(6)

dataset = create_dataset(config)
train_data, valid_data, test_data = data_preparation(config, dataset)
veri_sn = time.time() - t_basla

# K1 akıl sağlığı: hedef sayıları ve sızıntı (valid/test hedef çiftlerinin train hedeflerinde bulunma oranı)
tr_p = pairs(train_data.dataset)
va_p, te_p = pairs(valid_data.dataset), pairs(test_data.dataset)
hedef = {'train': len(train_data.dataset), 'valid': len(valid_data.dataset), 'test': len(test_data.dataset)}
sizinti = {'valid': len(va_p & tr_p) / max(len(va_p), 1), 'test': len(te_p & tr_p) / max(len(te_p), 1)}
print(f'{ETIKET} model={a.model} L={L_SABIT} | hedef {hedef} | sızıntı {sizinti} | {CIHAZ} | paralel {a.paralel}'
      f'{" | ADIM SINIRI " + str(a.adim_siniri) + " (yalnız sınama)" if a.adim_siniri else ""}', flush=True)
if hedef != HEDEF_BEKLENEN:
    print(f'{ETIKET} DUR (K1): hedef sayıları {hedef} ≠ {HEDEF_BEKLENEN}', flush=True)
    sys.exit(8)
if sizinti['valid'] > 0 or sizinti['test'] > 0:
    print(f'{ETIKET} DUR (K1): sızıntı > 0', flush=True)
    sys.exit(4)
del test_data  # TEST KİLİTLİ: bu betik test kümesine bir daha dokunmaz

init_seed(config['seed'], config['reproducibility'])
model = MODELLER[a.model](config, train_data.dataset).to(config['device'])
param = sum(p.numel() for p in model.parameters())
param_esit = param == PARAM_BEKLENEN[a.model]
print(f'{ETIKET} param_sayisi {param:,} (beklenen {PARAM_BEKLENEN[a.model]:,}: '
      f'{"EŞİT" if param_esit else "FARKLI → İNCELE (K2), tam aşama başlamaz"})', flush=True)
trainer = ResumableTrainer(config, model, train_data)
if os.path.exists(trainer.last_file):
    trainer.resume_last()
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

t_fit = time.time()
try:
    if not trainer.finished:
        trainer.fit(train_data, valid_data, saved=True, show_progress=False,
                    callback_fn=lambda epoch_idx, valid_score: trainer.save_last(epoch_idx))
    trainer.save_last(trainer.last_epoch, finished=True)
except torch.cuda.OutOfMemoryError as e:
    print(f'{ETIKET} DUR: CUDA OOM — {e}', flush=True)
    sys.exit(6)
fit_sn = time.time() - t_fit

ek = trainer.epoch_kaydi
sonlu_degil = [e['epoch'] for e in ek if not (isinstance(e.get('kayip'), (int, float)) and math.isfinite(e['kayip']))]
if sonlu_degil:
    print(f'{ETIKET} DUR (K3): sonlu olmayan kayıp, epoch {sonlu_degil}', flush=True)
    sys.exit(9)

# Resmî valid (en iyi model) — RecBole örnek-ortalaması
val = {k: float(v) for k, v in trainer.evaluate(valid_data, load_best_model=True,
                                                 model_file=trainer.saved_model_file,
                                                 show_progress=False).items()}

# Örnek başına valid sırası (h03_egit.py ile aynı skor yolu ve sütunlar; geçmiş maskelenmez — RecBole 1.2.1)
uid_f, iid_f = config['USER_ID_FIELD'], config['ITEM_ID_FIELD']
ham = pd.read_csv(os.path.join(WS, 'data/ml-1m/ml-1m.inter'), sep='\t', usecols=[0], dtype=str)
n_ham = ham.iloc[:, 0].value_counts().to_dict()
satirlar = []
trainer.model.eval()
with torch.no_grad():
    for batch in valid_data:
        inter, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
        hedef_skor = scores[pos_u, pos_i]
        satir_skor = scores[pos_u]
        ust = (satir_skor > hedef_skor.unsqueeze(1)).sum(1)
        esit = (satir_skor == hedef_skor.unsqueeze(1)).sum(1) - 1
        top10 = torch.topk(satir_skor, 10, dim=1).indices
        uids = inter[uid_f][pos_u]
        ilen = inter[config['ITEM_LIST_LENGTH_FIELD']][pos_u]
        for j in range(len(pos_u)):
            u = int(uids[j]); r = int(ust[j])
            satirlar.append({
                'user_id': dataset.id2token(uid_f, u),
                'hedef_item_id': dataset.id2token(iid_f, int(pos_i[j])),
                'sira_0': r, 'esit_skor_sayisi': int(esit[j]),
                'ndcg@10': (1.0 / math.log2(r + 2)) if r < 10 else 0.0,
                'hit@10': int(r < 10),
                'girdi_uzunlugu': int(ilen[j]),                                   # modele giren (≤ L)
                'gecmis_uzunlugu': int(n_ham[dataset.id2token(uid_f, u)]) - 2,    # LOO valid: tüm − (valid+test)
                'top10_item_id': ' '.join(dataset.id2token(iid_f, top10[j].tolist())),
            })
with open(os.path.join(OUT, 'preds_valid.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
    w.writeheader(); w.writerows(satirlar)
VPS = ['user_id', 'hedef_item_id', 'sira_0', 'esit_skor_sayisi', 'ndcg@10', 'hit@10', 'girdi_uzunlugu']
with open(os.path.join(OUT, 'valid_per_sample.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=VPS, extrasaction='ignore')
    w.writeheader(); w.writerows(satirlar)

uzunluk_tutarsiz = sum(1 for s in satirlar if s['girdi_uzunlugu'] != min(s['gecmis_uzunlugu'], L_SABIT))
ornek_ndcg = float(np.mean([s['ndcg@10'] for s in satirlar]))
kull = {}
for s in satirlar:
    kull.setdefault(s['user_id'], []).append(s['ndcg@10'])
kull_ort = float(np.mean([np.mean(v) for v in kull.values()]))


def kova(n):
    return 'gecmis_le50' if n <= 50 else ('gecmis_51_200' if n <= 200 else 'gecmis_gt200')


alt = {}
for s in satirlar:
    alt.setdefault(kova(s['gecmis_uzunlugu']), []).append(s['ndcg@10'])
alt_grup = {f'val_ndcg@10_{k}': round(float(np.mean(v)), 6) for k, v in sorted(alt.items())}
alt_grup.update({f'n_{k}': len(v) for k, v in sorted(alt.items())})

tf32 = tf32_durumu()
epoch_toplam = [e['egitim_sn'] + e.get('valid_sn', 0.0) for e in ek]
metrics = {f'val_{k}': round(v, 6) for k, v in val.items()}
metrics.update({
    'val_ndcg@10_kullanici_ort': round(kull_ort, 6),
    'val_ornek_sayisi': len(satirlar),
    'ornek_ndcg_resmi_farki': round(ornek_ndcg - val['ndcg@10'], 6),
    'alt_grup': alt_grup,
    'uzunluk_tutarsiz': uzunluk_tutarsiz,
    'model': a.model,
    'MAX_ITEM_LIST_LENGTH': L_SABIT,
    **({k: hiper[k] for k in GRU4REC_BEKLENEN} if a.model == 'GRU4Rec' else {}),
    'model_hiper': jsonable(hiper),
    'en_iyi_epoch': trainer.best_epoch,
    'toplam_epoch': len(ek),
    'epoch_sure_sn': round(float(np.mean(epoch_toplam)), 2) if ek else None,  # eğitim + valid, epoch başına
    'epoch_egitim_sn': round(float(np.mean([e['egitim_sn'] for e in ek])), 2) if ek else None,
    'egitim_sure_sn': round(sum(epoch_toplam), 1),  # tüm epoch'lar (devamlar dahil), veri kurulumu hariç
    'tepe_bellek_mb': round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0,
    'cihaz': ' + '.join(trainer.cihazlar),
    'gpu_adi': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'torch_surum': torch.__version__,
    'cuda_surum': torch.version.cuda,
    'cudnn_surum': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    'paralel_kosum': max([e.get('paralel', 1) for e in ek] or [a.paralel]),
    'tf32': bool(tf32['matmul'] or tf32['cudnn']), 'tf32_matmul': tf32['matmul'], 'tf32_cudnn': tf32['cudnn'],
    'amp': bool(config['enable_amp']),
    'param_sayisi': param,
    'param_beklenen': PARAM_BEKLENEN[a.model],
    'param_esit': param_esit,
    'devam_sayisi': trainer.devam_sayisi,
    'sizinti_valid': sizinti['valid'],
    'sizinti_test': sizinti['test'],
    'epoch_kaydi': ek,
})
if a.adim_siniri:
    metrics['adim_siniri'] = a.adim_siniri

# Kart "Uygulama notu": yazılması zorunlu alanlar. Eksik ya da sayısal değilse rc = 7 (kosum.py da ayrıca denetler).
ZORUNLU_SAYI = ['epoch_sure_sn', 'epoch_egitim_sn', 'egitim_sure_sn', 'tepe_bellek_mb', 'param_sayisi',
                'paralel_kosum', 'devam_sayisi', 'sizinti_valid', 'sizinti_test']
ZORUNLU_VAR = ['tf32_matmul', 'tf32_cudnn', 'amp', 'torch_surum', 'cihaz', 'epoch_kaydi', 'alt_grup']
eksik = [k for k in ZORUNLU_SAYI if not isinstance(metrics.get(k), (int, float)) or isinstance(metrics.get(k), bool)]
eksik += [k for k in ZORUNLU_VAR if metrics.get(k) is None]
if a.model == 'GRU4Rec':
    eksik += [k for k in GRU4REC_BEKLENEN if k not in metrics]
if torch.cuda.is_available():
    eksik += [k for k in ('gpu_adi', 'cuda_surum') if not metrics.get(k)]
json.dump(metrics, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=2, ensure_ascii=False)
json.dump({
    'zaman_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
    'model': a.model, 'config_dict': config_dict, 'final_config_dict': jsonable(dict(config.final_config_dict)),
    'veri_kurulum_sn': round(veri_sn, 1), 'bu_oturum_fit_sn': round(fit_sn, 1),
    'epoch_kaydi': ek, 'cihazlar': trainer.cihazlar,
    'hedef_sayilari': hedef, 'hedef_cift_sayilari': {'train': len(tr_p), 'valid': len(va_p), 'test': len(te_p)},
    'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version(),
    'platform': platform.platform(), 'tf32': tf32, 'pythonhashseed': os.environ.get('PYTHONHASHSEED'),
    'deterministik': torch.are_deterministic_algorithms_enabled(),
    'gecmis_maskeleme': 'YOK — RecBole 1.2.1 sıralı modelde full sort geçmişi maskelemez (K3 bulgusu)',
}, open(os.path.join(OUT, 'h04_ayrinti.json'), 'w'), indent=2, ensure_ascii=False, default=str)
print(ETIKET, 'metrics', json.dumps({k: v for k, v in metrics.items() if k != 'epoch_kaydi'}, ensure_ascii=False),
      flush=True)
if eksik:
    print(f'{ETIKET} DUR: zorunlu alan eksik/sayısal değil: {eksik}', flush=True)
    sys.exit(7)
