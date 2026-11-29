#!/usr/bin/env python3
"""H03 koşucusu — SASRec'i P1 (LOO) bölmesinde MAX_ITEM_LIST_LENGTH = L ile SIFIRDAN eğitir.

Kart: hipotezler/H03.md. Tek değişken MAX_ITEM_LIST_LENGTH'tir (50 = baseline, 200 = H03_len200); geri
kalan her ayar baseline Colab defterindeki BASE_CONFIG ile birebir aynıdır (scripts/h02_egit.py ile aynı
BASE_CONFIG; train_batch_size 2048 ve enable_amp False kartın istediği gibi açıkça sabitlenir, ikisi de
RecBole varsayılanıdır). Test kümesi HİÇ değerlendirilmez (M4): metrics.json'a yalnız val_* yazılır.

    python scripts/h03_egit.py --ws . --L 200 --seed 42 --epochs 300 \
        --ckpt-dir ckpt/H03_len200_tam_s42 --out-dir {RUN_DIR} [--gpu-zorunlu] [--paralel N]

A100 notu: Ampere'de TF32 matmul açılırsa fp32 çarpımlar 10-bit mantisle yapılır; T4'te (baseline) TF32
yoktur. Sayısal yolu baseline'la aynı tutmak için TF32 burada açıkça KAPATILIR ve metrics.json'a yazılır.
AMP de kapalıdır (kart: ikinci değişken olurdu). Hız kazancı yalnız donanımdan ve aynı GPU'da eşzamanlı
koşumdan gelir (--paralel yalnız kayıt içindir; sonuçları değiştirmez).

Devam etme: --ckpt-dir'de SASRec-last.pth varsa eğitim bir sonraki epoch'tan sürer; model/optimizer/erken
durdurma sayacı/tüm RNG durumları (eğitim yükleyicisinin üreteci dahil) geri yüklenir (h02_egit.py ile aynı).

Çıktılar ({out-dir}):
  metrics.json      val_* (RecBole resmî) + alt_grup (geçmiş uzunluğu kırılımı) + süre/bellek
  preds_valid.csv   valid hedef başına sıra, girdi/geçmiş uzunluğu, top-10 (baseline_ithal_* ile aynı biçim)
  h03_ayrinti.json  epoch başına süre ve valid skoru, cihaz geçmişi, config
Çıkış kodu: 0 tamam · 4 sızıntı > 0 · 5 GPU yok (--gpu-zorunlu) · 6 CUDA OOM (kart kill 2: DUR)
"""
import os
import sys

# PYTHONHASHSEED süreç başında sabitlenmeli (h02_egit.py ile aynı yöntem)
_seed = sys.argv[sys.argv.index('--seed') + 1] if '--seed' in sys.argv else '2020'
if os.environ.get('PYTHONHASHSEED') != _seed:
    os.environ['PYTHONHASHSEED'] = _seed
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import csv
import datetime as dt
import functools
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
# TF32 kapalı: T4 baseline'ıyla aynı fp32 sayısal yol (A100'de varsayılan açık olabilecek yollar)
try:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
except Exception:  # yeni PyTorch sürümlerinde eski ayarlayıcı reddedilirse fp32_precision API'si
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.fp32_precision = 'ieee'

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_logger, init_seed

ap = argparse.ArgumentParser()
ap.add_argument('--ws', required=True, help='deney workspace kökü (data/ml-1m/ml-1m.inter burada)')
ap.add_argument('--L', type=int, required=True, choices=[50, 200], help='MAX_ITEM_LIST_LENGTH')
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--epochs', type=int, default=300)
ap.add_argument('--ckpt-dir', required=True)
ap.add_argument('--out-dir', required=True)
ap.add_argument('--gpu-zorunlu', action='store_true')
ap.add_argument('--paralel', type=int, default=1, help='aynı GPU\'daki eşzamanlı koşum sayısı (yalnız kayıt)')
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

# Baseline Colab defterinin BASE_CONFIG'i (h02_egit.py ile birebir), yol hariç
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
# Kartın tek değişkeni (varyantlar/H03_len200/override.yaml) + açıkça sabitlenen varsayılanlar
config_dict = {**BASE_CONFIG, 'MAX_ITEM_LIST_LENGTH': a.L, 'train_batch_size': 2048, 'enable_amp': False,
               'seed': a.seed, 'checkpoint_dir': CKPT, 'show_progress': False}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def atomic_save(state, path):
    torch.save(state, path + '.tmp', pickle_protocol=4)
    os.replace(path + '.tmp', path)


class ResumableTrainer(Trainer):
    """h02_egit.py'deki ResumableTrainer + cihaz geçmişi (oturumlar arası GPU değişirse görünür olsun)."""

    def __init__(self, config, model, train_data):
        super().__init__(config, model)
        self.saved_model_file = os.path.join(CKPT, 'SASRec-best.pth')
        self.last_file = os.path.join(CKPT, 'SASRec-last.pth')
        self.train_data = train_data
        self.last_epoch = -1
        self.finished = False
        self.best_epoch = None
        self.devam_sayisi = 0
        self.cihazlar = [CIHAZ]
        self.epoch_kaydi = []  # {epoch, egitim_sn, valid_sn, valid_ndcg@10, kayip, paralel}
        self._cur = {}

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        sync(); t0 = time.perf_counter()
        loss = super()._train_epoch(train_data, epoch_idx, loss_func=loss_func, show_progress=show_progress)
        sync()
        kayip = float(sum(loss)) if isinstance(loss, tuple) else float(loss)
        self._cur = {'epoch': epoch_idx, 'egitim_sn': round(time.perf_counter() - t0, 2), 'kayip': round(kayip, 4),
                     'paralel': a.paralel}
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
            print('[h03] epoch', json.dumps(self._cur), flush=True)
        self.last_epoch = epoch_idx
        atomic_save({
            'config_dict': config_dict,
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
        if ck['config_dict'] != config_dict:
            raise ValueError(f'{self.last_file} farklı bir config_dict ile kaydedilmiş; ckpt klasörünü değiştirin.')
        self.model.load_state_dict(ck['state_dict'])
        self.model.load_other_parameter(ck.get('other_parameter'))
        self.optimizer.load_state_dict(ck['optimizer'])
        self.start_epoch = ck['epoch'] + 1
        self.last_epoch = ck['epoch']
        self.finished = ck['finished']
        self.cur_step = ck['cur_step']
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
        print(f'[h03] devam: {self.last_file} epoch {self.start_epoch} '
              f'({"bitmiş" if self.finished else "sürüyor"}) | cihazlar {self.cihazlar}', flush=True)


def tf32_durumu():
    try:
        return {'matmul': torch.backends.cuda.matmul.allow_tf32, 'cudnn': torch.backends.cudnn.allow_tf32}
    except Exception:
        return {'matmul': torch.backends.cuda.matmul.fp32_precision, 'cudnn': torch.backends.cudnn.fp32_precision}


def pairs(ds):
    f = ds.inter_feat
    return set(zip(f[ds.uid_field].tolist(), f[ds.iid_field].tolist()))


t_basla = time.time()
config = Config(model='SASRec', dataset='ml-1m', config_dict=config_dict)
init_seed(config['seed'], config['reproducibility'])
init_logger(config)
dataset = create_dataset(config)
train_data, valid_data, test_data = data_preparation(config, dataset)
veri_sn = time.time() - t_basla

# Akıl sağlığı (h02_egit.py ile aynı): valid/test hedef çiftlerinin train hedeflerinde bulunma oranı (beklenen 0)
tr_p = pairs(train_data.dataset)
va_p, te_p = pairs(valid_data.dataset), pairs(test_data.dataset)
sizinti = {'valid': len(va_p & tr_p) / max(len(va_p), 1), 'test': len(te_p & tr_p) / max(len(te_p), 1)}
print(f'[h03] L={a.L} | train/valid/test hedef: {len(train_data.dataset)}/'
      f'{len(valid_data.dataset)}/{len(test_data.dataset)} | sızıntı {sizinti} | {CIHAZ} | paralel {a.paralel}',
      flush=True)
if sizinti['valid'] > 0 or sizinti['test'] > 0:
    print('[h03] DUR: sızıntı > 0', flush=True)
    sys.exit(4)
del test_data  # test kilitli: bu betik test kümesine bir daha dokunmaz

init_seed(config['seed'], config['reproducibility'])
model = SASRec(config, train_data.dataset).to(config['device'])
param = sum(p.numel() for p in model.parameters())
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
    # Kart kill 2: batch 2048 ile OOM → DUR (batch küçültmek ikinci değişken olur, yeni kart gerekir)
    print(f'[h03] DUR: CUDA OOM (kart kill 2) — {e}', flush=True)
    sys.exit(6)
fit_sn = time.time() - t_fit

# Resmî valid (en iyi model) — RecBole örnek-ortalaması
val = {k: float(v) for k, v in trainer.evaluate(valid_data, load_best_model=True,
                                                 model_file=trainer.saved_model_file,
                                                 show_progress=False).items()}

# Örnek başına valid sırası (ithal_et.py ile aynı skor yolu ve sütunlar; geçmiş maskelenmez — RecBole 1.2.1)
uid_f, iid_f = config['USER_ID_FIELD'], config['ITEM_ID_FIELD']
ham = pd.read_csv(os.path.join(WS, 'data/ml-1m/ml-1m.inter'), sep='\t', usecols=[0], dtype=str)
n_ham = ham.iloc[:, 0].value_counts().to_dict()
satirlar = []
trainer.model.eval()
with torch.no_grad():
    for batch in valid_data:
        inter, scores, pos_u, pos_i = trainer._full_sort_batch_eval(batch)
        hedef = scores[pos_u, pos_i]
        satir_skor = scores[pos_u]
        ust = (satir_skor > hedef.unsqueeze(1)).sum(1)
        esit = (satir_skor == hedef.unsqueeze(1)).sum(1) - 1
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

# girdi = min(geçmiş, L) olmalı; tutmazsa kırılım güvenilmez (koşumu düşürmez, sayılır ve raporlanır)
uzunluk_tutarsiz = sum(1 for s in satirlar if s['girdi_uzunlugu'] != min(s['gecmis_uzunlugu'], a.L))
ornek_ndcg = float(np.mean([s['ndcg@10'] for s in satirlar]))


def kova(n):
    return 'gecmis_le50' if n <= 50 else ('gecmis_51_200' if n <= 200 else 'gecmis_gt200')


alt = {}
for s in satirlar:
    alt.setdefault(kova(s['gecmis_uzunlugu']), []).append(s['ndcg@10'])
alt_grup = {f'val_ndcg@10_{k}': round(float(np.mean(v)), 6) for k, v in sorted(alt.items())}
alt_grup.update({f'n_{k}': len(v) for k, v in sorted(alt.items())})

ek = trainer.epoch_kaydi
epoch_toplam = [e['egitim_sn'] + e.get('valid_sn', 0.0) for e in ek]
metrics = {f'val_{k}': round(v, 6) for k, v in val.items()}
metrics.update({
    'val_ornek_sayisi': len(satirlar),
    'ornek_ndcg_resmi_farki': round(ornek_ndcg - val['ndcg@10'], 6),
    'alt_grup': alt_grup,
    'uzunluk_tutarsiz': uzunluk_tutarsiz,
    'MAX_ITEM_LIST_LENGTH': a.L,
    'en_iyi_epoch': trainer.best_epoch,
    'toplam_epoch': len(ek),
    'epoch_sure_sn': round(float(np.mean(epoch_toplam)), 2) if ek else None,  # eğitim + valid, epoch başına
    'epoch_egitim_sn': round(float(np.mean([e['egitim_sn'] for e in ek])), 2) if ek else None,
    'egitim_sure_sn': round(sum(epoch_toplam), 1),  # tüm epoch'lar (devamlar dahil), veri kurulumu hariç
    'tepe_bellek_mb': round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0,
    'cihaz': ' + '.join(trainer.cihazlar),
    'paralel_kosum': max([e.get('paralel', 1) for e in ek] or [a.paralel]),
    'tf32': False, 'amp': False,
    'param_sayisi': param,
    'devam_sayisi': trainer.devam_sayisi,
    'sizinti_valid': sizinti['valid'],
    'sizinti_test': sizinti['test'],
})
json.dump(metrics, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=2, ensure_ascii=False)
json.dump({
    'zaman_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
    'config_dict': config_dict, 'veri_kurulum_sn': round(veri_sn, 1), 'bu_oturum_fit_sn': round(fit_sn, 1),
    'epoch_kaydi': ek, 'cihazlar': trainer.cihazlar,
    'hedef_sayilari': {'train': len(train_data.dataset), 'valid': len(va_p), 'test': len(te_p)},
    'torch': torch.__version__, 'python': platform.python_version(), 'platform': platform.platform(),
    'tf32': tf32_durumu(),
    'gecmis_maskeleme': 'YOK — RecBole 1.2.1 sıralı modelde full sort geçmişi maskelemez (K3 bulgusu)',
}, open(os.path.join(OUT, 'h03_ayrinti.json'), 'w'), indent=2, ensure_ascii=False, default=str)
print('[h03] metrics', json.dumps(metrics, ensure_ascii=False), flush=True)
