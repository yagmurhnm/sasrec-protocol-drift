#!/usr/bin/env python3
"""H03 duman testi — epoch süresi ölçümü (MAX_ITEM_LIST_LENGTH taraması).

Amaç yalnız MALİYET ölçümü: her uzunluk için bir eğitim epoch'unun duvar-saati süresi, bir tam
validation değerlendirmesinin süresi ve tepe GPU belleği. Hipotez sonucu değildir; test kümesi
hiç değerlendirilmez. Ayarlar baseline ile aynıdır (RecBole 1.2.1 varsayılanları + zorunlu
override'lar + aynı determinizm ayarları), yalnız MAX_ITEM_LIST_LENGTH değişir.

    python scripts/duman_sure.py --data-path data/ --uzunluk 50 200 --cikti sonuclar/duman-h03.json --gpu-zorunlu
    python scripts/duman_sure.py --data-path data/ --uzunluk 50 200 --max-batch 20 --cikti ...   # yerel kısa ölçüm

--max-batch verilirse epoch süresi ilk N adımın (ilk 2 adım ısınma, atılır) ortalamasından
tahmin edilir ve "tahmin" diye işaretlenir; verilmezse tam epoch ölçülür.
"""
import os
import sys

SEED = 2020
if os.environ.get('PYTHONHASHSEED') != str(SEED):
    os.environ['PYTHONHASHSEED'] = str(SEED)
    os.execv(sys.executable, [sys.executable] + sys.argv)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import datetime as dt
import functools
import json
import platform
import time

import numpy as np
import torch

for name, alias in [('float_', np.float64), ('complex_', np.complex128),
                    ('unicode_', np.str_), ('bool8', np.bool_)]:
    if not hasattr(np, name):
        setattr(np, name, alias)
torch.load = functools.partial(torch.load, weights_only=False)
torch.use_deterministic_algorithms(True)

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_seed

ap = argparse.ArgumentParser()
ap.add_argument('--data-path', required=True)
ap.add_argument('--uzunluk', type=int, nargs='+', default=[50, 200])
ap.add_argument('--max-batch', type=int, default=None)
ap.add_argument('--cikti', required=True)
ap.add_argument('--gpu-zorunlu', action='store_true')
args = ap.parse_args()

if args.gpu_zorunlu and not torch.cuda.is_available():
    sys.exit('HATA: --gpu-zorunlu verildi ama CUDA yok (Colab: Çalışma zamanı → T4 GPU). Ölçüm yapılmadı.')

BASE_CONFIG = {
    'reproducibility': True,
    'data_path': args.data_path,
    'load_col': {'inter': ['user_id', 'item_id', 'timestamp']},
    'train_neg_sample_args': None,
    'epochs': 1,
    'stopping_step': 10,
    'metrics': ['Recall', 'MRR', 'NDCG', 'Hit', 'Precision'],
    'topk': [10],
    'valid_metric': 'NDCG@10',
    'seed': SEED,
    'show_progress': False,
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


sonuc = {
    'amac': 'H03 duman: epoch süresi ölçümü (maliyet), hipotez sonucu değil; test değerlendirilmedi',
    'zaman_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
    'platform': platform.platform(),
    'python': platform.python_version(),
    'torch': torch.__version__,
    'cuda': torch.cuda.is_available(),
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'seed': SEED,
    'max_batch': args.max_batch,
    'olcumler': {},
}

for L in args.uzunluk:
    cfg = Config(model='SASRec', dataset='ml-1m',
                 config_dict={**BASE_CONFIG, 'MAX_ITEM_LIST_LENGTH': L})
    init_seed(cfg['seed'], cfg['reproducibility'])
    dataset = create_dataset(cfg)
    train_data, valid_data, _test_data = data_preparation(cfg, dataset)
    init_seed(cfg['seed'] + cfg['local_rank'], cfg['reproducibility'])
    model = SASRec(cfg, train_data.dataset).to(cfg['device'])
    trainer = Trainer(cfg, model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    n_batch = len(train_data)
    model.train()
    adim_sureleri = []
    sync()
    t_epoch = time.perf_counter()
    for i, inter in enumerate(train_data):
        if args.max_batch is not None and i >= args.max_batch:
            break
        t0 = time.perf_counter()
        inter = inter.to(cfg['device'])
        trainer.optimizer.zero_grad()
        loss = model.calculate_loss(inter)
        loss.backward()
        trainer.optimizer.step()
        sync()
        adim_sureleri.append(time.perf_counter() - t0)
    epoch_olculen = time.perf_counter() - t_epoch

    if args.max_batch is None:
        epoch_s, tur = epoch_olculen, 'tam_epoch'
    else:
        isinmis = adim_sureleri[2:] or adim_sureleri
        epoch_s, tur = float(np.mean(isinmis)) * n_batch, 'tahmin_ilk_adimlardan'

    sync()
    t0 = time.perf_counter()
    valid = trainer.evaluate(valid_data, load_best_model=False, show_progress=False)
    sync()
    valid_s = time.perf_counter() - t0

    sonuc['olcumler'][str(L)] = {
        'MAX_ITEM_LIST_LENGTH': L,
        'adim_sayisi_epoch': n_batch,
        'olculen_adim': len(adim_sureleri),
        'epoch_train_s': round(epoch_s, 1),
        'epoch_train_tur': tur,
        'valid_eval_s': round(valid_s, 1),
        'epoch_toplam_s': round(epoch_s + valid_s, 1),
        'tepe_gpu_bellek_mb': round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        # yalnız tam epoch'ta anlamlı (beklenti.json duman aralığına girdi); kısmi epoch'ta bilgi amaçlı
        'valid_ndcg@10_1epoch': round(float(valid['ndcg@10']), 4),
    }
    print(json.dumps(sonuc['olcumler'][str(L)], ensure_ascii=False), flush=True)
    del model, trainer, train_data, valid_data, _test_data, dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

u = [str(x) for x in args.uzunluk]
if '50' in u:
    for k in u:
        sonuc['olcumler'][k]['oran_L50e_gore'] = round(
            sonuc['olcumler'][k]['epoch_toplam_s'] / sonuc['olcumler']['50']['epoch_toplam_s'], 2)

os.makedirs(os.path.dirname(os.path.abspath(args.cikti)), exist_ok=True)
json.dump(sonuc, open(args.cikti, 'w'), indent=2, ensure_ascii=False)
print('Kaydedildi:', args.cikti)
