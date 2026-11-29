# Notebook Bölüm 8'in (hücre 16) birebir karşılığı: eğitilmiş best checkpoint, yeniden eğitim yok,
# yalnız valid/test değerlendirmesi 'full' yerine 'uni100'. Ayarlar hücre 12'deki BASE_CONFIG ile aynı.
import os, sys, json, functools
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
torch.use_deterministic_algorithms(True)
for name, alias in [('float_', np.float64), ('complex_', np.complex128),
                    ('unicode_', np.str_), ('bool8', np.bool_)]:
    if not hasattr(np, name):
        setattr(np, name, alias)
torch.load = functools.partial(torch.load, weights_only=False)  # kullanıcının kendi checkpoint'i

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_seed

data_path, ckpt_root, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = [int(s) for s in sys.argv[4:]]

BASE_CONFIG = {
    'reproducibility': True,
    'data_path': data_path,
    'load_col': {'inter': ['user_id', 'item_id', 'timestamp']},
    'train_neg_sample_args': None,
    'epochs': 300,
    'stopping_step': 10,
    'metrics': ['Recall', 'MRR', 'NDCG', 'Hit', 'Precision'],
    'topk': [10],
    'valid_metric': 'NDCG@10',
}
out = {}
for seed in seeds:
    model_file = os.path.join(ckpt_root, f'seed_{seed}', 'SASRec-best.pth')
    cfg = {**BASE_CONFIG, 'seed': seed, 'checkpoint_dir': os.path.join(os.getcwd(), 'ckpt_tmp'),
           'eval_args': {'split': {'LS': 'valid_and_test'}, 'order': 'TO', 'group_by': 'user',
                         'mode': {'valid': 'uni100', 'test': 'uni100'}}}
    config = Config(model='SASRec', dataset='ml-1m', config_dict=cfg)
    init_seed(config['seed'], config['reproducibility'])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = SASRec(config, train_data.dataset).to(config['device'])
    ckpt = torch.load(model_file, map_location=config['device'])
    model.load_state_dict(ckpt['state_dict'])
    model.load_other_parameter(ckpt.get('other_parameter'))
    trainer = Trainer(config, model)
    v = trainer.evaluate(valid_data, load_best_model=False, show_progress=False)
    t = trainer.evaluate(test_data, load_best_model=False, show_progress=False)
    out[seed] = {'checkpoint': model_file, 'device': str(config['device']),
                 'sampled_valid': {k: round(float(x), 4) for k, x in v.items()},
                 'sampled_test': {k: round(float(x), 4) for k, x in t.items()}}
    print(seed, 'valid', out[seed]['sampled_valid'], '\n     test', out[seed]['sampled_test'], flush=True)
    json.dump(out, open(out_json, 'w'), indent=2)
