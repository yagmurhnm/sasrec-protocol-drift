"""H02 ikincil analiz (yalnız mevcut dosyalar; eğitim/değerlendirme yok, test kümesine bakılmaz)."""
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from statistics import mean, median, stdev

import numpy as np

W = sys.argv[1]
OUT = sys.argv[2]
RNG = np.random.default_rng(20261012)
B = 10000
P2_SEEDS = ['42', '2020']      # damgası/metrics'i olan tam koşumlar
P1_SEEDS = ['42', '1234', '2020']


def oku_csv(p):
    with open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def r6(x):
    return None if x is None else round(float(x), 6)


sonuc = {}

# ---------- P2 örnek düzeyi ----------
p2 = {}
met = {}
for s in P2_SEEDS:
    rd = f'{W}/runs/H02_P2_tam_s{s}'
    p2[s] = oku_csv(f'{rd}/valid_per_sample.csv')
    met[s] = json.load(open(f'{rd}/metrics.json'))
anahtar = [(r['user_id'], r['hedef_item_id']) for r in p2['42']]
for s in P2_SEEDS:
    assert [(r['user_id'], r['hedef_item_id']) for r in p2[s]] == anahtar, 'satır sırası farklı'
n_ornek = len(anahtar)
assert len(set(anahtar)) == n_ornek

# split dosyasıyla valid küme denetimi (yalnız 'valid' anahtarı kullanılır)
sp = json.load(open(f'{W}/data/splits/ml-1m_P2_TO_RS811.json'))
valid_split = sp['valid']
del sp
split_set = {(str(u), str(i)) for u, i, _ in valid_split}
ts_of = {(str(u), str(i)): int(t) for u, i, t in valid_split}
denetim = {
    'valid_ornek_csv': n_ornek, 'valid_ornek_split': len(valid_split),
    'kume_esit': set(anahtar) == split_set,
}
for s in ['42', '1234']:
    on = oku_csv(f'{W}/runs/H02_P2_onucus_s{s}/valid_per_sample.csv')
    denetim[f'onucus_s{s}_kume_esit'] = {(r['user_id'], r['hedef_item_id']) for r in on} == split_set

# seed başına doğrulama
seed_tab = {}
for s in P2_SEEDS:
    nd = np.array([float(r['ndcg@10']) for r in p2[s]])
    hit = np.array([int(r['hit@10']) for r in p2[s]])
    ku = defaultdict(list)
    for r, x in zip(p2[s], nd):
        ku[r['user_id']].append(x)
    seed_tab[s] = {
        'ornek_ort_ndcg': r6(nd.mean()), 'resmi_val_ndcg@10': met[s]['val_ndcg@10'],
        'kullanici_ort_ndcg': r6(np.mean([np.mean(v) for v in ku.values()])),
        'resmi_kullanici_ort': met[s]['val_ndcg@10_kullanici_ort'],
        'hit@10': r6(hit.mean()), 'resmi_hit@10': met[s]['val_hit@10'], 'resmi_mrr@10': met[s]['val_mrr@10'],
        'en_iyi_epoch': met[s]['en_iyi_epoch'], 'toplam_epoch': met[s]['toplam_epoch'],
        'cihaz_metrics': met[s]['cihaz'], 'devam_sayisi': met[s]['devam_sayisi'],
        'egitim_sure_sn': met[s]['egitim_sure_sn'], 'epoch_sure_sn': met[s]['epoch_sure_sn'],
        'tepe_bellek_mb': met[s]['tepe_bellek_mb'], 'param_sayisi': met[s]['param_sayisi'],
        'esit_skor_ornek': int(sum(int(r['esit_skor_sayisi']) > 0 for r in p2[s])),
    }
sonuc['seed'] = seed_tab
sonuc['denetim'] = denetim

# 2 seed ortalaması örnek başına
nd2 = np.mean([[float(r['ndcg@10']) for r in p2[s]] for s in P2_SEEDS], axis=0)
users = [u for u, _ in anahtar]
uid = sorted(set(users), key=int)
uix = {u: k for k, u in enumerate(uid)}
ui = np.array([uix[u] for u in users])
U = len(uid)
u_sum = np.bincount(ui, weights=nd2, minlength=U)
u_cnt = np.bincount(ui, minlength=U).astype(float)
u_mean = u_sum / u_cnt

# kullanıcı başına örnek sayısı
cnt = u_cnt.astype(int)
srt = np.sort(cnt)[::-1]
sonuc['ornek_dagilimi'] = {
    'P2_valid_ornek': int(cnt.sum()), 'P2_valid_kullanici': U,
    'P1_valid_ornek': 6040, 'P1_valid_kullanici': 6040,
    'kullanici_basina_ornek_min_q25_medyan_ort_q75_maks': [int(cnt.min()), float(np.percentile(cnt, 25)), float(np.median(cnt)),
                                                            round(float(cnt.mean()), 2), float(np.percentile(cnt, 75)), int(cnt.max())],
    'en_aktif_%10_kullanicinin_ornek_payi': round(float(srt[:math.ceil(U * 0.1)].sum() / cnt.sum()), 4),
    'en_aktif_%1_kullanicinin_ornek_payi': round(float(srt[:math.ceil(U * 0.01)].sum() / cnt.sum()), 4),
    'tek_ornekli_kullanici': int((cnt == 1).sum()),
}


def boot_p2(idx_users):
    s_ = u_sum[idx_users]; c_ = u_cnt[idx_users]
    return s_.sum() / c_.sum(), u_mean[idx_users].mean()


bs_ornek, bs_kull = np.empty(B), np.empty(B)
for b in range(B):
    idx = RNG.integers(0, U, U)
    bs_ornek[b], bs_kull[b] = boot_p2(idx)
p2_ornek, p2_kull = float(u_sum.sum() / u_cnt.sum()), float(u_mean.mean())


def ga(a):
    return [r6(np.percentile(a, 2.5)), r6(np.percentile(a, 97.5))]


# ---------- P1 kullanıcı düzeyi ----------
p1 = {}
for s in P1_SEEDS:
    rows = oku_csv(f'{W}/runs/baseline_ithal_s{s}/preds_valid.csv')
    p1[s] = {r['user_id']: (float(r['ndcg@10']), int(r['gecmis_uzunlugu'])) for r in rows}
p1_users = sorted(p1['42'], key=int)
p1_3 = np.array([mean(p1[s][u][0] for s in P1_SEEDS) for u in p1_users])
p1_2 = np.array([mean(p1[s][u][0] for s in P2_SEEDS) for u in p1_users])
p1_ix = {u: k for k, u in enumerate(p1_users)}
p1_resmi = {s: json.load(open(f'{W}/runs/baseline_ithal_s{s}/metrics.json'))['val_ndcg@10'] for s in P1_SEEDS}
ortak = np.array([p1_ix[u] for u in uid])  # P2 valid kullanıcıları P1'de
assert len(ortak) == U

N1 = len(p1_users)
bs_p1 = np.empty(B); bs_p1_alt = np.empty(B)
for b in range(B):
    bs_p1[b] = p1_3[RNG.integers(0, N1, N1)].mean()
# eşli: aynı 1,135 kullanıcıda P2 kullanıcı-ort - P1 (3 seed)
bs_esli = np.empty(B)
for b in range(B):
    idx = RNG.integers(0, U, U)
    bs_esli[b] = u_mean[idx].mean() - p1_3[ortak[idx]].mean()
# bağımsız: P2 örnek-ort (kullanıcı kümelemeli) - P1 (tüm kullanıcılar)
bs_delta = bs_ornek - bs_p1
bs_delta_kull = bs_kull - bs_p1

p1_3_ort = float(np.mean([p1_resmi[s] for s in P1_SEEDS]))
p1_alt = float(p1_3[ortak].mean())
p1_diger = float(np.delete(p1_3, ortak).mean())
sonuc['ana'] = {
    'P2_seed_degerleri': {s: met[s]['val_ndcg@10'] for s in P2_SEEDS},
    'P2_ort_std_n2': [round(mean(met[s]['val_ndcg@10'] for s in P2_SEEDS), 6), round(stdev(met[s]['val_ndcg@10'] for s in P2_SEEDS), 6)],
    'P2_kullanici_ort_seed': {s: met[s]['val_ndcg@10_kullanici_ort'] for s in P2_SEEDS},
    'P2_ornek_ort_2seed_yuvarlanmamis': r6(p2_ornek), 'P2_ornek_ort_GA95_kullanici_bootstrap': ga(bs_ornek),
    'P2_kullanici_ort_2seed': r6(p2_kull), 'P2_kullanici_ort_GA95': ga(bs_kull),
    'P1_seed_degerleri': p1_resmi, 'P1_ort_3seed': round(p1_3_ort, 6),
    'P1_kullanici_ort_3seed_yuvarlanmamis': r6(p1_3.mean()), 'P1_GA95': ga(bs_p1),
    'P1_kullanici_ort_2seed_42_2020': r6(p1_2.mean()),
}
# Δ (kart tanımı: 3 seed ortalaması farkı; burada n=2, RESMÎ DEĞİL)
d_resmi_n2 = mean(met[s]['val_ndcg@10'] for s in P2_SEEDS) - p1_3_ort
d_esli_seed = {s: round(met[s]['val_ndcg@10'] - p1_resmi[s], 6) for s in P2_SEEDS}
sonuc['delta'] = {
    'tanim': 'kart H02 kural 5: |mean3(val_P2) - mean3(val_P1)|; burada P2 n=2 (s42, s2020) -> kural resmî uygulanamaz',
    'P2n2_eksi_P1n3': round(d_resmi_n2, 6),
    'seed_esli_P2_eksi_P1': d_esli_seed,
    'seed_esli_ort': round(mean(d_esli_seed.values()), 6),
    'P2n2_eksi_P1_ayni_seedler': round(mean(met[s]['val_ndcg@10'] for s in P2_SEEDS) - mean(p1_resmi[s] for s in P2_SEEDS), 6),
    'GA95_bagimsiz_bootstrap_ornekort_eksi_P1': ga(bs_delta),
    'GA95_bagimsiz_bootstrap_kullaniciort_eksi_P1': ga(bs_delta_kull),
    'not_GA': 'P1 ve P2 valid kümeleri farklı birimler (kullanıcı başına 1 hedef / zaman dilimi); GA bağımsız kullanıcı bootstrap, seed varyansı dahil değil',
}
# s1234 duyarlılığı: sınıf sınırları için s1234'ün alması gereken değer aralığı (tahmin DEĞİL, aritmetik)
toplam2 = sum(met[s]['val_ndcg@10'] for s in P2_SEEDS)
sonuc['delta']['s1234_sinif_sinirlari'] = {
    'kucuk_etki_alt_sinir_(|Δ|>=0.003)': round(3 * (p1_3_ort + 0.003) - toplam2, 4),
    'iddia_tuttu_sinir_(Δ>=+0.01)': round(3 * (p1_3_ort + 0.01) - toplam2, 4),
    'aciklama': 's1234 bu iki değer arasında çıkarsa sınıf "küçük etki"; altındaysa "saptanmadı", üstündeyse "iddia tuttu". Δ<-0.003 için s1234 <= ' + str(round(3 * (p1_3_ort - 0.003) - toplam2, 4)),
}

# ayrıştırma (betimsel, toplamsal özdeşlik)
sonuc['ayristirma_betimsel'] = {
    'aciklama': 'P2 örnek-ort − P1 (6,040) = [P2 örnek-ort − P2 kullanıcı-ort] (ağırlık) + [P2 kullanıcı-ort − P1 aynı 1,135 kullanıcı] (bölme/zaman/train, sabit popülasyon) + [P1 1,135 − P1 6,040] (popülasyon). 2 seed P2, 3 seed P1. Post-hoc, kartın ablasyonu değil.',
    'toplam': r6(p2_ornek - p1_3.mean()),
    'agirlik_ornek_vs_kullanici': r6(p2_ornek - p2_kull),
    'bolme_sabit_populasyon': r6(p2_kull - p1_alt), 'bolme_sabit_populasyon_GA95_esli': ga(bs_esli),
    'populasyon': r6(p1_alt - p1_3.mean()),
    'P1_1135_kullanici': r6(p1_alt), 'P1_diger_4905_kullanici': r6(p1_diger),
}

# ---------- geçmiş uzunluğu ve aktivite ----------
inter = defaultdict(list)
with open(f'{W}/data/ml-1m/ml-1m.inter', encoding='utf-8') as f:
    next(f)
    for line in f:
        u, i, _, t = line.rstrip('\n').split('\t')
        inter[u].append((int(float(t)), i))
for u in inter:
    inter[u].sort()
valid_min = min(t for _, _, t in valid_split)
import bisect
gecmis, gecmis_ust = [], []
ts32 = {u: [float(np.float32(t)) for t, _ in inter[u]] for u in inter}
for (u, i) in anahtar:
    t = float(np.float32(ts_of[(u, i)]))
    gecmis.append(bisect.bisect_left(ts32[u], t)); gecmis_ust.append(bisect.bisect_right(ts32[u], t) - 1)
gecmis, gecmis_ust = np.array(gecmis), np.array(gecmis_ust)
girdi = np.array([int(r['girdi_uzunlugu']) for r in p2['42']])
sonuc['denetim']['girdi_uzunlugu_float32_es_araliginda'] = int(((np.minimum(gecmis, 50) <= girdi) & (girdi <= np.minimum(gecmis_ust, 50))).sum())
sonuc['denetim']['girdi_uzunlugu_dagilimi'] = {'<50': int((girdi < 50).sum()), '=50': int((girdi == 50).sum())}


def kova_tab(etiket, maske_listesi, isimler):
    t = {}
    for ad, m in zip(isimler, maske_listesi):
        if m.sum() == 0:
            continue
        sx = {s: r6(np.mean(np.array([float(r['ndcg@10']) for r in p2[s]])[m])) for s in P2_SEEDS}
        t[ad] = {'n_ornek': int(m.sum()), 'n_kullanici': int(len(set(ui[m]))), 'ndcg_ornek_ort_2seed': r6(nd2[m].mean()), 'seed': sx}
    return t


kv = [gecmis <= 50, (gecmis > 50) & (gecmis <= 200), gecmis > 200]
sonuc['gecmis_kovasi_P2'] = kova_tab('gecmis', kv, ['le50', '51_200', 'gt200'])
sonuc['gecmis_kovasi_P2']['tanim'] = 'örnek anındaki geçmiş = kullanıcının hedeften float32 zaman damgasında (RecBole sırası) KESİN önce gelen etkileşim sayısı (alt sınır; float32 eşleri hariç). girdi_uzunlugu 99,416 örneğin hepsinde [min(alt,50), min(üst,50)] eş aralığında'
# P1 kovaları (kullanıcı başına geçmiş, preds_valid gecmis_uzunlugu)
g1 = np.array([p1['42'][u][1] for u in p1_users])
sonuc['gecmis_kovasi_P1'] = {ad: {'n_kullanici': int(m.sum()), 'ndcg_3seed': r6(p1_3[m].mean())}
                             for ad, m in zip(['le50', '51_200', 'gt200'], [g1 <= 50, (g1 > 50) & (g1 <= 200), g1 > 200])}
# aktivite: kullanıcının valid penceresindeki örnek sayısı çeyrekleri
q = np.percentile(cnt, [25, 50, 75])
uq = np.digitize(cnt, q, right=True)  # 0..3
sq = uq[ui]
akt = {}
for k in range(4):
    m = sq == k
    um = uq == k
    akt[f'Q{k+1}'] = {'valid_ornek_araligi': [int(cnt[um].min()), int(cnt[um].max())], 'n_kullanici': int(um.sum()),
                     'ornek_payi': round(float(m.sum() / n_ornek), 4), 'ndcg_ornek_ort': r6(nd2[m].mean()),
                     'ndcg_kullanici_ort': r6(u_mean[um].mean()), 'P1_ayni_kullanicilar_3seed': r6(p1_3[ortak[um]].mean())}
sonuc['aktivite_ceyrek_P2'] = akt
sonuc['aktivite_ceyrek_P2']['tanim'] = 'çeyrek = kullanıcının P2 valid penceresindeki örnek sayısı (1,135 kullanıcı üzerinde)'

# soğuk hedef: train hedeflerinde hiç olmayan öğe
train_rows = defaultdict(list)
valid_pairs = split_set
for u, lst in inter.items():
    for t, i in lst:
        if t <= valid_min and (u, i) not in valid_pairs:
            train_rows[u].append((t, i))
train_items_all = {i for lst in train_rows.values() for _, i in lst}
train_hedef = {i for lst in train_rows.values() for _, i in sorted(lst)[1:]}
cold_all = np.array([i not in train_items_all for _, i in anahtar])
cold_hedef = np.array([i not in train_hedef for _, i in anahtar])
sonuc['soguk_hedef'] = {
    'train_satir': int(sum(len(v) for v in train_rows.values())),
    'train_hedef_sayisi_(kullanici_ilk_etkilesimi_haric)': int(sum(max(len(v) - 1, 0) for v in train_rows.values())),
    'valid_hedefi_train_hedeflerinde_yok': int(cold_hedef.sum()),
    'valid_hedefi_train_hic_yok': int(cold_all.sum()),
    'ndcg_soguk_hedef_2seed': r6(nd2[cold_hedef].mean()) if cold_hedef.any() else None,
    'manifest': 17,
}

# ---------- epoch kaydı / donanım segmentleri ----------
ep = {}
for s in P2_SEEDS:
    ek = json.load(open(f'{W}/runs/H02_P2_tam_s{s}/h02_ayrinti.json'))['epoch_kaydi']
    es = [e['epoch'] for e in ek]
    v = [e['valid_ndcg@10'] for e in ek]
    best = int(np.argmax(v))
    t4 = [e for e in ek if e['egitim_sn'] > 60]
    a100 = [e for e in ek if e['egitim_sn'] <= 60]
    ep[s] = {'bitisik_0_N': es == list(range(len(es))), 'argmax_epoch': es[best], 'argmax_deger': v[best],
             'metrics_en_iyi_epoch': met[s]['en_iyi_epoch'],
             'T4_epoch_sayisi': len(t4), 'T4_epoch_araligi': [t4[0]['epoch'], t4[-1]['epoch']] if t4 else None,
             'T4_ort_egitim_sn': round(mean(e['egitim_sn'] for e in t4), 2) if t4 else None,
             'A100_epoch_sayisi': len(a100), 'A100_epoch_araligi': [a100[0]['epoch'], a100[-1]['epoch']] if a100 else None,
             'A100_ort_egitim_sn': round(mean(e['egitim_sn'] for e in a100), 2) if a100 else None,
             'valid_epoch_75': v[75] if len(v) > 75 else None, 'valid_son': v[-1]}
sonuc['epoch_kaydi'] = ep

sonuc['_bootstrap'] = {'B': B, 'rng_seed': 20261012, 'birim': 'kullanıcı (P2: kullanıcı kümelemeli, örnek-ort = Σ/Σ)'}
json.dump(sonuc, open(OUT, 'w'), indent=2, ensure_ascii=False)
print(json.dumps(sonuc, indent=1, ensure_ascii=False))
