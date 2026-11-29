"""P2 kesit sınırlarında float32 sıralamasının ham saniyeye göre yanlış tarafa koyduğu etkileşimler (yalnız zaman damgası; metrik yok)."""
import json, sys
import numpy as np
W = sys.argv[1]
sp = json.load(open(f'{W}/data/splits/ml-1m_P2_TO_RS811.json'))
V = {(int(u), int(i)): int(t) for u, i, t in sp['valid']}
T = {(int(u), int(i)): int(t) for u, i, t in sp['test']}   # yalnız zaman damgası sayımı için
del sp
rows = []
with open(f'{W}/data/ml-1m/ml-1m.inter') as f:
    next(f)
    for l in f:
        u, i, _, t = l.rstrip('\n').split('\t'); rows.append((int(u), int(i), int(float(t))))
part = np.array([1 if (u, i) in V else 2 if (u, i) in T else 0 for u, i, _ in rows])
# kullanıcının ilk etkileşimi (RecBole sırası: float32 ts, eşitlikte dosya sırası) hiçbir kümede hedef değil -> -1
ilk = {}
for k, (u, i, t) in enumerate(rows):
    key = (int(np.float32(t)), k)
    if u not in ilk or key < ilk[u][0]:
        ilk[u] = (key, k)
ilk_idx = np.array([v[1] for v in ilk.values()])
assert (part[ilk_idx] == 0).all(), 'ilk etkileşim valid/test listesinde'
part[ilk_idx] = -1
o0 = {'kullanici_ilk_etkilesim_hedef_degil': int(len(ilk_idx)),
      'bunlardan_ham_ts_valid_baslangicindan_sonra': int((np.array([rows[k][2] for k in ilk_idx]) > min(V.values())).sum())}
ts = np.array([t for _, _, t in rows]); t32 = ts.astype(np.float32).astype(np.int64)
assert all(V[(u, i)] == t for u, i, t in rows if (u, i) in V)
n = {k: int((part == k).sum()) for k in (0, 1, 2)}
o = {'hedef_sayisi': {'train': n[0], 'valid': n[1], 'test': n[2]}, **o0}
def sinir(a, b, ad):
    A, Bm = ts[part == a], ts[part == b]
    r = {f'{ad}_ham_max_once': int(A.max()), f'{ad}_ham_min_sonra': int(Bm.min()),
         'once_kumede_sonra_kumenin_min_ham_sn_sinden_buyuk': int((A > Bm.min()).sum()),
         'sonra_kumede_once_kumenin_max_ham_sn_sinden_kucuk': int((Bm < A.max()).sum())}
    # ideal ham-saniye kesiti (aynı küme boyları, kararlı): sınır saniyesi t*
    allv = np.sort(np.concatenate([A, Bm]), kind='stable'); tstar = allv[len(A) - 1]
    r['ideal_ham_kesit_saniyesi'] = int(tstar)
    r['yanlis_taraf_once_kumede_(ham>t*)'] = int((A > tstar).sum())
    r['yanlis_taraf_sonra_kumede_(ham<t*)'] = int((Bm < tstar).sum())
    r['sinir_saniyesinde_es_(belirsiz)'] = int((A == tstar).sum() + (Bm == tstar).sum())
    fa, fb = t32[part == a], t32[part == b]
    r['float32_once_max_<=_sonra_min'] = bool(fa.max() <= fb.min())
    r['sinir_float32_kovasini_paylasan_satir'] = int((fa == fb.min()).sum() + (fb == fb.min()).sum()) if fa.max() == fb.min() else 0
    return r
o['train_valid'] = sinir(0, 1, 'tv')
o['valid_test'] = sinir(1, 2, 'vt')
# yanlış taraftaki valid örneklerinin kimliği (ndcg etkisi için)
tv = o['train_valid']; vt = o['valid_test']
bad_valid = [(u, i) for (u, i, t), p in zip(rows, part) if p == 1 and (t < tv['ideal_ham_kesit_saniyesi'] or t > vt['ideal_ham_kesit_saniyesi'])]
o['ham_ideal_kesite_gore_yanlis_taraftaki_valid'] = [list(x) for x in bad_valid]
o['ham_siraya_gore_uyumsuz_valid_sayisi'] = len(bad_valid)
print(json.dumps(o, indent=1))
json.dump(o, open(sys.argv[2], 'w'), indent=1)
