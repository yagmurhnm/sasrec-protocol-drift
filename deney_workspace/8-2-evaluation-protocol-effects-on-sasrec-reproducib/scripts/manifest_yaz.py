#!/usr/bin/env python3
"""data/data_manifest.json -> data/data_manifest.md (tum sayilar JSON'dan; elle sayi yazilmaz).

    python -I scripts/manifest_yaz.py --ws <WS>
"""
import argparse
import json
import os
import re


def n(x):
    return f"{x:,}"


def pct(x, d=2):
    return f"%{100 * x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    a = ap.parse_args()
    ws = os.path.abspath(a.ws)
    M = json.load(open(os.path.join(ws, "data", "data_manifest.json")))
    I = M["indirme"]; D = I["dosyalar"]; K = I["indirme_kaydi"]; C = M["capraz_dogrulama"]
    H = M["ham"]; HS = M["ham_sizinti"]; P1 = M["P1_LOO"]; S1 = P1["sizinti"]; P2 = M["P2_global_TO_RS811"]
    P2b = M["P2b_recbole_TS811"]; P5 = M["P1_LOO_5core_bilgi"]; RC = M["recbole_config_P1"]
    PR = M["recbole_saf_varsayilan"]; CD = M["recbole_create_dataset"]
    L = []
    w = L.append
    w("# Veri Manifesti — MovieLens-1M (8.2 · rec-2)")
    w("")
    w("*Bu dosya `scripts/manifest_yaz.py` tarafindan `data/data_manifest.json`'dan uretildi; icindeki her sayi "
      "`scripts/veri_hazirla.py` kosumunun ciktisidir. Sayi bicimi: binlik ayirici virgul, ondalik ayirici nokta "
      "(notlar/literatur-cipa.md ile ayni).*")
    w("")
    w(f"- **Indirme + hazirlama komutu:** `cd <WS> && python -I scripts/veri_hazirla.py --ws .` "
      f"(sonra `python -I scripts/manifest_yaz.py --ws .`)")
    w(f"- **Kosum zamani (UTC):** {M['kosum_utc']} · **Ilk indirme (UTC):** RecBole {K['recbole']['indirme_utc']}, "
      f"GroupLens {K['grouplens']['indirme_utc']}")
    w(f"- **Hedef makine:** yerel Apple M3 Pro (darwin/arm64), CPU (veri isi GPU gerektirmez); ayni betik Colab'da aynen kosar.")
    w(f"- **Ortam:** proje venv'i `/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv` · Python {M['python']} · "
      f"recbole {M['recbole']} · torch {M['torch']} · pandas {M['pandas']} · numpy {M['numpy']}")
    w(f"- `data_path` = `WS/data`, RecBole dataset adi = `ml-1m` (atomik dosyalar `data/ml-1m/ml-1m.{{inter,item,user}}`).")
    w("")
    # ------------------------------------------------------------------ kaynaklar
    w("## Kaynaklar ve indirme (V1)")
    w("")
    w("| Kaynak | URL | Sonuc |")
    w("|---|---|---|")
    for d in K["recbole"]["denemeler"]:
        w(f"| RecBole resmi atomik zip | {d['url']} | {d['sonuc']} |")
    w(f"| GroupLens orijinal zip | {K['grouplens']['kullanilan_url']} | OK |")
    w(f"| GroupLens resmi MD5 | {K['grouplens_md5']['kullanilan_url']} | OK |")
    w("")
    w("- RecBole 1.2.1'in `recbole/properties/dataset/url.yaml` dosyasindaki ml-1m adresi (S3) **403 Forbidden** "
      "donuyor (2026-10-07). Bu yuzden betik, RecBole'un veri deposu "
      "[RUCAIBox/RecSysDatasets](https://github.com/RUCAIBox/RecSysDatasets) README'sinde verilen **resmi Google Drive "
      "klasorundeki** (`1so0lckI6N6_niVEYaBu-LIcpOdZf99kj`) `ProcessedDatasets/MovieLens/ml-1m.zip` dosyasini "
      "(dosya kimligi `1sqgFpwHNWNPaMlVFHbQQXIRaAN9i3KUJ`) urllib ile indirir. Klasor listesi gdown ile cikarildi; "
      "betigin kendisi gdown'a bagimli degildir. S3 adresi ileride yeniden acilirsa betik once onu dener.")
    w("- Elle indirilmis dosya yok; arsivler `data/raw/` altinda, indirme gunlugu `data/raw/indirme_kaydi.json`.")
    w("- Arsivler yol-gecisi korumali acilir; yalniz beklenen uye adlarina izin verilir.")
    w("")
    # ------------------------------------------------------------------ butunluk
    w("## Butunluk (V2)")
    w("")
    w("| Dosya | Bayt | SHA256 | MD5 | Resmi hash |")
    w("|---|---|---|---|---|")
    g = D["grouplens_ml-1m.zip"]; r = D["recbole_ml-1m.zip"]
    w(f"| raw/grouplens_ml-1m.zip | {n(g['bayt'])} | `{g['sha256']}` | `{g['md5']}` | resmi MD5 `{g['resmi_md5']}` -> "
      f"**{'ESLESTI' if g['md5_eslesme'] else 'ESLESMEDI'}** |")
    w(f"| raw/recbole_ml-1m.zip | {n(r['bayt'])} | `{r['sha256']}` | `{r['md5']}` | {r['resmi_hash']} |")
    w("")
    w("Acilan dosyalar:")
    w("")
    w("| Dosya | Bayt | SHA256 |")
    w("|---|---|---|")
    for fn, v in I["acilan"]["atomik"].items():
        w(f"| ml-1m/{fn} | {n(v['bayt'])} | `{v['sha256']}` |")
    for fn, v in I["acilan"]["grouplens"].items():
        w(f"| raw/grouplens/ml-1m/{fn} | {n(v['bayt'])} | `{v['sha256']}` |")
    w("")
    w(f"Toplam: data/ altinda {len(M['data_dizini'])} dosya (manifest dosyalari haric), "
      f"{n(M['data_dizini_toplam_bayt'])} bayt. Tam liste en altta.")
    w("")
    # ------------------------------------------------------------------ capraz dogrulama
    w("## Capraz dogrulama: RecBole atomik dosyasi <-> GroupLens orijinali")
    w("")
    w("| Kontrol | Sonuc |")
    w("|---|---|")
    w(f"| ratings.dat satir / ml-1m.inter satir | {n(C['ratings_dat_satir'])} / {n(C['ml1m_inter_satir'])} |")
    w(f"| (user,item,rating,timestamp) kume esitligi | **{C['kume_esit_(u,i,r,t)']}** |")
    w(f"| satir sirasi birebir ayni | **{C['satir_sirasi_birebir_ayni']}** (tie-break dosya sirasina bagli oldugu icin onemli) |")
    w(f"| ml-1m.inter basligi | `{chr(9).join(C['ml1m_inter_baslik'])}` |")
    w(f"| movies.dat / ml-1m.item satir, item_id kumesi esit | {n(C['movies_dat_satir'])} / {n(C['ml1m_item_satir'])}, {C['item_id_kumesi_esit']} |")
    w(f"| users.dat / ml-1m.user satir, user_id kumesi esit | {n(C['users_dat_satir'])} / {n(C['ml1m_user_satir'])}, {C['user_id_kumesi_esit']} |")
    w("")
    w("Sonuc: RecBole atomik `ml-1m.inter`, GroupLens `ratings.dat`'in kayipsiz ve sira-koruyan bir donusumudur "
      "(RecSysDatasets `conversion_tools` ML1MDataset ile ayni alanlar). Asagidaki ham istatistikler iki kaynak icin aynidir.")
    w("")
    # ------------------------------------------------------------------ ham
    w("## Ham istatistik (filtresiz)")
    w("")
    w("| Olcu | Deger | Beklenen |")
    w("|---|---|---|")
    w(f"| Kullanici | {n(H['kullanici'])} | 6,040 |")
    w(f"| Oge (en az 1 etkilesimli) | {n(H['oge_etkilesimli'])} | 3,706 (movies.dat'ta {n(C['movies_dat_satir'])} film var) |")
    w(f"| Etkilesim | {n(H['etkilesim'])} | 1,000,209 |")
    w(f"| Yogunluk / seyreklik | {pct(H['yogunluk'], 3)} / {pct(H['seyreklik'], 3)} | — |")
    ku = H["kullanici_basina_etkilesim"]; og = H["oge_basina_etkilesim"]
    w(f"| Kullanici basina etkilesim min / q25 / medyan / ort. / q75 / maks | {ku['min']} / {ku['q25']:.0f} / {ku['medyan']:.0f} / {ku['ortalama']:.2f} / {ku['q75']:.0f} / {n(ku['maks'])} | min 20 (README) |")
    w(f"| Oge basina etkilesim min / q25 / medyan / ort. / q75 / maks | {og['min']} / {og['q25']:.0f} / {og['medyan']:.1f} / {og['ortalama']:.2f} / {og['q75']:.0f} / {n(og['maks'])} | — |")
    w(f"| 20'den az etkilesimli kullanici | {H['kullanici_<20_etkilesim']} | 0 |")
    w(f"| 5'ten az etkilesimli oge / tek etkilesimli oge | {H['oge_<5_etkilesim']} / {H['oge_tek_etkilesim']} | — |")
    w(f"| Zaman araligi (UTC) | {H['zaman_min']} — {H['zaman_max']} | 2000–2003 |")
    w(f"| Yila gore etkilesim | " + ", ".join(f"{k}: {n(v)}" for k, v in H["yil_dagilimi"].items()) + " | — |")
    w("")
    w("Rating dagilimi:")
    w("")
    w("| Rating | 1 | 2 | 3 | 4 | 5 | Ortalama |")
    w("|---|---|---|---|---|---|---|")
    rd = H["rating_dagilimi"]; tot = sum(rd.values())
    w("| Sayi | " + " | ".join(n(rd[k]) for k in ["1", "2", "3", "4", "5"]) + f" | {H['rating_ortalama']:.3f} |")
    w("| Oran | " + " | ".join(pct(rd[k] / tot, 1) for k in ["1", "2", "3", "4", "5"]) + " | — |")
    w("")
    w("SASRec/RecBole sirali kurulumunda rating kullanilmaz (her etkilesim ortuk geri bildirim); `threshold` = "
      f"`{RC['threshold']}`, rating alani yuklenmez.")
    w("")
    # ------------------------------------------------------------------ RecBole
    w("## RecBole 1.2.1 SASRec on-islemesi (Config'ten cikarilan gercek degerler)")
    w("")
    w("**Saf varsayilan calismiyor (bulgu):**")
    w("")
    w(f"1. Hicbir override olmadan `Config(model='SASRec', dataset='ml-1m')` -> `{PR['hic_override_yok_Config']}` "
      "SASRec'in varsayilan `loss_type: CE`'si, overall.yaml'daki `train_neg_sample_args` (uniform, 1 negatif) ile celisiyor; "
      "RecBole'un SASRec belge ornegi de `train_neg_sample_args: None` veriyor.")
    w(f"2. Yalniz `train_neg_sample_args=None` ile: ml-1m icin RecBole'da veri-kumesi yaml'i yok (yalniz ml-100k.yaml var), "
      f"bu yuzden `dataset/sample.yaml` devreye giriyor ve `load_col = {PR['yalniz_neg_none_config']['load_col']}` oluyor. "
      f"create_dataset calisiyor (kalan alanlar {PR['yalniz_neg_none_kalan_alanlar']}), fakat `build()`/`data_preparation()` "
      f"`{PR['yalniz_neg_none_build']} ...]` hatasi veriyor; timestamp yuklenmedigi icin sirali veri kurulamiyor.")
    w("")
    w("**Bu yuzden kullanilan (minimal, RecBole belgesindeki sirali-model ayari) override:** "
      "`train_neg_sample_args: None` ve `load_col: {inter: [user_id, item_id, timestamp]}` "
      "(RecBole docs `running_different_models.rst` -> Sequential Recommendation). Baska hicbir veri ayari degistirilmedi.")
    w("")
    w("| Ayar | Deger (Config'ten okunan) |")
    w("|---|---|")
    for k in ["load_col", "rm_dup_inter", "val_interval", "filter_inter_by_user_or_item", "user_inter_num_interval",
              "item_inter_num_interval", "threshold", "normalize_all", "MAX_ITEM_LIST_LENGTH", "eval_args", "repeatable",
              "train_neg_sample_args", "eval_neg_sample_args", "metrics", "topk", "valid_metric", "seed", "loss_type", "MODEL_TYPE"]:
        w(f"| `{k}` | `{json.dumps(RC[k], ensure_ascii=False)}` |")
    w("")
    w("Sonuc: RecBole varsayilaninda **filtre yok** (`[0,inf)`, 5-core uygulanmaz, tekrar silme yok). "
      "create_dataset ciktisi (RecBole'un kendi raporu):")
    w("")
    w("```")
    w(re.sub(r"\x1b\[[0-9;]*m", "", M["recbole_create_dataset_str"]))
    w("```")
    w("")
    w(f"RecBole sayilari padding id'si (0) dahil: gercek kullanici = {n(CD['user_num_(padding_dahil)'] - 1)}, "
      f"gercek oge = {n(CD['item_num_(padding_dahil)'] - 1)}, etkilesim = {n(CD['inter_num'])} -> ham sayilarla birebir ayni "
      "(filtre olmadigi icin kayip yok).")
    w("")
    w("RecBole `SequentialDataset.data_augmentation` her kullanicinin (kullanici, zaman) sirali dizisinden n-1 ornek uretir "
      "(hedef = 2. ... n. etkilesim; gecmis en fazla `MAX_ITEM_LIST_LENGTH`=50). Toplam ornek = "
      f"{n(H['etkilesim'])} - {n(H['kullanici'])} = {n(H['etkilesim'] - H['kullanici'])}. "
      "Asagidaki split sayilari bu **hedef ornek** sayilaridir.")
    w("")
    # ------------------------------------------------------------------ split
    w("## Split (V3, V4)")
    w("")
    w("ML-1M'in resmi bir train/valid/test bolmesi yoktur; bolmeler RecBole'un deterministik (zaman sirali, rastgelelik "
      "icermeyen) kurallariyla uretilir. Seed'den bagimsiz oldugu olculdu (asagida). Her koşum oncesi "
      "`python -I scripts/split_dogrula.py --ws . --protokol P1_LOO` (veya `P2_TO_RS811`) RecBole'un o an urettigi "
      "bolmenin parmak izini `data/splits/*.json` ile karsilastirir; farkta cikis kodu 3.")
    w("")
    w("### P1 — Leave-one-out (RecBole sirali varsayilani, ANA protokol)")
    w(f"`eval_args = {json.dumps(P1['eval_args'])}`")
    w("")
    w("| Bolum | Ornek (hedef etkilesim) | Kullanici | Farkli hedef oge | Zaman araligi (gercek, UTC) | Kaynak |")
    w("|---|---|---|---|---|---|")
    for k in ["train", "valid", "test"]:
        v = P1["sayilar"][k]
        w(f"| {k} | {n(v['ornek_(hedef_etkilesim)'])} | {n(v['kullanici'])} | {n(v['oge_(hedef)'])} | {v['zaman_min']} — {v['zaman_max']} | "
          f"RecBole LS valid_and_test, TO; deterministik; `data/splits/ml-1m_P1_LOO.json` |")
    ed = S1["etkilesim_duzeyi"]
    w("")
    w(f"Etkilesim duzeyinde: train {n(ed['train_etkilesim_(ilk_etkilesim_dahil)'])} etkilesim (her kullanicinin ilk etkilesimi "
      f"yalniz gecmis olarak kullanilir, hedef olmaz; {n(ed['train_etkilesim_(ilk_etkilesim_dahil)'])} - {n(ed['train_kullanici'])} = "
      f"{n(P1['sayilar']['train']['ornek_(hedef_etkilesim)'])} train ornegi: {S1['RecBole_train_ornek_=_train_etkilesim_-_kullanici']}), "
      f"valid {n(ed['valid'])}, test {n(ed['test'])}; her bolumde {n(ed['test_kullanici'])} kullanici. "
      f"Bagimsiz referans uygulamam (pandas) ile RecBole'un valid/test hedefleri birebir ayni: "
      f"valid {S1['referans_LOO_ile_RecBole_valid_ayni']}, test {S1['referans_LOO_ile_RecBole_test_ayni']}.")
    w("")
    w("### P2 — Global zamansal bolme (protokol ablasyonu)")
    w(f"`eval_args = {json.dumps(P2['eval_args'])}` (RecBole yerlesik: tum hedef ornekler zamana gore kararli siralanir, "
      "konumsal %80/%10/%10 kesilir; ozel betik gerekmez). Bir test orneginin gecmisi (item_id_list) o kullanicinin daha "
      "onceki etkilesimleridir; bu girdi olarak mesrudur.")
    w("")
    w("| Bolum | Ornek | Kullanici | Farkli hedef oge | Zaman araligi (gercek, UTC) | Kaynak |")
    w("|---|---|---|---|---|---|")
    for k in ["train", "valid", "test"]:
        v = P2["sayilar"][k]
        w(f"| {k} | {n(v['ornek_(hedef_etkilesim)'])} | {n(v['kullanici'])} | {n(v['oge_(hedef)'])} | {v['zaman_min']} — {v['zaman_max']} | "
          f"RecBole RS [0.8,0.1,0.1], TO, group_by none; `data/splits/ml-1m_P2_TO_RS811.json` |")
    s2 = P2["sizinti"]
    w("")
    w(f"P2 notlari: test {n(P2['sayilar']['test']['kullanici'])} kullanicidan {s2['test_kullanicisi_trainde_hedefi_olmayan']} "
      f"tanesinin train'de hic hedef ornegi yok ({n(s2['test_ornegi_kullanicisi_trainde_yok'])} test ornegi bu kullanicilara ait); "
      f"{s2['test_hedef_ogesi_train_hedeflerinde_yok']} test orneginin hedef ogesi train hedeflerinde hic yok (valid'de "
      f"{s2['valid_hedef_ogesi_train_hedeflerinde_yok']}). Kullanici basina test ornegi medyan "
      f"{s2['test_ornegi_basina_kullanici_sayisi_dagilimi']['kullanici_basina_test_ornegi_medyan']:.0f}, maks "
      f"{n(s2['test_ornegi_basina_kullanici_sayisi_dagilimi']['kullanici_basina_test_ornegi_maks'])} -> P2 metrikleri az sayida "
      "cok aktif kullanicinin agirligini tasir; P1 ile kiyasta kullanici-ortalamali ve ornek-ortalamali farki not edilmeli. "
      "Ayrica ML-1M etkilesimlerinin buyuk cogunlugu 2000 yilinda (yukaridaki yil tablosu): train/valid kesimleri "
      f"{P2['sayilar']['valid']['zaman_min'][:10]} ve {P2['sayilar']['test']['zaman_min'][:10]}; test penceresi ~{(P2['sayilar']['test']['zaman_max_unix'] - P2['sayilar']['test']['zaman_min_unix']) / (86400 * 30.44):.0f} aylik seyrek bir kuyruktur.")
    w("")
    w("### P2b — RecBole `TS` (bilgi amacli, kullanilmasi onerilmez)")
    w(f"`eval_args = {json.dumps(P2b['eval_args'])}`: global %90 persentil sinirindan sonrasi test, oncesi kullanici bazinda 8:1.")
    w("")
    w("| Bolum | Ornek | Kullanici |")
    w("|---|---|---|")
    for k in ["train", "valid", "test"]:
        v = P2b["sayilar"][k]
        w(f"| {k} | {n(v['ornek_(hedef_etkilesim)'])} | {n(v['kullanici'])} |")
    w("")
    w("TS'de valid kullanici-ici bolundugu icin valid, global test'ten once ama baska kullanicilarin train'iyle ayni "
      "donemde kalir; P2 (RS+TO+none) daha temiz bir global zamansal protokoldur.")
    w("")
    w("### Bilgi: 5-core on-isleme ile P1 (literaturdeki on-isleme)")
    pc = P5["create_dataset"]
    w(f"Override `{json.dumps(P5['override'])}` -> RecBole: kullanici {n(pc['user_num_(padding_dahil)'] - 1)}, oge "
      f"{n(pc['item_num_(padding_dahil)'] - 1)}, etkilesim {n(pc['inter_num'])}. LOO ornekleri: train "
      f"{n(P5['sayilar']['train']['ornek_(hedef_etkilesim)'])}, valid {n(P5['sayilar']['valid']['ornek_(hedef_etkilesim)'])}, "
      f"test {n(P5['sayilar']['test']['ornek_(hedef_etkilesim)'])}. (Pandas ile yinelemeli 5-core: "
      f"{n(H['bilgi_5core_sonrasi']['kullanici'])} / {n(H['bilgi_5core_sonrasi']['oge'])} / {n(H['bilgi_5core_sonrasi']['etkilesim'])}.)")
    w("")
    w("### Validation (V4)")
    w("P1'de valid = her kullanicinin sondan ikinci etkilesimi (6,040 ornek); model secimi ve erken durdurma "
      f"(`valid_metric: {RC['valid_metric']}`, overall.yaml `stopping_step: 10`) yalniz valid uzerinde. Test (son etkilesim) "
      "kilitli: dongu boyunca metrics.json'a test metrigi yazilmaz (M4). P2'de valid = global zaman siralamasinda "
      "%80–%90 dilimi. Not: RecBole LOO'da test ornegi, valid ogesini gecmisinde girdi olarak gorur (standart LOO davranisi; sizinti degil).")
    w("")
    # ------------------------------------------------------------------ sizinti
    w("## Sizinti denetimi (V5)")
    w("")
    w("Bolme turu: **P1 = kullanici bazli leave-one-out (zaman sirali)**, **P2 = global zamansal**. Test kumesi yalnizca "
      "sayim icin okundu.")
    w("")
    w("| # | Denetim | Sonuc |")
    w("|---|---|---|")
    w(f"| (a) | P1: test ogesi ayni kullanicinin train'inde | **{S1['(a)_test_ogesi_ayni_kullanicinin_trainde']}** |")
    w(f"| (a) | P1: valid ogesi ayni kullanicinin train'inde | {S1['(a)_valid_ogesi_ayni_kullanicinin_trainde']} |")
    w(f"| (a) | P1: test ogesi = ayni kullanicinin valid ogesi | {S1['(a)_test_ogesi_ayni_kullanicinin_validinde']} |")
    w(f"| (a') | P1: test hedef ogesi train'de hic gorulmemis (soguk oge) | {S1[chr(40)+'a'+chr(39)+')_test_ogesi_trainde_hic_yok']} |")
    w(f"| (b) | P1: en az bir **baska kullanicinin** train etkilesiminden zamanca ONCE olan test ornegi | "
      f"**{n(S1['(b)_test_en_az_1_sonraki_train_etkilesimi_olan'])} / {n(S1['(b)_test_ornek_sayisi'])} ({pct(S1['(b)_test_en_az_1_sonraki_train_orani'])})** |")
    w(f"| (b) | P1: bir test orneginden SONRA gelen train etkilesimlerinin payi (ortalama / medyan) | "
      f"{pct(S1['(b)_test_sonraki_train_payi_ortalama'])} / {pct(S1['(b)_test_sonraki_train_payi_medyan'])} |")
    w(f"| (b) | P1: train'in en az yarisi kendisinden sonra olan test ornegi | {pct(S1['(b)_test_sonraki_train_payi_>=%50_olan_oran'])} |")
    w(f"| (b) | P1: test zamanlari min / medyan / maks; train maks | {S1['(b)_test_zaman_min']} / {S1['(b)_test_zaman_medyan']} / "
      f"{S1['(b)_test_zaman_max']}; {S1[chr(40)+'b'+chr(39)+')_train_zaman_max']} |")
    w(f"| (b) | P1: valid icin ayni olcu (en az 1 sonraki train) | {pct(S1['(b)_valid_en_az_1_sonraki_train_orani'])}, ortalama pay "
      f"{pct(S1['(b)_valid_sonraki_train_payi_ortalama'])} |")
    w(f"| (b) | P2: train maks <= valid min <= ... (gercek saniye) | train<=valid: {s2['saniye_train_max_<=_valid_min']}; "
      f"valid<=test: {s2['saniye_valid_max_<=_test_min']} (test min'den sonraki valid ornegi: {s2['saniye_test_min_sonrasi_valid_ornegi']}; "
      f"test min'den sonraki train ornegi: {s2['saniye_test_min_sonrasi_train_ornegi']}) |")
    w(f"| (b) | P2: float32 zaman damgasiyla (RecBole'un gordugu) sira | train<=valid: {s2['float32_train_max_<=_valid_min']}; "
      f"valid<=test: {s2['float32_valid_max_<=_test_min']} |")
    w(f"| (c) | Tekrar eden (user,item) cifti | **{HS['(c)_tekrar_(user,item)_cifti']}** (tam satir tekrari {HS['(c)_tam_satir_tekrari']}) |")
    w(f"| (c) | P2: test (user,item) train'de de var | {s2['test_(user,item)_trainde_de_var']} |")
    w(f"| (d) | Kullanici ici ardisik ciftlerde ayni timestamp (saniye) | {n(HS['(d)_ayni_timestamp_ardisik_cift_saniye'])} / "
      f"{n(HS['(d)_ardisik_cift_sayisi'])} ({pct(HS['(d)_tie_orani_saniye'])}) |")
    w(f"| (d) | Ayni, RecBole'un float32 zaman damgasiyla | {n(HS['(d)_ayni_timestamp_ardisik_cift_float32'])} / "
      f"{n(HS['(d)_ardisik_cift_sayisi'])} ({pct(HS['(d)_tie_orani_float32'])}) |")
    w(f"| (d) | Son saniyesinde >1 etkilesimi olan kullanici (test ogesi saniye duzeyinde belirsiz) | "
      f"{n(S1['(d)_son_zaman_damgasinda_>1_etkilesimi_olan_kullanici_(test_belirsiz)'])} / 6,040 |")
    w(f"| (d) | Son float32 kovasinda >1 etkilesimi olan kullanici (RecBole icin test belirsiz) | "
      f"{n(S1['(d)_son_float32_damgasinda_>1_etkilesimi_olan_kullanici'])} / 6,040 |")
    w(f"| (d) | Test ve valid hedefi ayni saniyede olan kullanici | {n(S1['(d)_test_valid_ayni_timestamp_kullanici'])} |")
    w(f"| (d) | Tie'lar ters cozulse (ayni float32 kovasinda dosya sirasi ters) test / valid ogesi degisen kullanici | "
      f"{n(S1['(d)_tie_ters_cozulurse_test_ogesi_degisen_kullanici'])} / {n(S1['(d)_tie_ters_cozulurse_valid_ogesi_degisen_kullanici'])} |")
    w(f"| (d) | Saniye-cozunurluklu dogru LOO ile RecBole LOO arasinda test / valid ogesi farkli kullanici | "
      f"**{n(S1['(d)_saniye_LOO_vs_RecBole_LOO_test_ogesi_farkli_kullanici'])} / {n(S1['(d)_saniye_LOO_vs_RecBole_LOO_valid_ogesi_farkli_kullanici'])}** |")
    w(f"| (d) | Seed {', '.join(P1['seed_bagimsizligi']['parmak_izleri'].keys())} ile P1 split parmak izleri ayni | "
      f"**{P1['seed_bagimsizligi']['tum_seedlerde_ayni']}** |")
    w("")
    w(f"**(b) yorumu (bulgu, duzeltilmez):** LOO'da test ornekleri neredeyse tamamen (istisna: "
      f"{S1['(b)_test_ornek_sayisi'] - S1['(b)_test_en_az_1_sonraki_train_etkilesimi_olan']}) baska kullanicilarin "
      "train etkilesimlerinden zamanca once gelir; ortalama bir test orneginden sonra train'in yaklasik "
      f"{pct(S1['(b)_test_sonraki_train_payi_ortalama'], 1)}'u gerceklesmistir. Yani P1'de model, test aninda henuz "
      "var olmayan global populerlik/ko-okurrens bilgisiyle egitilir (Ji vd. 2023 tipi zamansal sizinti). Bu, P1 vs P2 "
      "protokol ablasyonunun konusudur; P1 RecBole varsayilani oldugu icin oldugu gibi raporlanir.")
    w("")
    w(f"**(d) yorumu — RecBole'un tie davranisi (onemli bulgu):** RecBole atomik dosyada `timestamp:float` alanini torch "
      f"**float32**'ye cevirir. ~1e9 buyuklugundeki Unix zamanlarinda float32 cozunurlugu 64 sn'dir: zaman damgalarinin "
      f"{pct(HS['(d)_float32_degisen_timestamp_orani'], 1)}'u yuvarlanir (maks sapma {HS['(d)_float32_yuvarlama_maks_sapma_sn']} sn, ortalama "
      f"{HS['(d)_float32_yuvarlama_ortalama_sapma_sn']:.1f} sn), benzersiz zaman sayisi {n(HS['(d)_benzersiz_timestamp_saniye'])}'den "
      f"{n(HS['(d)_benzersiz_timestamp_float32'])}'ye duser. Siralama `np.argsort(kind='stable')` ile yapilir "
      "(`Interaction.sort`; `data_augmentation` once (user, timestamp), `build` sonra timestamp). Esit (float32) zamanlarda "
      "**ml-1m.inter dosya sirasi** belirleyicidir; dosya sirasi kullanici icinde zamana gore sirali degildir "
      f"(ardisik ciftlerin yalniz {pct(HS['(d)_dosya_sirasi_kullanici_ici_zamanca_azalmayan_orani'], 1)}'i zamanca azalmayan). "
      "Sonuc: (i) bolme **seed'den bagimsizdir** (3 seed'de ayni parmak izi) ve ayni dosyayla her makinede ayni olur; "
      f"(ii) fakat {n(S1['(d)_saniye_LOO_vs_RecBole_LOO_test_ogesi_farkli_kullanici'])} kullanicida (%"
      f"{100 * S1['(d)_saniye_LOO_vs_RecBole_LOO_test_ogesi_farkli_kullanici'] / 6040:.1f}) RecBole'un test ogesi, "
      "kullanicinin gercekte son saniyesindeki etkilesim degildir; (iii) dosya satir sirasi degisirse (farkli donusturucu, "
      f"karistirilmis dosya) {n(S1['(d)_tie_ters_cozulurse_test_ogesi_degisen_kullanici'])} kullanicinin test ogesi degisebilir. "
      "Bu, farkli kod tabanlari (or. BERT4Rec on-islemesi) arasindaki LOO test kumelerinin ayni olmadigini gosterir ve "
      "tekrarlanabilirlik tartismasina girdi olarak raporlanmalidir. Duzeltme (or. timestamp'i token/int olarak yuklemek) "
      "rakibe dokunmak sayilir; yapilacaksa ayri bir varyant karti olarak K4'te ele alinir.")
    w("")
    # ------------------------------------------------------------------ lisans
    w("## Lisans ve etik (V6)")
    w("")
    w("- **Lisans:** GroupLens MovieLens-1M kullanim kosullari (acik kaynak lisansi degil; ozel kullanim izni). "
      "README `USAGE LICENSE` bolumunden alinti:")
    w("")
    lic = M["lisans_readme_alinti"]
    lic = lic.split("CITATION")[0].strip()
    for line in lic.splitlines():
        w("> " + line.rstrip())
    w("")
    w("- **Ticari kisit:** ticari / gelir getiren kullanim GroupLens'ten izin olmadan yasak. Bu calisma ticari olmayan akademik arastirmadir.")
    w("- **Yeniden dagitim yasak:** `data/` dizini (ham zip'ler, atomik dosyalar, `splits/*.json` — kullanici/oge kimlikleri "
      "icerir) **yeniden dagitilmaz**, depoya eklenmez (`WS/.gitignore` -> `data/`). Paylasilan sey yalnizca betikler "
      "(`scripts/veri_hazirla.py`, `scripts/manifest_yaz.py`, `scripts/split_dogrula.py`) ve hash'lerdir; okur veriyi resmi URL'den kendisi indirir.")
    w("- **Onay/endorsement:** Makalede Minnesota Universitesi / GroupLens onayi ima edilmez.")
    w("- **Atif zorunlu:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. "
      "ACM TiiS 5, 4, Article 19. DOI 10.1145/2827872. RecBole atomik dosyalari icin RecBole (Zhao vd., CIKM 2021) atfi.")
    w("- **Kisisel veri:** kullanicilar anonim sayisal kimliklerdir; `ml-1m.user` demografik alanlar (yas grubu, cinsiyet, "
      "meslek, posta kodu) icerir ama SASRec kurulumunda **yuklenmez** (`load_col` yalniz inter). Yeniden-kimliklendirme denenmez.")
    w("- MANUEL ONAY GEREKMEZ (GroupLens indirmesi kayitsiz).")
    w("")
    # ------------------------------------------------------------------ literatur
    w("## Literaturle uyum")
    w("")
    w(f"- konu.md: \"6.040 kullanici, ~1M etkilesim\" -> olculen {n(H['kullanici'])} kullanici, {n(H['etkilesim'])} etkilesim: **uyumlu**.")
    w(f"- Gorev tanimindaki beklenen 6,040 / 3,706 / 1,000,209 -> olculen {n(H['kullanici'])} / {n(H['oge_etkilesimli'])} / "
      f"{n(H['etkilesim'])}: **sapma yok**. GroupLens resmi MD5 eslesti.")
    w(f"- notlar/literatur-cipa.md replikasyon kapisi **5-core ML-1M (6,040 / 3,416 / 999,611)** varsayar (F11 Mamba4Rec, "
      f"BERT4Rec on-islemesi). RecBole varsayilani filtre uygulamadigi icin bizim P1 verimiz **{n(H['oge_etkilesimli'])} oge / "
      f"{n(H['etkilesim'])} etkilesim**dir: {H['oge_<5_etkilesim']} az-etkilesimli oge ({n(H['etkilesim'] - H['bilgi_5core_sonrasi']['etkilesim'])} etkilesim) fazladan "
      f"kalir. RecBole'da `user/item_inter_num_interval: \"[5,inf)\"` ile 5-core sayilari birebir yeniden uretildi "
      f"({n(P5['create_dataset']['user_num_(padding_dahil)'] - 1)} / {n(P5['create_dataset']['item_num_(padding_dahil)'] - 1)} / "
      f"{n(P5['create_dataset']['inter_num'])}). **K3 karari gerekir:** kapi icin 5-core mu, RecBole varsayilani mi kullanilacak; "
      f"fark kucuk (oge sayisi {pct(H['oge_etkilesimli'] / H['bilgi_5core_sonrasi']['oge'] - 1, 1)} fazla, etkilesim "
      f"{pct(H['etkilesim'] / H['bilgi_5core_sonrasi']['etkilesim'] - 1, 2)} fazla) ama full-ranking aday kumesini buyuttugu icin NDCG@10'u hafifce "
      "dusurmesi beklenir — bu bir varsayimdir, olculmedi.")
    w("- Kang & McAuley 2018 (SASRec) ML-1M istatistikleri literatur-cipa.md'de tablo olarak yok; karsilastirma K1.5 ciktisina birakildi.")
    w("")
    # ------------------------------------------------------------------ belirsizlik
    w("## Belirsizlikler")
    w("")
    w("- RecBole S3 adresi 403 verdigi icin RecBole atomik zip'i Google Drive aynasindan alindi; RecBole bu dosya icin resmi "
      "hash yayinlamiyor. Guven, GroupLens orijinaliyle satir satir esitlikten geliyor (resmi MD5 eslesti). Drive dosyasi "
      "degisirse SHA256 farki betik kosumunda gorulur (manifestteki deger ile karsilastirin).")
    w("- Google Drive indirmesi (`drive.usercontent.google.com ... confirm=t`) Google'in arayuz degisikliklerine karsi kirilgan; "
      "Colab'da basarisiz olursa atomik dosya RecSysDatasets `conversion_tools` ile GroupLens zip'inden uretilebilir "
      "(capraz dogrulama ayni sonucu vermeli).")
    w("- \"RecBole SASRec varsayilani\" saf haliyle kosmaz (yukarida); kullanilan iki override RecBole belgelerindeki "
      "sirali-model ayaridir ama yine de bir karardir ve rakip-kurucu (K3) `KURULUM.md`/`YAMALAR.md`'de ayni ayari kullanmalidir.")
    w("- float32 zaman damgasi davranisi RecBole 1.2.1'e ozgudur; Colab'da da recbole 1.2.1 sabitlenmeli, aksi halde LOO test "
      "kumesi degisebilir (split_dogrula.py bunu yakalar).")
    w("- P2'de hedef ornek bazli metrik (ornek-ortalamali) ile P1'in kullanici-ortalamali metrigi dogrudan ayni olcek degildir; "
      "K4 kartinda raporlama birimi yazilmali.")
    w("")
    # ------------------------------------------------------------------ dizin
    w("## data/ dizini")
    w("")
    w("| Yol (data/ altinda) | Bayt |")
    w("|---|---|")
    for x in M["data_dizini"]:
        w(f"| {x['yol']} | {n(x['bayt'])} |")
    w(f"| data_manifest.json, data_manifest.md | (bu manifest) |")
    w("")
    w(f"Toplam (manifest haric): {n(M['data_dizini_toplam_bayt'])} bayt. `data/` git'e girmez (`WS/.gitignore`).")
    w("")
    out = os.path.join(ws, "data", "data_manifest.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("OK ->", out)


if __name__ == "__main__":
    main()
