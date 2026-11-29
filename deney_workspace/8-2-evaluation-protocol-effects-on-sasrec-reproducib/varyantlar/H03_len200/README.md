# H03_len200

**Ebeveynden farkı:** yalnız `MAX_ITEM_LIST_LENGTH: 50 → 200`. Konum gömme tablosu 50×64'ten 200×64'e büyür (+9,600 parametre). Bölme (P1 LOO), metrik, kayıp (CE), batch 2048, dropout, lr, seed'ler aynı. AMP ve TF32 kapalı. Test çağrılmaz.

Koşucu: `scripts/h03_egit.py --L 200`. Kart: `hipotezler/H03.md`. Beklenti: `kuyruk/h03-len200.beklenti.json`. Colab defteri: `colab/h03-len200-a100.ipynb` (paket `colab/h03-paket.zip`, üretici `scripts/h03_defter_yap.py`).

Donanım: Colab A100 (kullanıcı kararı 2026-10-10). Ebeveyn `baseline_ithal_s*` T4'te eğitildi. Bu yüzden aynı defter L=50 kolunu (`baseline_L50`) A100'de yeniden eğitir; Δ hem kartın ebeveynine hem donanım-eşli kontrole göre raporlanır.
