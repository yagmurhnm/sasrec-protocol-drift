# H04ref_SASRec

**Ebeveynden farkı (tek cümle):** yok; `baseline_L50` ile birebir aynı SASRec tarifi (L=50), yalnız H04 duman ve ön-uçuşunda ortam/veri yolu referansı.

Kart: `hipotezler/H04.md` K3 (duman: yerel CPU s2020 1 epoch, beklenen [0.068, 0.073], önceki CPU değeri 0.0706) ve
K5 (ön-uçuş: A100 s42 3 epoch, `baseline_kisa_onucus_s42` = 0.1092 ± 0.003; dışı → ORTAM FARKI bayrağı, DUR değil).

- Koşucu: `scripts/h04_egit.py --model SASRec` (config_dict `baseline_L50_tam_s42` ile aynı; K2 denetimi
  `varyantlar/H04_gru4rec/k2_config_farki.py` boş fark bekler; `param_sayisi` 340,544).
- Run adları: `H04ref_SASRec_duman_s2020`, `H04ref_SASRec_onucus_s42`. Tam aşamada **koşulmaz**.
- **Ebeveyn olamaz** ve `baseline` / `baseline_L50` hücrelerine karışmaz (açık risk ii); leaderboard'a girmez.
