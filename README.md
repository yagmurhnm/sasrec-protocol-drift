<div align="center">

# Same Weights, Four Different Results

**The measured effect of the evaluation protocol on SASRec in MovieLens-1M**

**English** · [Türkçe](README.tr.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![RecBole 1.2.1](https://img.shields.io/badge/RecBole-1.2.1-informational)
![PyTorch 2.8 / 2.11](https://img.shields.io/badge/PyTorch-2.8%20eval%20%C2%B7%202.11%20train-informational)
![Dataset: MovieLens-1M](https://img.shields.io/badge/data-MovieLens--1M-informational)
![Pre-registration](https://img.shields.io/badge/pre--registration-sha256%20sealed-success)

</div>

This repository holds the code, configurations, pre-registration records, checkpoints and per-user results
behind the manuscript

> Y. B. Tuğcu, U. Asıl. *Same Weights, Four Different Results: The Measured Effect of the Evaluation Protocol on
> SASRec in MovieLens-1M.* Manuscript, not yet published.

<p align="center">
  <img src="docs/figures/en/fig1_protocol_ladder.svg" width="100%"
       alt="Bar chart. The same SASRec checkpoints score 0.1343 test NDCG@10 under full ranking, 0.1808 with history masking, 0.4550 with 100 popularity-sampled negatives and 0.5780 with 100 uniform negatives. On the same axis, the pre-registered change of the sequence length from 50 to 200 moves the full-ranking value by -0.0051, about 87 times less than the protocol gap.">
</p>

## In one paragraph

SASRec was trained with RecBole 1.2.1's default configuration on unfiltered MovieLens-1M (6,040 users,
3,706 items, leave-one-out split) with three seeds (42, 1234, 2020). The checkpoints were then **frozen** and
scored again under four evaluation protocols. Nothing about the model changed, yet the reported test NDCG@10
ranges from **0.1343 to 0.5780 (×4.30)**. For scale, the one pre-registered *model* change in the study
(maximum sequence length 50 → 200) moved full-ranking test NDCG@10 by **−0.0051**: the protocol choice moves
the number about **87 times** as much as that model change does.

## Key findings at a glance

| # | Finding | Number | Status |
|---|---|---|---|
| 1 | Same checkpoints, four protocols: test NDCG@10 | 0.1343 → 0.1808 → 0.4550 → 0.5780 | pre-registered¹ |
| 2 | Pre-registered L = 50 → 200, full ranking, test | −0.0051 [−0.0074, −0.0028], seed-paired *p* = 0.073 | pre-registered, **killed** |
| 3 | Protocol gap ÷ model change | 0.4437 / 0.0051 ≈ **87×** | derived |
| 4 | Three trained arms (two training runs at L = 50, one at L = 200), same protocol | differ by ≤ 0.0069 | pre-registered¹ |
| 5 | L200 − L50 loss under full ranking is no longer detectable under uni100 (test) | −0.0051 vs +0.0016 [−0.0008, +0.0040] | pre-registered |
| 6 | Sampled/full ratio across user subgroups (uni100, validation) | ×3.18 to ×12.84 | exploratory |
| 7 | Global temporal split (P2) vs leave-one-out (P1), test | −0.0436 [−0.0520, −0.0350]; mostly a population effect | pre-registered (full) |
| 8 | RecBole stores timestamps as float32 (test-target shift reported earlier by Rogers et al., 2026; confirmed here) | 98.4 % rounded; 32.7 % of users would get another validation target | measured |

¹ Except the post-hoc history-masked protocol and the parent arm's uni100 value, which was measured before the
hypothesis card was written (exploratory). Every row of the article tables carries its status; see
[Pre-registration](#pre-registration-and-seals). Brackets are 95 % user-level bootstrap intervals that exclude
seed variance; *p* values are seed-paired (*n* = 3) and descriptive, with no multiple-comparison correction.

## Results

### 1 · The protocol ladder (same weights)

| Protocol | What is ranked | Test NDCG@10 (mean ± std, 3 seeds) | × full |
|---|---|---|---|
| **full** | all 3,706 items; history items stay in the candidate set (RecBole default) | 0.1343 ± 0.0021 | ×1 |
| **masked**ᴾᴴ | all items except those the user interacted with before the target (the target itself stays) | 0.1808 ± 0.0014 | ×1.35 |
| **pop100** | target + 100 negatives drawn by popularity, with replacement (97.2 distinct candidates on average) | 0.4550 ± 0.0015 | ×3.39 |
| **uni100**ᴷ | target + 100 uniform negatives, with replacement (99.7 distinct on average) | 0.5780 ± 0.0021 | ×4.30 |

Parent arm (T4, L = 50). ᴾᴴ post-hoc, ᴷ exploratory. Validation, HR@10 and MRR@10 values for all three arms:
[`tab_merdiven.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_merdiven.tex),
[`tab_merdiven_hr_mrr.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_merdiven_hr_mrr.tex),
machine-readable: [`merdiven.csv`](makale_workspace/sasrec-protokol-etkisi/evidence/merdiven.csv).

The original SASRec evaluation (Kang & McAuley, 2018: uniform negatives, training items excluded from the
negatives) gives a still higher validation value on the same checkpoints: 0.6403 vs 0.6105 for RecBole uni100
(+0.0297 ± 0.0011, 3/3 seeds).

### 2 · Three arms: the protocol, not the training run, sets the level

<p align="center">
  <img src="docs/figures/en/fig2_three_arms.svg" width="100%"
       alt="Grouped bar chart of test NDCG@10 for three independently trained SASRec arms (parent on T4 with L 50, L50 on A100, L200 on A100) under the four protocols. Within each protocol the three bars are almost equal; across protocols they rise from about 0.13 to about 0.58.">
</p>

| Test NDCG@10 | full | masked | pop100 | uni100 |
|---|---|---|---|---|
| Parent (T4, L = 50) | 0.1343 | 0.1808 | 0.4550 | 0.5780 |
| L50 (A100) | 0.1341 | 0.1780 | 0.4520 | 0.5751 |
| L200 (A100) | 0.1290 | 0.1758 | 0.4481 | 0.5767 |

The pre-registered hypothesis H03 expected L = 200 to *raise* validation NDCG@10 by +0.007 to +0.026
(literature: Kang & McAuley 2018; Klenitskiy & Vasilev 2023). It fell by 0.0041 on validation and by 0.0051 on
test, and the card's kill rule ended it. Under uni100 the full-ranking loss is no longer detectable (+0.0016,
interval includes 0), so a sampled protocol can hide a difference that full ranking shows.

### 3 · Inflation is not uniform across users

<p align="center">
  <img src="docs/figures/en/fig3_subgroup_inflation.svg" width="100%"
       alt="Horizontal bar chart of the ratio of sampled to full-ranking validation NDCG@10 for nine user subgroups. With 100 uniform negatives the ratio ranges from 3.18 for users whose target shares its float32 timestamp with 3 to 9 history items, to 12.84 for users whose last history item is more than 30 days before the target. Tail targets inflate 6.55 times, head targets 3.93 times.">
</p>

Sampled metrics inflate weak subgroups the most: targets from the item tail (×6.55 vs ×3.93 for head items), users
whose target is more than 30 days after their last interaction (×12.84) and late validation dates (×7.49).
Comparisons between subgroups, and between models that are strong on different subgroups, can therefore change
under a sampled protocol. On the test set the inflation ordering is preserved in 4/4 checks
([`tab_altgrup.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_altgrup.tex)). This analysis
is exploratory.

### 4 · Another split: leave-one-out vs global temporal

<p align="center">
  <img src="docs/figures/en/fig4_split.svg" width="100%"
       alt="Grouped bar chart of full-ranking NDCG@10. Validation: P1 leave-one-out 0.1426, P2 global temporal sample mean 0.1471, P2 user mean 0.1261. Test: P1 0.1343, P2 sample mean 0.0907, P2 user mean 0.0819.">
</p>

H02 retrained SASRec on a global temporal 8 : 1 : 1 split (P2). On validation the sample-averaged difference to
leave-one-out was +0.0045 [−0.0053, +0.0141], so the pre-registered claim |Δ| ≥ 0.01 was **not supported**. On
test the difference is −0.0436 [−0.0520, −0.0350]. Most of it comes from *who* is evaluated: P2 scores only the
1,206 users active in the last time slice, and the leave-one-out model itself scores 0.0681 on these users vs
0.1508 on the others (population component −0.0662). The difference is therefore not a measure of model or split
quality ([`tab_h02.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_h02.tex)).

### 5 · Smaller things that also move the number

<details>
<summary><b>float32 timestamps in RecBole 1.2.1</b></summary>

The float32 cast was first reported by the community in RecBole issues
[#1653](https://github.com/RUCAIBox/RecBole/issues/1653) (2023) and
[#2204](https://github.com/RUCAIBox/RecBole/issues/2204) (2026), and Rogers et al. (2026, arXiv:2608.24079)
reported that it changes the leave-one-out test target on MovieLens-1M for 1,190 users. We confirm this
independently (1,191 users; the difference may come from the ordering of equal raw seconds) and extend the
measurement to the validation target, which drives early stopping and checkpoint selection.

| Measurement on MovieLens-1M | Value |
|---|---|
| Timestamps changed by the float32 cast (max. shift) | 98.4 % (32 s) |
| Distinct timestamps: raw seconds → float32 | 458,455 → 166,779 |
| Equal timestamps between consecutive interactions of a user: seconds / float32 | 53.21 % / 73.03 % |
| Pairs inside a float32 tie whose raw seconds decrease | 25.9 % |
| Users whose validation target would differ with raw seconds | 1,978 / 6,040 (32.7 %) |
| Users whose test target would differ with raw seconds | 1,191 / 6,040 (19.7 %) |

Source: [`tab_float32.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_float32.tex).
</details>

<details>
<summary><b>Original SASRec vs RecBole 1.2.1 defaults</b></summary>

| Aspect | Original (Kang & McAuley) | RecBole 1.2.1 (this study) |
|---|---|---|
| Loss | BCE, 1 negative per step | CE (full-catalogue softmax) |
| *d* / blocks / heads | 50 / 2 / 1 | 64 / 2 / 2 |
| Dropout / max. length *L* | 0.2 / 200 | 0.5 / 50 |
| Learning rate / batch | 0.001 / 128 | 0.001 / 2048 |
| Model selection | fixed epochs, no best-model selection | validation NDCG@10, early stopping (10) |
| Evaluation | uni100, training items not candidates | full: 3,706 candidates, history not masked |

Source: [`tab_protokol_farklari.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_protokol_farklari.tex).
</details>

<details>
<summary><b>A second model (GRU4Rec), descriptive only</b></summary>

GRU4Rec (RecBole defaults) was run through the same validation ladder. Its replication gate was **red**
(0.1822 above the card's upper bound 0.1788), so no decision rule was applied and its test set was never
opened. Descriptively, GRU4Rec is ahead of SASRec L50 under every protocol, but by +0.0401 under full ranking and
only +0.0163 under pop100; its pop100/full ratio is ×2.72 against ×3.37 for SASRec.
Source: [`tab_ek_gru4rec.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_ek_gru4rec.tex).
</details>

<details>
<summary><b>Replication gate and failed attempts</b></summary>

The parent checkpoints passed the replication gate before any hypothesis was run: validation NDCG@10
0.1426 ± 0.0012, re-scored to 0.0000 difference from the recorded values on all three seeds, which lies inside
the pre-fixed band [0.084, 0.1757] around the literature range 0.0910–0.1687
([`tab_replikasyon.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_replikasyon.tex)).
Earlier exploratory and excluded runs (H03 disconfirmed, an earlier leaking time-split evaluation, the
unsupported H02 magnitude claim, and an excluded intermediate completion record) are documented in
[`tab_basarisiz.tex`](makale_workspace/sasrec-protokol-etkisi/evidence/tables/tab_basarisiz.tex).
</details>

## Pre-registration and seals

| Card | Question | Pre-registered | Outcome |
|---|---|---|---|
| [H01](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H01.md) | full → sampled protocols on the same checkpoints | pop100 yes; uni100 retrospective (measured before the card) | ladder above |
| [H02](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H02.md) | leave-one-out → global temporal split | yes (full ranking only) | \|Δ\| ≥ 0.01 not supported |
| [H03](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H03.md) | max. sequence length 50 → 200 | yes | killed (rule 1) |
| [H04](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/hipotezler/H04.md) | second model (GRU4Rec) on the same ladder | yes | gate red, descriptive only |

Each card, its expected effect size and its stopping rules were written before the corresponding runs and sealed
with sha256 digests in
[`sonuclar/muhurlu/`](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/sonuclar/muhurlu).
The test set was opened in two scheduled phases (first for the SASRec arms, and second for the P2 arm), with
parent full-ranking and uni100 test values carried over from the prior baseline study. All 138 stamped runs
finished with exit code 0.

```bash
python tools/verify_seals.py   # how many sealed digests match a file in this repository
sha256sum -c SHA256SUMS        # integrity of every distributed file (macOS: shasum -a 256 -c SHA256SUMS)
```

Sealed digests without a match belong to files that are not distributed: raw Colab zip archives, heartbeat
files, and the files edited as described in [`REDACTIONS.md`](REDACTIONS.md). They can be provided on request.

## Reproducing

1. **Environment.** Local evaluation: Python 3.9.6, PyTorch 2.8.0 (CPU), RecBole 1.2.1
   ([`env/requirements.lock`](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/env/requirements.lock)).
   GPU training on Colab: Python 3.13, PyTorch 2.11.0 + CUDA 13.0, RecBole 1.2.1
   (`sonuclar/requirements-colab*.lock`). RecBole was used unmodified (tag v1.2.1, commit `9a6f63d8`).
2. **Data.** The script downloads MovieLens-1M itself (RecBole atomic files and the GroupLens archive), checks the
   official MD5 and SHA256, and writes the splits:
   ```bash
   python -I deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/scripts/veri_hazirla.py \
          --ws deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib
   ```
   Compare the result with [`data/data_manifest.md`](deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/data/data_manifest.md).
3. **Rescoring.** The checkpoints in `rakip/checkpoints/` (parent arm) and `ckpt/` (A100 arms, P2, GRU4Rec) can be
   rescored under each protocol with the scripts in `scripts/` and `varyantlar/`. The exact command of every run
   is recorded in its `runs/<run_id>/config.json` and `stdout.log`.
4. **Tables.** Regenerate the LaTeX tables from the distributed `evidence.json`; the output is byte-identical to
   the files in `evidence/tables/`:
   ```bash
   python -I makale_workspace/sasrec-protokol-etkisi/evidence/scripts/build_tables.py
   ```
   `build_evidence.py` rebuilds `evidence.json` itself from the run folders. It cross-checks target item IDs between
   runs, so it needs the unredacted per-user files, which steps 2 and 3 produce locally.
5. **Figures in this README.** `python -I tools/make_readme_figures.py` redraws `docs/figures/{en,tr}/*.svg` from
   `merdiven.csv`, `evidence.json` and the article's figure data; no number in the figures is typed by hand.

Several recorded paths are absolute paths of the machines the experiments ran on (a local macOS machine and
`/content/drive/...` on Colab); adapt them when rerunning.

## Repository layout

The two top-level workspaces keep the directory structure the scripts were written for, so relative paths inside
them resolve unchanged. `DWS` below is `deney_workspace/8-2-evaluation-protocol-effects-on-sasrec-reproducib/`.

| Path | Contents |
|---|---|
| `DWS/scripts/` | data preparation, training, import and evaluation scripts |
| `DWS/varyantlar/` | per-variant configurations, evaluation scripts, logs and expectation files |
| `DWS/hipotezler/` | pre-registered hypothesis cards H01–H04 with stopping rules and outcomes |
| `DWS/kuyruk/` | machine-readable expectation files written before each hypothesis was run |
| `DWS/sonuclar/muhurlu/` | sealed pre-registration cards and sha256 seal manifests (`*MUHUR*.json`) |
| `DWS/sonuclar/` | decision reports, test-opening records, leaderboards, error analysis, check outputs |
| `DWS/runs/<run_id>/` | one folder per stamped run: `config.json`, `metrics.json`, `stdout.log`, per-user results, `.done` |
| `DWS/runs_kesik/` | interrupted training sessions, kept for the run log |
| `DWS/ckpt/` | checkpoints of the A100 arms (L50, L200), the P2 arm and the GRU4Rec runs |
| `DWS/rakip/checkpoints/` | imported parent checkpoints (Colab T4, earlier study) |
| `DWS/notlar/` | literature anchor values used for the replication gate |
| `DWS/colab/` | Colab notebooks used for GPU training and their exported run folders |
| `DWS/env/`, `DWS/sonuclar/requirements-colab*.lock` | local and Colab package lists |
| `DWS/data/data_manifest.*` | checksums and statistics of the prepared data (the data itself is not included) |
| `makale_workspace/sasrec-protokol-etkisi/evidence/` | evidence extraction (`build_evidence.py` → `evidence.json`), table generation (`build_tables.py` → `tables/*.tex`), `merdiven.csv` |
| `makale_workspace/sasrec-protokol-etkisi/figures/data/` | data behind the article's figures |
| `docs/figures/{en,tr}/` | the figures of this README (generated) |
| `tools/` | `verify_seals.py`, `make_readme_figures.py` |

### Run IDs

| Article | Run-ID prefixes in `DWS/runs/` |
|---|---|
| Parent arm (T4, L = 50): import and replication | `baseline_ithal_s*` |
| Parent arm, validation ladder (H01 stages 1–3) | `h01a1_*`, `h01a2_*`, `h01a3_{full,pop100,uni100}_s*` |
| Parent arm, test | `baseline_ithal-test_{full,maskeli,pop100,uni100}_s*` |
| L50 arm (A100) | `baseline_L50_{tam,pop100,uni100}_s*`, `baseline_L50-test_*` |
| L200 arm (A100) | `H03_len200_{tam,pop100,uni100}_s*`, `H03_len200-test_*` |
| P2 arm (global temporal split) | `H02_P2_tam_s*`, `H02_P2-test_*` |
| GRU4Rec (second model) | `H04_gru4rec_*`, `H04ref_SASRec_*`, `H04_betimsel_s*` |
| Sequence-length diagnosis | `D2_teshis_s*` |
| Limitation and additional checks (training-free) | `SINIR_A*`, `HAKEM_R*` |

Suffixes: `_duman` smoke test, `_onucus` pre-flight run, `_tam` full training run, `-test_<protocol>` test-set
evaluation.

## What is not included

- **MovieLens-1M** (raw files, atomic files, splits): its license does not permit redistribution.
- **Item IDs and timestamps in per-user result files**: removed for the same reason (162 files, listed in
  [`REDACTIONS.md`](REDACTIONS.md)).
- **The original SASRec code**: available at [kang205/SASRec](https://github.com/kang205/SASRec) (commit
  `e3738967`); this repository keeps only the installation notes (`DWS/rakip/KURULUM.md`) and the imported parent
  checkpoints.
- Raw Colab zip archives.

## Citation

Until the article is published, please cite the repository (GitHub's "Cite this repository" button reads
[`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{tugcu2026sameweights,
  author       = {Tuğcu, Yağmur Betül and Asıl, Ufuk},
  title        = {Same Weights, Four Different Results: The Measured Effect of the Evaluation
                  Protocol on {SASRec} in {MovieLens-1M}},
  year         = {2026},
  howpublished = {\url{https://github.com/yagmurhnm/sasrec-protocol-drift}},
  note         = {Code, configurations and results. Manuscript}
}
```

## Glossary

Most internal documents, file names and code comments are in Turkish.

<details>
<summary>Turkish → English</summary>

| Turkish | English |
|---|---|
| ebeveyn | parent (imported T4 checkpoints) |
| kol | arm |
| maskeli / maskesiz | with / without history masking |
| duman / ön-uçuş (`onucus`) / tam | smoke test / pre-flight / full run |
| ithal | imported |
| hipotez, beklenti | hypothesis, expectation |
| mühür, mühürlü (`muhur`, `muhurlu`) | seal, sealed |
| karar | decision |
| sonuçlar (`sonuclar`) | results |
| varyant (`varyantlar`) | variant |
| merdiven | ladder (the four protocols) |
| teşhis (`teshis`) | diagnosis |
| sınır (`SINIR`) | limitation check |
| hakem (`HAKEM`) | reviewer (additional checks) |
| betimsel | descriptive |
| kesik | interrupted |
| kova | bucket |
| kuyruk | queue |
| doğrulama / test | validation / test |

</details>

## License

Code and documentation: MIT (see [`LICENSE`](LICENSE)). MovieLens-1M is subject to its
[own license](https://grouplens.org/datasets/movielens/1m/).
