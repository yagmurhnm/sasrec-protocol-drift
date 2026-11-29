# sasrec-protocol-drift

Code, configurations, pre-registration records, checkpoints and per-user results for the article

> Y. B. Tuğcu, U. Asıl. *Same Weights, Four Protocols: Sensitivity of RecBole SASRec's NDCG@10 on
> MovieLens-1M to the Evaluation Protocol* (Turkish title: *Aynı Ağırlıklar, Dört Protokol: RecBole
> SASRec'in MovieLens-1M'deki NDCG@10 Değerinin Değerlendirme Protokolüne Duyarlılığı*). Under review.

SASRec is trained in RecBole 1.2.1 (commit `9a6f63d8`) with its default configuration on unfiltered
MovieLens-1M over three seeds (42, 1234, 2020). The weights are then frozen and rescored under four evaluation
protocols. On these identical weights, test NDCG@10 is 0.1343 under full ranking, 0.1808 with history masking,
0.4550 with 100 popularity-sampled negatives and 0.5780 with 100 uniform negatives. The pre-registered
sequence-length change (L = 50 → 200) moves the same value by −0.0051.

Most internal documents, file names and code comments are in Turkish; a glossary is given below.

## Repository layout

The two top-level folders keep the directory structure the scripts were written for, so that the relative paths
inside them resolve without changes.

| Path | Contents |
|---|---|
| `deney_workspace/8-2-…/scripts/` | data preparation, training, import and evaluation scripts |
| `deney_workspace/8-2-…/varyantlar/` | per-variant configurations, evaluation scripts, logs and expectation files |
| `deney_workspace/8-2-…/hipotezler/` | pre-registered hypothesis cards H01–H04 with their stopping rules and outcomes |
| `deney_workspace/8-2-…/kuyruk/` | machine-readable expectation files written before each hypothesis was run |
| `deney_workspace/8-2-…/sonuclar/muhurlu/` | sealed pre-registration cards and sha256 seal manifests (`*MUHUR*.json`) |
| `deney_workspace/8-2-…/sonuclar/` | decision reports, test-opening records, leaderboards, error analysis and check outputs |
| `deney_workspace/8-2-…/runs/<run_id>/` | one folder per recorded run: `config.json`, `metrics.json`, `stdout.log`, per-user result files, `.done` stamp |
| `deney_workspace/8-2-…/ckpt/` | checkpoints of the A100 arms (L50, L200), the P2 arm and the GRU4Rec reference runs |
| `deney_workspace/8-2-…/rakip/checkpoints/` | imported parent checkpoints (Colab T4, earlier study) |
| `deney_workspace/8-2-…/runs_kesik/` | interrupted training sessions, kept for the run log |
| `deney_workspace/8-2-…/notlar/` | literature anchor values used for the replication gate |
| `deney_workspace/8-2-…/colab/` | Colab notebooks used for GPU training and their exported run folders |
| `deney_workspace/8-2-…/env/`, `sonuclar/requirements-colab*.lock` | local and Colab package lists |
| `deney_workspace/8-2-…/data/data_manifest.*` | checksums and statistics of the prepared data (the data itself is not included) |
| `makale_workspace/sasrec-protokol-etkisi/evidence/` | evidence extraction (`build_evidence.py` → `evidence.json`), table generation (`build_tables.py` → `tables/*.tex`), `merdiven.csv` |
| `makale_workspace/sasrec-protokol-etkisi/figures/data/` | data files behind the figures |
| `tools/verify_seals.py` | checks the sealed sha256 digests against the files in this repository |

## Runs and the arms of the article

| Article | Run-ID prefix |
|---|---|
| Parent arm (T4, L = 50), validation, four protocols | `baseline_ithal_s*`, `h01a3_{full,pop100,uni100}_s*` |
| Parent arm, test | `baseline_ithal-test_{full,maskeli,pop100,uni100}_s*` |
| L50 arm (A100) | `baseline_L50_*` |
| L200 arm (A100) | `H03_len200_*` |
| P2 arm (global temporal split) | `H02_P2_*` |
| GRU4Rec reference (Limitations) | `H04_gru4rec_*`, `H04ref_SASRec_*` |
| Sequence-length diagnosis | `D2_teshis_s*` |
| Training-free limitation checks and additional checks | `SINIR_A*`, `HAKEM_R*`, `H04_betimsel_*` |

Suffixes: `_duman` smoke test, `_onucus` pre-flight run, `_tam` full run, `-test_<protocol>` test-set evaluation.

## Reproducing

1. **Environment.** Local evaluation used Python 3.9.6, PyTorch 2.8.0 (CPU) and RecBole 1.2.1
   (`deney_workspace/8-2-…/env/requirements.lock`). GPU training used PyTorch 2.11.0 / CUDA 13.0 on Colab
   (`sonuclar/requirements-colab*.lock`).
2. **Data.** Download MovieLens-1M from GroupLens and prepare the atomic files and splits:
   `python -I scripts/veri_hazirla.py --ws <path to deney_workspace/8-2-…>`.
   The resulting files can be checked against `data/data_manifest.md`.
3. **Rescoring.** The checkpoints in `rakip/checkpoints/` and `ckpt/` can be rescored under each protocol
   with the scripts in `scripts/` and `varyantlar/`; the exact command of every run is recorded in its
   `config.json` and `stdout.log`.
4. **Tables.** `python makale_workspace/sasrec-protokol-etkisi/evidence/scripts/build_tables.py` regenerates the
   LaTeX tables in `evidence/tables/` from the distributed `evidence.json`; the output is byte-identical to the
   tables in this repository. `build_evidence.py` rebuilds `evidence.json` itself from the run folders, but it
   cross-checks target item IDs between runs, so it needs the unredacted per-user files (see `REDACTIONS.md`),
   which are produced by preparing the data locally (step 2) and rescoring the checkpoints (step 3).

Several recorded paths are absolute paths of the machines the experiments ran on (a local macOS machine and
`/content/drive/...` on Colab); they need to be adapted when rerunning.

## Pre-registration and seals

Hypothesis cards, expected effect sizes and stopping rules were written before the corresponding runs and
sealed with sha256 digests (`sonuclar/muhurlu/`). `python tools/verify_seals.py` reports how many sealed digests
match a file in this repository. Digests without a match belong to files that are not distributed: raw Colab
zip archives, heartbeat files, and the files edited as described in
`REDACTIONS.md`. These can be provided on request.

## What is not included

- **MovieLens-1M** (raw files, atomic files and splits): its license does not permit redistribution.
- **Item IDs and timestamps in result files**: removed for the same reason; see `REDACTIONS.md`.
- **The original SASRec code**: available at https://github.com/kang205/SASRec (commit `e3738967`); the repository
  keeps only the installation notes (`rakip/KURULUM.md`) and the imported parent checkpoints.
- Raw Colab zip archives.

## Glossary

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
| teşhis (`teshis`) | diagnosis |
| sınır (`SINIR`) | limitation check |
| betimsel | descriptive |
| kesik | interrupted |
| kova | bucket |
| doğrulama / test | validation / test |

## License

Code and documentation: MIT (see `LICENSE`). MovieLens-1M is subject to its own license.
