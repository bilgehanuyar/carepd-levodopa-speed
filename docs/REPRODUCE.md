# Reproducing the CARE-PD levodopa / walking-speed analyses (Stages 03–06)

This project has two parts that run in different places.

| Part | What it does | Where it ran originally | Needs |
|---|---|---|---|
| A. Feature extraction | raw CARE-PD SMPL pickles → speed features, frozen MotionAGFormer (MAGF) features, E-LC walking segments | Google Colab, CPU only (no GPU), Python 3.13 | internet, ~5 GB disk, the CARE-PD data-use terms |
| B. Analysis | features → scorers (SPD, MAGF head, PAIR), endpoints, statistics, checkpoints, figures, tables | Linux, 2 CPU cores, Python 3.13 | the private derived inputs from part A (or from the internal archive) |

Nothing in this folder contains CARE-PD data or per-walk / per-participant derived values. Those are licence-restricted (see `../data_private_NOT_INCLUDED/README.md`).

## 0. Pinned sources

| Item | Pin | Check |
|---|---|---|
| CARE-PD dataset (Hugging Face `vida-adl/CARE-PD`) | revision `d53fe929aaacbd6822bcad5ef2b1d215401800b7` | sha256 of all 10 pickles in `docs/checksums/raw_pickles_sha256.txt` |
| CARE-PD code (github TaatiTeam/CARE-PD) | commit `9bc22b0258b15369cd8b62f2de20c70b3754349f` | |
| Shen et al. codabench (github jlshen025/codabench) | commit `a3c7ad5d226e09e9151d7ba59ce765e37315a91a` | |
| MotionAGFormer-S checkpoint | from CARE-PD `Pretrained_checkpoints.zip` (gdown id in the script) | md5 `2c0d06b6a60610f080661c46c6f5f231` |
| J_regressor_h36m_correct.npy | from CARE-PD repo | md5 `57176924f79106f64dcafd64d4a1df6d` |
| smpl_neutral_clean.npz | built by Shen `extract_smpl_npz.py` from CARE-PD `SMPL_NEUTRAL.pkl` | md5 `45a16cf74f20c1d5e2ff4d6b3e402ba7` (the Shen script prints a different "expected" md5; the archived runs and the Stage 07 re-test both produced 45a16cf7…) |

## A. Feature extraction (Colab or any Linux machine with internet)

```bash
pip install -r env/colab_feature_extraction_pip_freeze_2026-10-22.txt   # optional: the exact Colab environment that was used
S=scripts/colab_feature_extraction/extraction_pipeline.py; W=/content/work      # any writable directory
python $S setup       --work $W          # clones at pinned commits, fetches checkpoint, builds SMPL npz, downloads data at pinned revision, verifies md5s
python $S meta        --work $W          # E-LC_walk_meta.csv, elc_keep.txt (16 PD + 1 non-PD participant with both medication states)
python $S segment     --work $W --out elc_walking_segments.json
python $S speed_fixed --work $W --keep $W/elc_keep.txt --segments elc_walking_segments.json --out speed_features_fixedaxis.csv
python $S speed_arch  --work $W --keep $W/elc_keep.txt --out features_E-LC.parquet           # Stage 03 as-run (bugged-axis) speed features
python $S magf        --work $W --cohort 3DGait --out magf_3DGait.npz                       # repeat for PD-GaM, T-SDU-PD, BMCLab -> magf_jm.npz
python $S magf        --work $W --cohort E-LC --keep $W/elc_keep.txt --out magf_E-LC.npz     # ~45 min on Colab CPU
python $S walkonly    --work $W --keep $W/elc_keep.txt --segments elc_walking_segments.json --out elc_walkonly_features.npz   # ~12 min
python $S identity    --archived <archived npz> --new <new npz>                              # cosine/abs-diff check against archived features
```

Notes
* `features_labeled.parquet` and `magf_jm.npz` (training cohorts) came from the earlier CARE-PD work (private archive of the authors). `magf_jm.npz` (2,953 walks × 512) stacks the per-cohort `magf` outputs — checked in Stage 07: a re-extraction of the 90 3DGait walks matched it with cosine ≥ 0.99999996 (max |diff| 6.1×10⁻⁵, float16 storage). `features_labeled.parquet` (2,953 walks × 209 columns) is the per-walk biomechanical feature table, including the archived-axis speed/cadence features, produced by `src/features_archived.py` from the original pickles (the analysis drops 2 "trimmed" BMCLab walks → 2,951).
* Feature extraction was tested in Stage 07 on a subset (see `docs/REPRODUCIBILITY_TEST_REPORT.md`); the full E-LC MAGF run (45 min) was not repeated.

## B. Analysis

```bash
python3.13 -m venv venv && . venv/bin/activate
pip install -r env/requirements-analysis.txt          # ~4 min
DATA=/path/to/private_inputs  REFS=/path/to/reference_predictions  OUT=/path/to/out  bash run_analysis.sh   # ~16 min on 2 cores
```

* `DATA` must contain the 13 files listed in `../data_private_NOT_INCLUDED/README.md`.
* `REFS` (optional) holds the archived walk-level predictions (kept privately by the authors; licence-restricted). If set, `save_checkpoints.py` re-trains every scorer, saves the weights, reloads them and checks the reloaded predictions against these references.
* Outputs: `stage03_confirmatory/results_B.json`, `stage03_exploratory/exploratory_B.json`, `stage05_verification/…`, `stage05_corrected/stage05_corrected_results.json`, `stage06_common_model/stage06_common_model_results.json`, `checkpoints/…`, `figures/`, `tables/`. Folders named `PRIVATE_*` contain per-walk / per-participant values and must not be shared.
* Compare a re-run with the archive: `python -I src/compare_runs.py pairs.json report.json` (pairs.json lists new/archived file pairs).

### Known numerical sensitivity (measured, Stage 07)
MAGF and SPD results, all bootstrap/permutation results that depend only on them, and the speed endpoints reproduce **bit-identically** in a fresh environment. The PAIR ranker (scikit-learn L-BFGS on float32 features, C = 0.001) depends on BLAS summation order: forcing single-threaded BLAS (`PIN_THREADS=1`) changed PAIR walk scores by up to 2.1×10⁻³ and PAIR-derived summary statistics by up to 1.2×10⁻³, with no change in any p < 0.05 decision or CI sign. With the library default threading on 2 cores (as in the archived runs) PAIR scores match the archive to within 4.4×10⁻⁷. Exact PAIR digits may therefore differ on machines with a different core count or BLAS build.

Figures: the plotted data and the seeded jitter are identical, but text metrics of the plotting stack differ between installations (pip wheel vs system matplotlib), giving 1–2 px layout shifts. Do not expect byte-identical PNG/PDF files; compare the tables and JSONs instead.

### Random seeds
All seeds are fixed in code: MAGF heads seeds 0–4 (`scorers.py`); bootstrap/permutation seeds in `endpoints.py` and each stage script. No step depends on wall-clock time or GPU.
