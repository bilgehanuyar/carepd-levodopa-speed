# Reproducibility test report (Stage 07, 2026-10-22)

**Bottom line.** The complete analysis pipeline (Stages 03–06 statistics, checkpoints, tables) was re-run from the private derived inputs in a newly created Python environment and reproduced every archived number, per-walk prediction and participant-level change **bit-for-bit** — on the condition that BLAS threading is left at the library default, as in the original runs. Forcing single-threaded BLAS changes the PAIR ranker at the 10⁻³ level without changing any conclusion. Feature extraction from the raw CARE-PD data was re-run in a fresh working directory on Colab for a subset and in full for the speed features and segments; every re-extracted file or row tested was byte-identical to the archive. Two things were **not** shown: (1) re-extraction of the remaining MAGF features (full E-LC set and the 2,863 non-3DGait training walks), and (2) byte- or pixel-identical figures in the new environment (data identical; rendering differs by 1–2 px, explained below). The Colab runtime was **not** a brand-new VM (details in §2).

Evidence files (comparison JSONs, logs, pip freeze) are kept with the authors' private archive.

## 1. Analysis pipeline in a fresh environment (cloud Linux, 2 cores)

### Set-up exactly as documented
1. `python3.13 -m venv /tmp/fresh_env` (new, empty), `pip install -r MASTER_PROJECT/env/requirements-analysis.txt` → 3 min 48 s; 97 packages (`fresh_venv_pip_freeze.txt`).
2. Copy of this repository + the private derived inputs + the archived reference predictions (both licence-restricted, not in this repository) into a new directory.
3. `env -i HOME=… PATH=<venv>/bin:/usr/bin:/bin DATA=… REFS=… OUT=… bash run_analysis.sh` — a clean environment with no inherited variables.
4. Every result JSON compared leaf by leaf with the archived JSON (`src/compare_runs.py`; timing and environment leaves excluded); per-walk and per-participant CSVs and tables compared byte by byte.

### Run A — single-threaded BLAS (the script's original setting, `OMP/OPENBLAS/MKL_NUM_THREADS=1`), 15 min

| Output compared with archive | numeric leaves | bit-identical | max |diff| | max |diff| outside PAIR-derived leaves | p<0.05 or CI-sign changes |
|---|---|---|---|---|---|
| Stage 03 confirmatory `results_B.json` | 192 | 163 | 7.1×10⁻⁴ | 3.0×10⁻⁴ (H2 Holm p, via H3's p) | none |
| Stage 03–04 exploratory | 136 | 104 | 1.2×10⁻³ | 0 | none |
| Stage 05 verification | 505 | 406 | 7.5×10⁻⁴ | 0 | none |
| Stage 05 walking-only (superseded) | 103 | 82 | 2.6×10⁻⁴ | 0 | none |
| Stage 05 corrected-speed | 613 | 486 | 1.1×10⁻³ | 0 | none |
| Stage 06 common model | 669 | 522 | 7.1×10⁻⁴ | 0 | none |
| Checkpoint verification (reloaded weights vs archived predictions) | 31 | 21 | PAIR up to 2.1×10⁻³ (tolerance 10⁻⁵ **not met**) | — | — |

All differences were in PAIR or in quantities computed from PAIR (and H2's Holm-adjusted p, which shares the Holm step with H3). SPD, MAGF and speed values were bit-identical. Largest PAIR summary change: within-label concordance in PD-GaM 0.6170 vs 0.6181. Table 3 and Table S3 differed in one printed digit each (e.g. PAIR SRM CI bound −0.93 vs −0.92).

**Cause, tested directly.** PAIR is an L2-logistic ranker fitted with L-BFGS on float32 features (C = 0.001). Re-fitting S1 PAIR in the fresh venv: with BLAS forced to 1 thread, BMCLab walk scores differed from the archive by up to 4.3×10⁻⁶; with default threading, by 4.4×10⁻⁷ (= the archived re-instantiation residual) — `pair_thread_sensitivity_test.py`. The archived Stage 03–06 runs used default threading on 2 cores. `run_analysis.sh` was therefore changed so that thread pinning is optional (`PIN_THREADS=1`) and off by default; nothing else in the code changed.

### Run B — default threading (current `run_analysis.sh`), 20.5 min

| Output | Result |
|---|---|
| All 6 result JSONs (2,218 numeric leaves) | **all bit-identical** to the archive |
| Checkpoint verification JSON (31 leaves) | bit-identical; reloaded-weight predictions vs archived predictions max |diff| 4.4×10⁻⁷, within tolerance |
| Per-walk prediction CSVs (Stage 05: 4 files; Stage 06: 1) and participant-level CSVs (Stage 05: 5; Stage 06: 1) | **byte-identical** |
| Stage 03 walk scores / deltas | numerically identical (via results_B and checkpoint check) |
| Tables 2, 3, S3 (CSV) | **byte-identical** to the public package |
| Figure S1 (copied QC image) | byte-identical |
| Figures 1–5, S2 | **not pixel-identical**: same data, same seeded jitter, but 1–2 px layout shifts (tight-layout/text-metric differences; Figure 1 is 1 px taller) |

**Figure differences, investigated.** Re-running the archived Stage 06 figure command with the original system Python reproduces the published figures pixel-for-pixel (bytes differ only by PNG metadata — the same harmless effect already seen in the Stage06 manifest). The same script, same inputs, same matplotlib 3.11.2 / numpy 2.5.3 / Pillow 12.3.0 in a pip-installed venv renders text with slightly different extents; pinning fonttools and python-dateutil to the system versions did not remove it. The likely cause is the build of the plotting stack (wheel vs system install), not data. The plotted values, labels and numbers are the same. Exact figure bytes should not be expected across machines.

## 2. Feature extraction from raw data (Google Colab, CPU)

Honest note on freshness: the Colab VM was the same one used in Stages 03–05 after a reconnect (uptime ≈ 7 h; earlier files still in `/content`; gdown/smplx/huggingface_hub already pip-installed). To isolate the test, everything was done in a new empty directory: fresh git clones at the pinned commits, checkpoint re-downloaded, SMPL npz rebuilt, all pickles re-downloaded at the pinned revision, and the code uploaded from `MASTER_PROJECT` (not the earlier Colab copies). A brand-new VM was not used because it would have meant deleting the runtime; the result would not change the checks below.

| Step | Time | Compared with | Result |
|---|---|---|---|
| setup (clones, assets, data) | 106 s | archived asset md5s and pickle sha256s | all match (10/10 pickles; checkpoint 2c0d06b6…, J_regressor 57176924…, SMPL npz 45a16cf7…) |
| meta | 3 s | `E-LC_walk_meta.csv`, `elc_keep.txt` | byte-identical |
| segment (frozen rule) | 1 s | `elc_walking_segments.json` | byte-identical |
| speed_fixed (all labelled walks + E-LC full and walking-only, 3,093 rows) | 144 s | `speed_features_fixedaxis.csv` | byte-identical |
| speed_arch (Stage 03 as-run E-LC features) | 8 s | `features_E-LC.parquet` | byte-identical |
| MAGF 3DGait (all 90 walks) | 307 s | `magf_3DGait_recheck.npz` | byte-identical (file md5) |
| MAGF E-LC, first 8 recordings | 460 s | `magf_E-LC.npz` rows | 8/8 rows byte-identical |
| walking-only MAGF, first 10 recordings | 88 s | `elc_walkonly_features.npz` rows | 10/10 rows byte-identical, segment counts and frames identical |

Not re-extracted (time budget, not failure): the remaining 62 E-LC MAGF recordings (~40 min), the remaining 60 walking-only recordings (~10 min), and MAGF for PD-GaM, T-SDU-PD and BMCLab (part of `magf_jm.npz`; its 3DGait part matches the re-extraction with cosine ≥ 0.99999996). `features_labeled.parquet` (earlier CARE-PD work) was not regenerated in Stage 07.

## 3. What this does and does not establish

* Established: given the archived derived inputs, every reported statistic, prediction and table is reproduced exactly by the documented code and environment; the model weights now saved reproduce the archived predictions; the feature-extraction code reproduces archived features exactly wherever it was re-run.
* Not established: full end-to-end regeneration of every feature file from raw data in one uninterrupted run; identical figure bytes across machines; behaviour on other CPU counts or BLAS builds (PAIR may differ at ~10⁻³).
* No result in the manuscript depends on any of the differences observed.
