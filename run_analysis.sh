#!/usr/bin/env bash
# Reproduce every analysis of Stages 03-06 from the private derived inputs (CPU only, ~20 min on 2 cores).
# Usage: DATA=<private_inputs_dir> REFS=<private_reference_predictions_dir> OUT=<output_dir> ./run_analysis.sh
set -euo pipefail
: "${DATA:?set DATA to the private inputs directory (see docs/REPRODUCE.md)}"; : "${OUT:?set OUT}"; REFS="${REFS:-}"
SRC="$(cd "$(dirname "$0")/src" && pwd)"; mkdir -p "$OUT"
# BLAS threading: the archived Stage 03-06 runs used the library default (2 cores). The PAIR ranker (L-BFGS on float32
# features) is sensitive at the ~1e-6 level to BLAS summation order, so forcing 1 thread changes PAIR scores by up to ~2e-3
# (see docs/REPRODUCIBILITY_TEST_REPORT.md). Set PIN_THREADS=1 to force single-threaded BLAS; by default nothing is forced.
if [ "${PIN_THREADS:-0}" = "1" ]; then export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; fi
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run_log.txt"; }
log "Stage 03 confirmatory (as-run; archived speed feature)";  python -I "$SRC/run_B.py" "$DATA" "$OUT/stage03_confirmatory" > "$OUT/stage03.log" 2>&1
log "Stage 03-04 exploratory";                                 python -I "$SRC/exploratory_B.py" "$DATA" "$OUT/stage03_confirmatory" "$OUT/stage03_exploratory" > "$OUT/stage03_expl.log" 2>&1
log "Stage 05 independent verification (archived speed)";      python -I "$SRC/stage05_verify.py" "$DATA" "$OUT/stage03_confirmatory" "$OUT/stage05_verification" "$OUT/PRIVATE_stage05" > "$OUT/stage05_verify.log" 2>&1
log "Stage 05 walking-only (SUPERSEDED version, kept for history)"; mkdir -p "$OUT/PRIVATE_stage05/predictions" "$OUT/PRIVATE_stage05/patient_level"
python -I "$SRC/stage05_walkonly_analysis.py" "$DATA" "$DATA/elc_walkonly_features.npz" "$OUT/stage05_walkonly_superseded" "$OUT/PRIVATE_stage05" > "$OUT/stage05_walkonly.log" 2>&1
log "Stage 05 corrected-speed re-analysis";                    python -I "$SRC/stage05_corrected.py" "$DATA" "$DATA/speed_features_fixedaxis.csv" "$DATA/elc_walkonly_features.npz" "$OUT/stage05_corrected" "$OUT/PRIVATE_stage05" > "$OUT/stage05_corrected.log" 2>&1
log "Stage 06 common-model robustness";                        python -I "$SRC/stage06_common_model.py" "$DATA" "$DATA/speed_features_fixedaxis.csv" "$DATA/elc_walkonly_features.npz" "$OUT/stage06_common_model" "$OUT/PRIVATE_stage06" > "$OUT/stage06.log" 2>&1
if [ -n "$REFS" ]; then log "Checkpoints: save weights + verify against archived predictions"; python -I "$SRC/save_checkpoints.py" --data "$DATA" --refs "$REFS" --out "$OUT/checkpoints" > "$OUT/checkpoints.log" 2>&1; fi
log "Figures and tables";  mkdir -p "$OUT/figures_inputs/02_ELC_WALKING_ONLY" "$OUT/figures_inputs/04_FIGURES_AND_TABLES"
python -I "$SRC/stage05_figures_tables.py" "$OUT/stage05_corrected/stage05_corrected_results.json" "$OUT/PRIVATE_stage05/patient_level/patient_deltas_CORRECTED.csv" "$OUT/PRIVATE_stage05/predictions/walk_predictions_CORRECTED_speed.csv" "$DATA/features_E-LC.parquet" "$DATA/speed_features_fixedaxis.csv" "$OUT/figures_inputs/04_FIGURES_AND_TABLES" > "$OUT/figs5.log" 2>&1
cp "$DATA/QC_segmentation_8random_state_hidden.png" "$OUT/figures_inputs/02_ELC_WALKING_ONLY/QC_segmentation_8random_state_hidden.png"
python -I "$SRC/stage06_figures_tables.py" "$OUT/stage05_corrected/stage05_corrected_results.json" "$OUT/PRIVATE_stage05/patient_level/patient_deltas_CORRECTED.csv" "$OUT/stage06_common_model/stage06_common_model_results.json" "$OUT/PRIVATE_stage06/patient_level/stage06_patient_deltas_S1_S2.csv" "$OUT/figures_inputs" "$OUT/figures" "$OUT/tables" > "$OUT/figs6.log" 2>&1
log "DONE"
