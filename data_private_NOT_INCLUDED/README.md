# Private derived inputs — NOT included in any shareable package

These files are derived per-walk / per-participant from CARE-PD (Hugging Face `vida-adl/CARE-PD`, revision d53fe929…).
CARE-PD is treated here as CC BY-NC-ND 4.0 (the stricter of the two licence statements found: the Hugging Face tag says CC BY-NC-ND 4.0, the CARE-PD terms-of-use page says CC BY-NC 4.0). Under that reading derived per-walk data and labels must not be redistributed. Anyone reproducing the work should obtain CARE-PD under its terms and regenerate these files with `scripts/colab_feature_extraction/extraction_pipeline.py`.

Place the files in one directory and pass it as `DATA` to `run_analysis.sh`. Expected names:

| File | Content | Produced by |
|---|---|---|
| features_labeled.parquet | 2,953 labelled walks × 209 biomechanical features (archived-axis speed) | `src/features_archived.py` (earlier CARE-PD work) |
| magf_jm.npz | 2,953 × 512 frozen MotionAGFormer-S joint-mean features, training cohorts | `extraction_pipeline.py magf` |
| features_E-LC.parquet | E-LC paired-participant features, archived (bugged) speed axis — Stage 03 as-run | `extraction_pipeline.py speed_arch` |
| magf_E-LC.npz | 70 E-LC recordings × 512 MAGF features | `extraction_pipeline.py magf --cohort E-LC` |
| speed_features_fixedaxis.csv | corrected speed features: labelled_full, ELC_full, ELC_walkonly | `extraction_pipeline.py speed_fixed` |
| elc_walkonly_features.npz | MAGF features on frozen-rule walking segments (E-LC) | `extraction_pipeline.py walkonly` |
| elc_walking_segments.json | walking segments per E-LC recording | `extraction_pipeline.py segment` |
| E-LC_walk_meta.csv, elc_keep.txt | E-LC metadata; participants with both medication states | `extraction_pipeline.py meta` |
| KUL-DT-T_walk_meta.csv | metadata only (not used in the analysis) | Stage 03 Colab notebook |
| magf_3DGait_recheck.npz | re-extraction of 3DGait used as an identity check | `extraction_pipeline.py magf --cohort 3DGait` |
| stage05_walkonly_partial.pkl | Stage 05 walking-only intermediate (history) | Colab `stage05_walkonly.py` |
| QC_segmentation_8random_state_hidden.png | segmentation QC plot (medication state hidden) | Colab |

Optional `REFS` directory (archived walk-level predictions used to verify the saved weights):
`stage03_walk_scores_BMCLab.csv`, `stage03_walk_scores_ELC.csv`, `stage05_walk_predictions_CORRECTED_speed.csv`, `stage06_walk_predictions_S1_S2.csv`.

sha256 checksums of all of these are in the internal archive manifest (`MANIFEST_INTERNAL_SHA256.txt`).
