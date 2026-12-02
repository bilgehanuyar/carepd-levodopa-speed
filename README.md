# Levodopa responsiveness of 3D gait-severity models in Parkinson's disease: a two-site comparison with walking speed

Analysis code for the study of whether learned 3D gait-severity scores (trained on clinician MDS-UPDRS item 3.10 labels in CARE-PD) register within-person levodopa OFF→ON change at two external sites (BMCLab, Emory levodopa-challenge E-LC), and how that change compares with walking speed derived from the same reconstructed motion.

**This repository contains code only — no data.** CARE-PD must be obtained from its official source under its terms of use; derived per-walk or per-participant data are not redistributed (see `data_private_NOT_INCLUDED/README.md`).

## Contents

```
run_analysis.sh                     whole analysis in one command (DATA, REFS, OUT environment variables; PIN_THREADS optional)
src/                                scorers (SPD speed/cadence model, MotionAGFormer head, within-person PAIR ranker), endpoints,
                                    confirmatory / exploratory / robustness scripts, checkpoint re-instantiation, figures, comparison tools
  features_archived.py              features as originally run (contains the documented speed-axis issue; kept unchanged)
  features_fixed.py                 corrected vertical axis used for all reported speed results
scripts/colab_feature_extraction/   extraction_pipeline.py: raw CARE-PD -> speed features, walking segments, frozen MotionAGFormer features
env/                                pinned analysis environment; pip freeze of the feature-extraction environment
docs/REPRODUCE.md                   step-by-step reproduction, pinned dataset revision, repository commits, asset checksums
docs/REPRODUCIBILITY_TEST_REPORT.md fresh-environment re-run: all results reproduced bit-for-bit (with default BLAS threading)
docs/checksums/                     sha256 of the CARE-PD pickles and md5 of model assets used
notebooks/reproduce_analysis.ipynb  notebook wrapper around run_analysis.sh
```

## Quick start

```bash
python3.13 -m venv venv && . venv/bin/activate
pip install -r env/requirements-analysis.txt
DATA=/path/to/derived_inputs OUT=/path/to/output bash run_analysis.sh      # ~16 min on 2 CPU cores
```

Feature extraction from the raw dataset: see `docs/REPRODUCE.md` (part A).

## Data and licence

* CARE-PD (Hugging Face `vida-adl/CARE-PD`, revision `d53fe929…`). Please cite CARE-PD and the original cohort publications as required by its terms of use.
* Code in this repository: MIT licence (see `LICENSE`).

## Citation

Citation details will be added when the article is published.
