# Chest radiograph threshold experiments

Code and result tables for a study of DenseNet-121 and ConvNeXt-Tiny, each trained ten times on NIH ChestX-ray14 and tested on VinDr-CXR.

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | Data preparation, training and predictions (run on Kaggle, two Tesla T4 GPUs) |
| `analysis_rerun.py` | Main statistical analysis |
| `resolve_boundary.py` | Repeats intervals close to 90% with 1,000,000 bootstrap samples |
| `multiple_testing_check.py` | Comparison with 90% corrected for nine findings |
| `additional_checks.py` | Local sample size, images flagged, validation curves |
| `make_figures.py` | Figures 1 to 6 |
| `tables/` | Result tables and the list of NIH images in each set |

## Data

The radiographs are not included. Obtain them from the original sources:

- NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC
- VinDr-CXR: https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection
- 256 x 256 version of VinDr-CXR: https://www.kaggle.com/datasets/xhlulu/vinbigdata-chest-xray-resized-png-256x256

## Running

Run `pipeline.py`, then `analysis_rerun.py`. The last three scripts read the folder that these produce:

    python make_figures.py RESULTS_DIR figures
    python additional_checks.py RESULTS_DIR
    python multiple_testing_check.py RESULTS_DIR DenseNet121

`RESULTS_DIR` must contain `PJR_full_rerun` and `PJR_revision_2026-12-25`.

An artificial intelligence assistant (Claude, Anthropic) was used to write the code.
