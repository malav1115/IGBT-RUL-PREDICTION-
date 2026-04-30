# IGBT RUL Prediction

Code and data for IGBT (Insulated-Gate Bipolar Transistor) Remaining Useful Life prediction.

## Contents

- `rul_pipeline.py` — main pipeline (data loading, feature extraction, HI, RUL, models, ensemble)
- `paper_pipeline.py` — reproduction of Wang et al. 2023 paper-method baseline
- `besttt_v2.ipynb` — leakage-free, multi-channel, physics-aware notebook (entry point)
- `_build_*.py` — scripts that generate the various notebook variants
- `archive/archive (2)/Device5  1.mat` — IGBT degradation dataset (Device 5)

## Run on Google Colab

Open `besttt_v2.ipynb` in Colab. The first code cell will clone this repo and set up the working directory automatically.

## Run locally

```bash
git clone https://github.com/malav1115/IGBT-RUL-PREDICTION-.git
cd IGBT-RUL-PREDICTION-
jupyter notebook besttt_v2.ipynb
```
