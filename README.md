# Learnable activation smoothness and Grad-CAM in pretrained CNNs (still-image action recognition)

Code, analysis plans and per-run results for the paper
"Does Learnable Activation Smoothness Improve Grad-CAM? A Controlled Negative Study on Still-Image Action Recognition".

## Contents

| Folder | What it holds |
|---|---|
| `notebooks/1_study_V4.ipynb` | Full study code (data audit, per-seed splits, activation units, training, explanation metrics, sanity checks). Set `DATASET = "HAR"` or `"S40"`. |
| `notebooks/2_parallel_runner.ipynb` | Same study code, run with one worker per GPU and optional job sharding. Gives identical results. |
| `results/HAR/530baf357f/`, `results/S40/270b36ca73/` | One folder per run: `result.json`, `history.json`, `explanations.csv`, `cascading.csv`; label randomisation in `randlabel_*`; `prereg.json` and `config.json`. Model checkpoints are not included. |
| `analysis/` | Scripts that produce every number, table and figure in the paper. |
| `analysis_outputs/` | Their outputs (test families with Holm correction, metric validity, sanity checks, replication, sensitivity). |

## Analysis plan

`prereg.json` in each results folder was written and hashed before training.
SHA-256 prefixes: HAR `d01a01a5`, Stanford 40 `d35ef707`. Run folders are named after the configuration fingerprint.

## Reproducing the analysis (from the repository root)

```bash
pip install numpy pandas scipy matplotlib
python analysis/analysis.py results/HAR/530baf357f analysis_outputs/HAR
python analysis/analysis.py results/S40/270b36ca73 analysis_outputs/S40
python analysis/replication.py      # HAR vs Stanford 40
python analysis/sensitivity.py      # shared non-empty images, signed Grad-CAM, TOST
mkdir -p figures && python analysis/figures.py
```

## Reproducing the training

Run `notebooks/1_study_V4.ipynb` on a GPU (we used a Tesla T4, PyTorch 2.11, torchvision 0.26) with the Kaggle HAR dataset or Stanford 40 attached.
Five seeds (42, 7, 2024, 123, 3407), five activation settings, three backbones; 76 jobs per dataset.

## Data

- HAR: Kaggle "Human Action Recognition (HAR) Dataset".
- Stanford 40 Actions: official images and train/test split from the dataset authors.

The datasets are not redistributed here.
