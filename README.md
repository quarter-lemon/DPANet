# DPANet

DPANet estimates battery state of health (SOH) from sequences of health indicators (HIs). It combines cross-period and cross-HI representations through gated fusion and patch attention.

## Installation

Use Python 3.10 or later. Install PyTorch for your platform and then install the project dependencies.

```bash
python -m pip install -r requirements.txt
```

## Dataset workbooks

The prepared HI workbooks for NASA, RVD, and the Wenzhou Sodium-ion Battery Degradation Dataset are included at the default paths below. Each workbook contains one row per cycle, with columns named `Battery`, `Cycle`, and `SoH`, followed by the numeric HI columns. SOH is expressed as a fraction. For RVD, `Battery` identifies the vehicle.

| Dataset | Default workbook | Evaluation |
| --- | --- | --- |
| NASA | `data/NASA/HIs.xlsx` | One fold per battery: B0005, B0006, B0007, B0018 |
| RVD | `data/RVD/HIs.xlsx` | Vehicle split of 60% training, 20% validation, and 20% test |
| Wenzhou Sodium-ion Battery Degradation Dataset | `data/Wenzhou Sodium-ion Battery Degradation Dataset/HIs.xlsx` | NASA-to-sodium-ion transfer evaluated separately for each of the seven target cells |

The raw NASA files for the four evaluated batteries are in `data/NASA/raw/`. The raw RVD is in `data/RVD/raw/`. The RVD HI workbook covers all 300 vehicles used in the experiment.

## Training

Run from the project directory. The NASA command evaluates all four leave-one-battery-out folds. The transfer command pretrains DPANet on all four NASA batteries, then fine-tunes and evaluates it separately on each of the seven target cells.

```bash
python main.py --dataset NASA
python main.py --dataset RVD
python main.py --dataset "Wenzhou Sodium-ion Battery Degradation Dataset"
```

Select one NASA test battery or one sodium-ion target cell as follows. Use `--data` to select a different workbook for the requested dataset.

```bash
python main.py --dataset NASA --battery B0005 --data /path/to/NASA/HIs.xlsx
python main.py --dataset "Wenzhou Sodium-ion Battery Degradation Dataset" --battery H-1-2
```

The default device is CUDA when available. Use `--device cpu` or `--device cuda:0` to select a device. To check the installation with a short run, use a separate output directory.

```bash
python main.py --dataset NASA --battery B0005 --runs 1 --epochs 1 --output quick-check
```

## Results

Each split writes `results.xlsx`, its settings, and per-run checkpoints and predictions under `results/<dataset>/`. Use `--output` to choose a different location. NASA places each split in a subfolder named after the held-out battery. The sodium-ion dataset places per-cell results in `NASA-transfer/<battery>/` and shares the source checkpoints in `NASA-pretraining/`.

The workbook reports RMSE, MAE, and MaxAE for each run.
With multiple runs, the summary includes sample standard deviations and the calibrated 95% interval score (MIS95). 
