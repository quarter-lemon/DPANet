import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
from dataloader import make_loader, prepare_datasets, read_groups, split_groups, wenzhou_datasets
from metrics import interval_metrics, monotone_decreasing, point_metrics
from model import DPANet
from train import fit, predict


def parse_args():
    parser = argparse.ArgumentParser(description="Train DPANet for battery SOH estimation.")
    parser.add_argument("--dataset", choices=(*config.TRAINING, config.WENZHOU_DATASET), default=config.DATASET)
    parser.add_argument("--data", type=Path, help="Path to the dataset's HIs.xlsx workbook.")
    parser.add_argument("--battery", help="NASA test battery or sodium-ion transfer target cell.")
    parser.add_argument("--output", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--runs", type=int, default=config.RUNS)
    parser.add_argument("--epochs", type=int, help="Override the epoch count for each training stage.")
    args = parser.parse_args()
    if args.runs < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("--runs and --epochs must be positive.")
    if args.battery and args.battery not in config.BATTERIES.get(args.dataset, ()):
        parser.error("--battery must be a valid NASA test battery or sodium-ion target cell.")
    return args


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def training_preset(preset, epochs):
    preset = dict(preset)
    if epochs is not None:
        preset.update(epochs=epochs, schedule=epochs, warmup=min(preset["warmup"], epochs - 1))
    return preset


def pretrain_nasa(args, device, target_features):
    path = config.DATA_DIR / "NASA" / "HIs.xlsx"
    groups, features = read_groups(path)
    if set(groups) != set(config.BATTERIES["NASA"]):
        raise ValueError("NASA pretraining requires all four source batteries.")
    if features != target_features:
        raise ValueError("Source and target HI columns must match in name and order.")
    preset = training_preset(config.TRAINING["NASA"], args.epochs)
    names = list(groups)
    settings = {
        "dataset": "NASA", "train": names, "features": features,
        "workbook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "training": preset, "batch_size": config.BATCH_SIZE, "seed": config.SEED,
        "normalization": config.NORM_METHOD, "sequence_length": config.SEQUENCE_LENGTH,
        "smoothing_window": config.SMOOTHING_WINDOW["NASA"],
    }
    datasets = prepare_datasets(groups, "NASA", (names, [], []))
    loader = make_loader(datasets, names, device, shuffle=True)
    directory = args.output / config.WENZHOU_DATASET / "NASA-pretraining"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    for run in range(1, args.runs + 1):
        checkpoint = directory / f"run{run}.pt"
        seed = config.SEED + 997 * run
        if checkpoint.is_file():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["settings"] != settings or saved["seed"] != seed:
                raise ValueError(f"Pretraining settings differ in {directory}. Choose a new --output.")
        else:
            seed_run(seed)
            print(f"NASA pretraining run {run}/{args.runs}", flush=True)
            model = DPANet(len(features) * 2).to(device)
            fit(model, loader, None, device, preset)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"model_state": model.state_dict(), "seed": seed, "settings": settings}, temporary)
            temporary.replace(checkpoint)
        checkpoints.append(checkpoint)
    return checkpoints, settings


def run_fold(args, path, groups, features, battery, device, preset, transfer=None):
    split = split_groups(groups, args.dataset, battery) if transfer is None else ([battery], [], [battery])
    directory = args.output / args.dataset
    if transfer is not None:
        directory /= "NASA-transfer"
    if battery is not None:
        directory /= battery
    directory.mkdir(parents=True, exist_ok=True)
    settings = {
        "dataset": args.dataset, "battery": battery,
        "workbook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "training": preset, "batch_size": config.BATCH_SIZE, "seed": config.SEED,
        "normalization": config.NORM_METHOD, "sequence_length": config.SEQUENCE_LENGTH,
        "smoothing_window": config.SMOOTHING_WINDOW[args.dataset],
        "features": features, "train": split[0], "validation": split[1], "test": split[2],
    }
    if transfer is not None:
        checkpoints, source_settings = transfer
        settings["pretraining"] = source_settings
        settings["fine_tuning_cycles"] = [1, config.WENZHOU_PREFIX_END]
        settings["test_cycles"] = [config.WENZHOU_PREFIX_END + 1, config.WENZHOU_TEST_END]
        settings["smoothing"] = "trailing"
    manifest = directory / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Settings differ from the existing experiment in {directory}. Choose a new --output.")
    manifest.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    if transfer is None:
        datasets = prepare_datasets(groups, args.dataset, split)
        training = make_loader(datasets, split[0], device, shuffle=True)
        validation = make_loader(datasets, split[1], device) if split[1] else None
        test = make_loader(datasets, split[2], device)
        test_groups = np.concatenate([np.repeat(name, len(datasets[name])) for name in split[2]])
    else:
        datasets = wenzhou_datasets(groups[battery])
        training = make_loader(datasets, ["fine_tuning"], device, shuffle=True)
        validation = None
        test = make_loader(datasets, ["test"], device)
        test_groups = np.repeat(battery, len(datasets["test"]))

    rows, predictions = [], []
    for run in range(1, args.runs + 1):
        folder = directory / "runs" / f"run{run}"
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / "model.pt"
        prediction_file = folder / "predictions.npz"
        seed = config.SEED + 997 * run
        if checkpoint.is_file() and prediction_file.is_file():
            with np.load(prediction_file, allow_pickle=False) as saved:
                truth, prediction, cycles = saved["y_true"], saved["y_pred"], saved["cycles"]
        else:
            seed_run(seed)
            print(f"{args.dataset} {battery or ''} run {run}/{args.runs}", flush=True)
            model = DPANet(len(features) * 2).to(device)
            if transfer is not None:
                source = torch.load(checkpoints[run - 1], map_location="cpu", weights_only=True)
                model.load_state_dict(source["model_state"])
            fit(model, training, validation, device, preset)
            truth, prediction, cycles = predict(model, test, device)
            if args.dataset == "RVD":
                for name in split[2]:
                    selection = test_groups == name
                    prediction[selection] = monotone_decreasing(prediction[selection])
            if not np.isfinite(prediction).all():
                raise FloatingPointError("The model produced non-finite test predictions.")
            temporary = folder / "model.tmp"
            torch.save({"model_state": model.state_dict(), "seed": seed, "settings": settings}, temporary)
            temporary.replace(checkpoint)
            temporary = folder / "predictions.tmp.npz"
            np.savez_compressed(temporary, y_true=truth, y_pred=prediction, cycles=cycles, groups=test_groups)
            temporary.replace(prediction_file)
        metrics = point_metrics(truth, prediction)
        predictions.append(prediction)
        rows.append({"run": run, "seed": seed, **metrics})
        print(f"Run {run}: {metrics}", flush=True)

    results = pd.DataFrame(rows)
    summary = {key: float(results[key].mean()) for key in ("RMSE", "MAE", "MaxAE")}
    if args.runs > 1:
        summary.update({f"{key}_SD": float(results[key].std()) for key in ("RMSE", "MAE", "MaxAE")})
        interval, lower, upper, calibration = interval_metrics(
            truth, predictions, test_groups, args.dataset, config.SEED
        )
        summary.update(interval)
        np.savez_compressed(directory / "intervals.npz", y_true=truth, cycles=cycles,
                            groups=test_groups, lower=lower, upper=upper, calibration=calibration)
    temporary = directory / "results.tmp.xlsx"
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Runs", index=False)
        pd.DataFrame([summary]).to_excel(writer, sheet_name="Summary", index=False)
    temporary.replace(directory / "results.xlsx")
    print(f"Saved {directory / 'results.xlsx'}", flush=True)


def main():
    args = parse_args()
    path = args.data or config.DATA_DIR / args.dataset / "HIs.xlsx"
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this system.")
    is_transfer = args.dataset == config.WENZHOU_DATASET
    preset = training_preset(
        config.WENZHOU_FINE_TUNING if is_transfer else config.TRAINING[args.dataset], args.epochs
    )
    groups, features = read_groups(path, screen=not is_transfer)
    if args.dataset in config.BATTERIES:
        expected = set(config.BATTERIES[args.dataset])
        if set(groups) != expected:
            raise ValueError(f"Expected battery IDs: {', '.join(config.BATTERIES[args.dataset])}.")
    folds = (args.battery,) if args.battery else config.BATTERIES.get(args.dataset, (None,))
    transfer = pretrain_nasa(args, device, features) if is_transfer else None
    for battery in folds:
        run_fold(args, path, groups, features, battery, device, preset, transfer)


if __name__ == "__main__":
    main()
