import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

import config


def read_groups(path, screen=True):
    frame = pd.read_excel(path, dtype={"Battery": str})
    required = {"Battery", "Cycle", "SoH"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    features = [name for name in frame.columns if name not in required]
    if not features or frame["Battery"].isna().any():
        raise ValueError("The workbook must contain HI columns and battery identifiers.")

    groups = {}
    for name, group in frame.groupby("Battery", sort=False):
        group = group.sort_values("Cycle", kind="mergesort")
        values = group[features + ["SoH", "Cycle"]].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in battery {name}.")
        if group["Cycle"].duplicated().any():
            raise ValueError(f"Duplicate Cycle values in battery {name}.")
        x = values[:, :len(features)]
        if screen:
            keep = np.all(abs(x - x.mean(axis=0)) <= 3 * (x.std(axis=0) + 1e-12), axis=1)
            values = values[keep]
        retained = values
        if len(retained) < config.SEQUENCE_LENGTH + 2:
            raise ValueError(f"Too few retained cycles in battery {name}.")
        groups[name] = (retained[:, :len(features)], retained[:, -2:-1], retained[:, -1:])
    if not groups:
        raise ValueError("The workbook has no usable batteries.")
    return groups, features


def split_groups(groups, dataset, battery):
    if dataset == "RVD":
        names = np.array(sorted(groups), dtype=object)
        if len(names) < 5:
            raise ValueError("RVD requires at least five vehicles.")
        np.random.default_rng(config.SEED).shuffle(names)
        train_end = round(len(names) * 0.6)
        val_end = train_end + round(len(names) * 0.2)
        return tuple(sorted(part.tolist()) for part in (names[:train_end], names[train_end:val_end], names[val_end:]))
    if battery not in groups or len(groups) < 2:
        raise ValueError(f"The held-out battery {battery} and at least one training battery are required.")
    return [name for name in groups if name != battery], [], [battery]


def normalization_stats(x_train):
    if config.NORM_METHOD == "zscore":
        center, scale = x_train.mean(axis=0), x_train.std(axis=0)
    elif config.NORM_METHOD == "min-max":
        center, scale = x_train.min(axis=0), np.ptp(x_train, axis=0)
    else:
        raise ValueError(f"Unknown normalization method: {config.NORM_METHOD}")
    return center, scale


def make_windows(values, soh, cycles, index, stats, smoothing_window, centered):
    center, scale = stats
    normalized = (values - center) / (scale + 1e-12)
    smoothed = pd.DataFrame(normalized).rolling(
        smoothing_window, min_periods=1, center=centered
    ).mean().to_numpy()
    features = np.concatenate([normalized, smoothed], axis=1)
    length = config.SEQUENCE_LENGTH
    windows = np.lib.stride_tricks.sliding_window_view(features, length, axis=0)
    windows = windows[:-1].transpose(0, 2, 1).astype(np.float32, order="C")
    return TensorDataset(
        torch.from_numpy(windows), torch.from_numpy(soh[length:].copy()),
        torch.from_numpy(cycles[length:].copy()),
        torch.full((len(windows), 1), index, dtype=torch.long),
    )


def prepare_datasets(groups, dataset, split):
    stats = normalization_stats(np.concatenate([groups[name][0] for name in split[0]]))
    indices = {name: i for i, name in enumerate(sorted(groups))}
    return {
        name: make_windows(*group, indices[name], stats, config.SMOOTHING_WINDOW[dataset], centered=True)
        for name, group in groups.items()
    }


def wenzhou_datasets(group):
    values, soh, cycles = group
    keep = cycles[:, 0] <= config.WENZHOU_TEST_END
    values, soh, cycles = values[keep], soh[keep], cycles[keep]
    expected = np.arange(1, config.WENZHOU_TEST_END + 1)
    if not np.array_equal(cycles[:, 0], expected):
        raise ValueError("The target cell must contain consecutive cycles 1 through 800.")
    prefix = config.WENZHOU_PREFIX_END
    stats = normalization_stats(values[:prefix])
    dataset = make_windows(values, soh, cycles, 0, stats,
                           config.SMOOTHING_WINDOW[config.WENZHOU_DATASET], centered=False)
    cut = prefix - config.SEQUENCE_LENGTH
    x, y, cycle, index = dataset.tensors
    return {
        "fine_tuning": TensorDataset(x[:cut], y[:cut], cycle[:cut], index[:cut]),
        "test": TensorDataset(x[cut:], y[cut:], cycle[cut:], index[cut:]),
    }


def make_loader(datasets, names, device, shuffle=False):
    return DataLoader(
        ConcatDataset([datasets[name] for name in names]),
        batch_size=config.BATCH_SIZE, shuffle=shuffle,
        num_workers=config.NUM_WORKERS, pin_memory=device.type == "cuda",
    )
