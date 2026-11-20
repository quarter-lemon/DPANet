from pathlib import Path

WENZHOU_DATASET = "Wenzhou Sodium-ion Battery Degradation Dataset"
DATASET = "NASA"  # "NASA", "RVD", or WENZHOU_DATASET
DEVICE = "auto"  # "auto", "cpu", "cuda", or "cuda:0"
NORM_METHOD = "zscore"  # "zscore" or "min-max"
DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = Path("results")
SEED = 42
RUNS = 10
BATCH_SIZE = 128
NUM_WORKERS = 0
SEQUENCE_LENGTH = 15

BATTERIES = {
    "NASA": ("B0005", "B0006", "B0007", "B0018"),
    WENZHOU_DATASET: ("bs-11.5", "H-1-2", "H-2-1", "H-5-1", "H-7-1", "ys-10.8", "ys-11.2"),
}

TRAINING = {
    "NASA": dict(epochs=200, schedule=200, lr=1e-3, warmup=10, ema=0.999),
    "RVD": dict(epochs=100, schedule=100, lr=7e-4, warmup=10, ema=0.999),
}

WENZHOU_FINE_TUNING = TRAINING["RVD"].copy()
WENZHOU_PREFIX_END = 100
WENZHOU_TEST_END = 800

SMOOTHING_WINDOW = {"NASA": 3, "RVD": 21, WENZHOU_DATASET: 3}
