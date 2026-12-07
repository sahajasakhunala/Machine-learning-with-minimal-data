"""Central configuration for the Teaching Machines With Very Little Data project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SPLITS_FILE = DATA_DIR / "splits" / "cifar10_5class_splits.json"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_CSV = RESULTS_DIR / "experiment_results.csv"

# Track A: 5-class subset of CIFAR-10 (30,000 total 32x32 RGB images, 6,000/class)
# Original CIFAR-10 class indices: 0=airplane, 1=automobile, 2=bird, 3=cat, 5=dog
SELECTED_CIFAR10_CLASSES = (0, 1, 2, 3, 5)
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "dog")
NUM_CLASSES = len(CLASS_NAMES)

# Fixed split sizes (sum = 30,000; exact multiples of 5 for clean class stratification)
SPLIT_SEED = 42
TEST_SIZE = 6000       # 20% frozen test set (1,200/class)
VAL_SIZE = 3000        # 10% validation slice (600/class)
UNLABELED_SIZE = 10000 # Unlabeled pool (2,000/class)
TRAIN_POOL_SIZE = 11000  # Full labeled training pool (2,200/class)

# Exact n-ladder from the project plan (total labeled examples; "full" = TRAIN_POOL_SIZE)
N_LADDER = (1, 2, 5, 10, 20, 50, 100, 200, 500, "full")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

# Phase 9 reliability threshold: 90% of Phase 2 baseline full-data test accuracy
RELIABILITY_FRACTION = 0.90
