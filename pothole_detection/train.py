"""
train.py
--------
Model Training Module for Road Pothole Detection System.

Loads the lightweight YOLOv8-nano pretrained model and fine-tunes it on the
pothole dataset defined in data.yaml.  After training the best checkpoint is
copied to models/best.pt so the Streamlit app can load it directly.

Usage:
    python train.py

Prerequisites:
    1. pip install -r requirements.txt
    2. python utils/preprocess.py   (populates dataset/ folder)
"""

import shutil
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Constants  (all paths are relative to the project root)
# ---------------------------------------------------------------------------
MODEL_PATH: str   = "yolov8n.pt"          # Pretrained base model (auto-downloaded)
DATA_YAML: str    = "data.yaml"           # Dataset configuration
EPOCHS: int       = 40                    # Training epochs (30–50 as specified)
IMG_SIZE: int     = 640                   # Input image resolution
BATCH: int        = 16                    # Batch size (reduce if GPU memory limited)
WORKERS: int      = 4                     # DataLoader worker threads
PATIENCE: int     = 15                    # Early-stopping patience (epochs)
SAVE_DIR: str     = "models"              # Destination folder for final weights
PROJECT_NAME: str = "pothole_detector"    # Sub-folder name inside YOLO's run dir
RUN_NAME: str     = "train"               # Experiment run name
DEVICE: str       = ""                    # "" → auto-select (GPU if available, else CPU)

# Project root is the directory that contains this script
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Full path where we want the final model weights
BEST_MODEL_DST: Path = PROJECT_ROOT / SAVE_DIR / "best.pt"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _validate_prerequisites() -> None:
    """Check that data.yaml and dataset images exist before training starts.

    Raises:
        FileNotFoundError: If data.yaml or the training image folder is missing.
    """
    data_yaml_path = PROJECT_ROOT / DATA_YAML
    if not data_yaml_path.exists():
        raise FileNotFoundError(
            f"data.yaml not found at {data_yaml_path}. "
            "Make sure you are running train.py from the project root."
        )

    train_images = PROJECT_ROOT / "dataset" / "images" / "train"
    if not train_images.exists() or not any(train_images.iterdir()):
        raise FileNotFoundError(
            f"Training images directory is empty or missing: {train_images}\n"
            "Please run:  python utils/preprocess.py"
        )

    val_images = PROJECT_ROOT / "dataset" / "images" / "val"
    if not val_images.exists() or not any(val_images.iterdir()):
        raise FileNotFoundError(
            f"Validation images directory is empty or missing: {val_images}\n"
            "Please run:  python utils/preprocess.py"
        )

    print("  ✔  Prerequisites validated — data.yaml and dataset folders found.")


def _copy_best_weights(run_dir: Path, destination: Path) -> None:
    """Locate the best.pt produced by YOLO training and copy it to destination.

    Args:
        run_dir:     Path to the YOLO training output directory.
        destination: Where to copy the best weights file.

    Raises:
        FileNotFoundError: If best.pt cannot be found after training.
    """
    # YOLO saves weights to <run_dir>/weights/best.pt
    source = run_dir / "weights" / "best.pt"

    if not source.exists():
        # Fallback: search recursively in case of unexpected folder layout
        candidates = list(run_dir.rglob("best.pt"))
        if not candidates:
            raise FileNotFoundError(
                f"best.pt not found under {run_dir}. "
                "Training may have failed or did not complete enough epochs."
            )
        source = candidates[0]

    # Create destination folder if needed
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(source), str(destination))
    print(f"  ✔  Best weights copied → {destination}")


def _print_metrics(results) -> None:
    """Extract and pretty-print key validation metrics from training results.

    Args:
        results: The Results object returned by model.train().
    """
    try:
        # Ultralytics stores metrics in results.results_dict
        metrics: dict = results.results_dict if hasattr(results, "results_dict") else {}

        map50     : Optional[float] = metrics.get("metrics/mAP50(B)")
        map50_95  : Optional[float] = metrics.get("metrics/mAP50-95(B)")
        precision : Optional[float] = metrics.get("metrics/precision(B)")
        recall    : Optional[float] = metrics.get("metrics/recall(B)")

        print(f"\n{'='*60}")
        print("  Training Complete — Validation Metrics")
        print(f"{'='*60}")
        print(f"  mAP@0.50       : {map50:.4f}"     if map50      is not None else "  mAP@0.50       : N/A")
        print(f"  mAP@0.50-0.95  : {map50_95:.4f}"  if map50_95   is not None else "  mAP@0.50-0.95  : N/A")
        print(f"  Precision      : {precision:.4f}"  if precision  is not None else "  Precision      : N/A")
        print(f"  Recall         : {recall:.4f}"     if recall     is not None else "  Recall         : N/A")
        print(f"{'='*60}\n")

    except Exception as exc:
        # Metrics printing failure must not crash the overall run
        print(f"  ⚠  Could not display metrics: {exc}")


def train_model() -> None:
    """Full training pipeline: validate prerequisites, fine-tune YOLOv8, save best.pt.

    Steps:
        1. Validate that the dataset and config exist.
        2. Import YOLO from ultralytics.
        3. Load the yolov8n.pt pretrained weights.
        4. Fine-tune on data.yaml for EPOCHS epochs.
        5. Copy best.pt to models/best.pt.
        6. Print validation metrics.

    Raises:
        FileNotFoundError: If prerequisites are not met.
        RuntimeError:      If training fails for any unexpected reason.
    """
    print(f"\n{'='*60}")
    print("  Road Pothole Detection — Model Training")
    print(f"{'='*60}")
    print(f"  Base model  : {MODEL_PATH}")
    print(f"  Data config : {DATA_YAML}")
    print(f"  Epochs      : {EPOCHS}")
    print(f"  Image size  : {IMG_SIZE}")
    print(f"  Batch size  : {BATCH}")
    print(f"  Output      : {BEST_MODEL_DST}")
    print(f"{'='*60}\n")

    # ---- Step 1: Validate prerequisites ----
    print("[1/4] Validating prerequisites …")
    _validate_prerequisites()

    # ---- Step 2: Import YOLO (deferred to catch import errors cleanly) ----
    print("\n[2/4] Loading pretrained YOLOv8-nano model …")
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as imp_err:
        raise RuntimeError(
            "Ultralytics package not found. "
            "Install it with:  pip install ultralytics"
        ) from imp_err

    # Load the pretrained YOLOv8-nano model
    # The .pt file is downloaded automatically from Ultralytics servers
    model = YOLO(MODEL_PATH)
    print(f"  ✔  Model loaded: {MODEL_PATH}")

    # ---- Step 3: Fine-tune on pothole dataset ----
    print(f"\n[3/4] Starting fine-tuning for {EPOCHS} epochs …")
    print("  (Validation metrics are logged after each epoch)\n")

    results = model.train(
        data      = str(PROJECT_ROOT / DATA_YAML),  # absolute path avoids CWD issues
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH,
        workers   = WORKERS,
        patience  = PATIENCE,          # early stopping
        device    = DEVICE,            # auto-select GPU/CPU
        project   = str(PROJECT_ROOT / "runs"),
        name      = f"{PROJECT_NAME}_{RUN_NAME}",
        exist_ok  = True,              # overwrite previous run with same name
        save      = True,              # save best and last checkpoints
        plots     = True,              # generate training plots
        val       = True,              # run validation after each epoch
        verbose   = True,
        # Data augmentation (improves generalisation on small datasets)
        hsv_h     = 0.015,
        hsv_s     = 0.7,
        hsv_v     = 0.4,
        degrees   = 5.0,
        translate = 0.1,
        scale     = 0.5,
        shear     = 2.0,
        flipud    = 0.0,
        fliplr    = 0.5,
        mosaic    = 1.0,
    )

    print("\n  ✔  Training finished.")

    # ---- Step 4: Copy best weights to models/best.pt ----
    print("\n[4/4] Saving best weights to models/best.pt …")
    # YOLO saves results to project/<name>/
    run_dir = PROJECT_ROOT / "runs" / f"{PROJECT_NAME}_{RUN_NAME}"
    _copy_best_weights(run_dir, BEST_MODEL_DST)

    # ---- Print final metrics ----
    _print_metrics(results)

    print("  All done!  Run the app with:  streamlit run app.py\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        train_model()
    except FileNotFoundError as fnf_err:
        print(f"\n[ERROR] File not found:\n  {fnf_err}")
    except RuntimeError as rt_err:
        print(f"\n[ERROR] Runtime error:\n  {rt_err}")
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user.")
    except Exception as exc:
        print(f"\n[ERROR] Unexpected error during training:\n  {exc}")
