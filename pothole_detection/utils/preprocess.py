"""
utils/preprocess.py
-------------------
Data Preprocessing Module for Road Pothole Detection System.

Reads Pascal VOC XML annotations from the raw dataset, converts them to
YOLO format (normalized cx cy w h), splits data 80/20 into train/val sets,
copies images and label .txt files into the correct dataset/ sub-folders.

Usage:
    python utils/preprocess.py

The original dataset folder is NEVER modified.
"""

import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
TRAIN_SPLIT: float = 0.80          # 80 % train, 20 % val
CLASS_MAPPING: dict[str, int] = {"pothole": 0}

# Root of the project (two levels up from this file: utils/ -> project_root/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Raw dataset provided by the user (must contain images/ and annotations/)
RAW_DATASET_DIR: Path = PROJECT_ROOT / "raw_dataset"

# Destination dataset folder that YOLO will read
DATASET_DIR: Path = PROJECT_ROOT / "dataset"

# Sub-paths inside the destination dataset
IMAGES_TRAIN: Path = DATASET_DIR / "images" / "train"
IMAGES_VAL: Path   = DATASET_DIR / "images" / "val"
LABELS_TRAIN: Path = DATASET_DIR / "labels" / "train"
LABELS_VAL: Path   = DATASET_DIR / "labels" / "val"

# Supported image extensions
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")

# Common annotation folder names used by the Kaggle pothole dataset
ANNOTATION_FOLDER_CANDIDATES: tuple[str, ...] = (
    "annotations",
    "Annotations",
    "labels",
    "Labels",
)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _find_annotation_dir(raw_dir: Path) -> Optional[Path]:
    """Return the annotation directory inside raw_dir if it exists.

    Args:
        raw_dir: Root of the raw dataset.

    Returns:
        Path to the annotation folder, or None if not found.
    """
    for candidate in ANNOTATION_FOLDER_CANDIDATES:
        candidate_path = raw_dir / candidate
        if candidate_path.is_dir():
            return candidate_path
    return None


def _find_image_dir(raw_dir: Path) -> Optional[Path]:
    """Return the images directory inside raw_dir.

    Args:
        raw_dir: Root of the raw dataset.

    Returns:
        Path to the images folder, or None if not found.
    """
    for candidate in ("images", "Images", "JPEGImages"):
        candidate_path = raw_dir / candidate
        if candidate_path.is_dir():
            return candidate_path
    return None


def parse_voc_xml(xml_path: Path) -> tuple[int, int, list[tuple[int, str, int, int, int, int]]]:
    """Parse a single Pascal VOC XML annotation file.

    Args:
        xml_path: Absolute path to the .xml annotation file.

    Returns:
        Tuple of (image_width, image_height, list_of_objects) where each
        object is (class_id, class_name, xmin, ymin, xmax, ymax).

    Raises:
        ValueError: If the XML is missing required fields.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Extract image dimensions from <size> tag
    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"<size> tag missing in {xml_path}")

    img_width  = int(size_node.findtext("width",  default="0"))
    img_height = int(size_node.findtext("height", default="0"))

    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions ({img_width}x{img_height}) in {xml_path}")

    objects: list[tuple[int, str, int, int, int, int]] = []

    for obj in root.findall("object"):
        name = obj.findtext("name", default="").strip().lower()

        # Skip unknown classes not in our mapping
        if name not in CLASS_MAPPING:
            continue

        class_id = CLASS_MAPPING[name]
        bndbox   = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = int(float(bndbox.findtext("xmin", default="0")))
        ymin = int(float(bndbox.findtext("ymin", default="0")))
        xmax = int(float(bndbox.findtext("xmax", default="0")))
        ymax = int(float(bndbox.findtext("ymax", default="0")))

        # Clamp to image boundaries
        xmin = max(0, min(xmin, img_width))
        xmax = max(0, min(xmax, img_width))
        ymin = max(0, min(ymin, img_height))
        ymax = max(0, min(ymax, img_height))

        if xmax <= xmin or ymax <= ymin:
            # Degenerate box — skip
            continue

        objects.append((class_id, name, xmin, ymin, xmax, ymax))

    return img_width, img_height, objects


def voc_to_yolo(
    class_id: int,
    xmin: int,
    ymin: int,
    xmax: int,
    ymax: int,
    img_width: int,
    img_height: int,
) -> tuple[int, float, float, float, float]:
    """Convert Pascal VOC bounding box to YOLO normalized format.

    Args:
        class_id:   Integer class identifier.
        xmin:       Left pixel coordinate.
        ymin:       Top pixel coordinate.
        xmax:       Right pixel coordinate.
        ymax:       Bottom pixel coordinate.
        img_width:  Width of the image in pixels.
        img_height: Height of the image in pixels.

    Returns:
        Tuple of (class_id, cx, cy, w, h) with coordinates in [0, 1].
    """
    cx = (xmin + xmax) / (2.0 * img_width)
    cy = (ymin + ymax) / (2.0 * img_height)
    w  = (xmax - xmin) / float(img_width)
    h  = (ymax - ymin) / float(img_height)

    # Clamp to valid range
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    w  = min(max(w,  0.0), 1.0)
    h  = min(max(h,  0.0), 1.0)

    return class_id, cx, cy, w, h


def create_output_dirs() -> None:
    """Create all required output directories if they do not exist."""
    for directory in (IMAGES_TRAIN, IMAGES_VAL, LABELS_TRAIN, LABELS_VAL):
        directory.mkdir(parents=True, exist_ok=True)
        print(f"  ✔  Directory ready: {directory.relative_to(PROJECT_ROOT)}")


def preprocess_dataset(raw_dir: Path = RAW_DATASET_DIR) -> None:
    """Main preprocessing pipeline.

    1. Locates images and XML annotations inside raw_dir.
    2. Pairs each image with its matching annotation file.
    3. Converts VOC XML → YOLO .txt label files.
    4. Randomly splits pairs 80/20 into train/val.
    5. Copies images and label files into dataset/ sub-folders.

    Args:
        raw_dir: Root of the raw dataset (contains images/ and annotations/).

    Raises:
        FileNotFoundError: If raw_dir, image dir, or annotation dir is missing.
    """
    # ------------------------------------------------------------------ #
    # Validate raw dataset location
    # ------------------------------------------------------------------ #
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}\n"
            "Please download the Kaggle pothole dataset and place it at:\n"
            f"  {raw_dir}\n"
            "Expected structure:\n"
            "  raw_dataset/\n"
            "    images/      (road images)\n"
            "    annotations/ (Pascal VOC XML files)"
        )

    image_dir = _find_image_dir(raw_dir)
    if image_dir is None:
        raise FileNotFoundError(
            f"Could not find an images sub-folder inside {raw_dir}. "
            "Expected one of: images/, Images/, JPEGImages/"
        )

    annotation_dir = _find_annotation_dir(raw_dir)
    if annotation_dir is None:
        raise FileNotFoundError(
            f"Could not find an annotations sub-folder inside {raw_dir}. "
            "Expected one of: annotations/, Annotations/, labels/, Labels/"
        )

    print(f"\n{'='*60}")
    print("  Road Pothole Detection — Data Preprocessing")
    print(f"{'='*60}")
    print(f"  Image dir      : {image_dir}")
    print(f"  Annotation dir : {annotation_dir}")
    print(f"  Output dir     : {DATASET_DIR}")
    print(f"  Train split    : {TRAIN_SPLIT:.0%}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------ #
    # Create output folder structure
    # ------------------------------------------------------------------ #
    print("[1/5] Creating output directories …")
    create_output_dirs()

    # ------------------------------------------------------------------ #
    # Collect all image files
    # ------------------------------------------------------------------ #
    print("\n[2/5] Scanning images …")
    all_images: list[Path] = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    all_images.sort()
    print(f"  Found {len(all_images)} image(s).")

    if not all_images:
        raise FileNotFoundError(
            f"No images found in {image_dir}. "
            f"Supported extensions: {IMAGE_EXTENSIONS}"
        )

    # ------------------------------------------------------------------ #
    # Pair images with annotations
    # ------------------------------------------------------------------ #
    print("\n[3/5] Pairing images with XML annotations …")
    paired: list[tuple[Path, Path]] = []
    skipped_no_xml: int = 0

    for img_path in all_images:
        xml_path = annotation_dir / (img_path.stem + ".xml")
        if xml_path.exists():
            paired.append((img_path, xml_path))
        else:
            skipped_no_xml += 1

    print(f"  Paired  : {len(paired)}")
    print(f"  Skipped (no matching XML): {skipped_no_xml}")

    if not paired:
        raise ValueError(
            "No image-annotation pairs found. "
            "Check that XML filenames match image filenames (without extension)."
        )

    # ------------------------------------------------------------------ #
    # Random 80/20 split
    # ------------------------------------------------------------------ #
    print("\n[4/5] Splitting into train / val …")
    random.seed(RANDOM_SEED)
    random.shuffle(paired)

    split_idx  = int(len(paired) * TRAIN_SPLIT)
    train_pairs: list[tuple[Path, Path]] = paired[:split_idx]
    val_pairs:   list[tuple[Path, Path]] = paired[split_idx:]

    print(f"  Train : {len(train_pairs)} samples")
    print(f"  Val   : {len(val_pairs)} samples")

    # ------------------------------------------------------------------ #
    # Convert + copy
    # ------------------------------------------------------------------ #
    print("\n[5/5] Converting annotations and copying files …")

    total_annotations: int = 0
    skipped_parse_errors: int = 0

    def _process_pairs(
        pairs: list[tuple[Path, Path]],
        img_out_dir: Path,
        lbl_out_dir: Path,
        split_name: str,
    ) -> int:
        """Process one split (train or val).

        Args:
            pairs:        List of (image_path, xml_path) tuples.
            img_out_dir:  Destination folder for images.
            lbl_out_dir:  Destination folder for label .txt files.
            split_name:   Human-readable name for logging ("train"/"val").

        Returns:
            Total number of annotations written.
        """
        nonlocal skipped_parse_errors
        annotation_count: int = 0

        for img_path, xml_path in pairs:
            try:
                # Parse the VOC XML
                img_w, img_h, objects = parse_voc_xml(xml_path)

                # Build YOLO label lines
                yolo_lines: list[str] = []
                for class_id, _name, xmin, ymin, xmax, ymax in objects:
                    cid, cx, cy, w, h = voc_to_yolo(
                        class_id, xmin, ymin, xmax, ymax, img_w, img_h
                    )
                    yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

                # Write label .txt (even if empty — image may have no potholes)
                label_txt_path = lbl_out_dir / (img_path.stem + ".txt")
                label_txt_path.write_text("\n".join(yolo_lines), encoding="utf-8")

                # Copy image (do not modify original)
                dest_img_path = img_out_dir / img_path.name
                shutil.copy2(str(img_path), str(dest_img_path))

                annotation_count += len(objects)

            except Exception as exc:
                print(f"  ⚠  Skipping {img_path.name}: {exc}")
                skipped_parse_errors += 1

        print(f"  [{split_name}] {len(pairs)} images → {annotation_count} annotations")
        return annotation_count

    train_annotations = _process_pairs(train_pairs, IMAGES_TRAIN, LABELS_TRAIN, "train")
    val_annotations   = _process_pairs(val_pairs,   IMAGES_VAL,   LABELS_VAL,   "val")

    total_annotations = train_annotations + val_annotations

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    print(f"\n{'='*60}")
    print("  Preprocessing Complete — Summary")
    print(f"{'='*60}")
    print(f"  Total images processed  : {len(paired)}")
    print(f"  Total annotations       : {total_annotations}")
    print(f"  Train count             : {len(train_pairs)}")
    print(f"  Val count               : {len(val_pairs)}")
    print(f"  Skipped (parse errors)  : {skipped_parse_errors}")
    print(f"  Class mapping           : {CLASS_MAPPING}")
    print(f"{'='*60}\n")
    print("  Dataset is ready. Next step: python train.py")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        preprocess_dataset()
    except FileNotFoundError as fnf_err:
        print(f"\n[ERROR] File not found:\n  {fnf_err}")
    except ValueError as val_err:
        print(f"\n[ERROR] Value error:\n  {val_err}")
    except Exception as exc:
        print(f"\n[ERROR] Unexpected error:\n  {exc}")
