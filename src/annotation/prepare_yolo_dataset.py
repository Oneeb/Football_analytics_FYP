"""
prepare_yolo_dataset.py
-----------------------
Converts a Roboflow export (YOLOv8/YOLO11 format) into the project's
data/yolo_dataset/ structure.

Expected input: the ZIP file downloaded from Roboflow
(Export -> YOLOv8 / YOLO11 -> download zip). The zip contains:
    train/images, train/labels, valid/images, valid/labels,
    test/images, test/labels, and a data.yaml

Usage (from the project root):
    python src/annotation/prepare_yolo_dataset.py <path_to_roboflow.zip>

What it does:
    1. Extracts the zip into data/annotated/roboflow_exports/
    2. COPIES images + labels into data/yolo_dataset/{train,valid,test}/
       (originals in data/selected_frames/ are never touched)
    3. Writes configs/data.yaml with the real class list
    4. Prints verification counts (images vs label files per split)

Restrictions:
    - Only images you manually selected are involved (no synthetic data).
    - No bounding boxes are created or modified here - Roboflow labels
      are copied exactly as you drew them.
"""

import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPORTS_DIR = PROJECT_ROOT / "data" / "annotated" / "roboflow_exports"
YOLO_DIR = PROJECT_ROOT / "data" / "yolo_dataset"
DATA_YAML = PROJECT_ROOT / "configs" / "data.yaml"

SPLITS = ["train", "valid", "test"]


def prepare(zip_path: Path):
    if not zip_path.is_file():
        print(f"[ERROR] Zip not found: {zip_path}")
        sys.exit(1)

    # ---- 1. Extract into the roboflow_exports folder ----
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    extract_dir = EXPORTS_DIR / zip_path.stem
    if extract_dir.exists():
        print(f"[INFO] Removing previous extraction: {extract_dir.name}")
        shutil.rmtree(extract_dir)
    print(f"[1] Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)

    # Roboflow zips sometimes nest everything in a subfolder - find the
    # folder that actually contains train/valid/test
    root = extract_dir
    if not (root / "train").exists():
        for child in root.iterdir():
            if child.is_dir() and (child / "train").exists():
                root = child
                break

    # ---- 2. Copy each split into data/yolo_dataset ----
    print("[2] Copying splits into data/yolo_dataset/ ...")
    summary = {}
    for split in SPLITS:
        src_img = root / split / "images"
        src_lbl = root / split / "labels"
        if not src_img.exists():
            print(f"    [WARN] split '{split}' not found in export, skipping")
            summary[split] = None
            continue

        dst_img = YOLO_DIR / split / "images"
        dst_lbl = YOLO_DIR / split / "labels"
        for d in (dst_img, dst_lbl):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        n_img = n_lbl = 0
        for f in src_img.glob("*"):
            shutil.copy2(f, dst_img / f.name)
            n_img += 1
        for f in src_lbl.glob("*.txt"):
            shutil.copy2(f, dst_lbl / f.name)
            n_lbl += 1
        summary[split] = (n_img, n_lbl)
        print(f"    {split:<6} images: {n_img:<5} labels: {n_lbl}")

    # ---- 3. Write configs/data.yaml from the export's own yaml ----
    print("[3] Writing configs/data.yaml ...")
    names = ["ball"]  # sensible default; overridden below if export has one
    src_yaml = root / "data.yaml"
    if src_yaml.exists():
        for line in src_yaml.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("names:"):
                # Roboflow writes either 'names: [ball]' or a list block
                if "[" in line:
                    names = [n.strip() for n in
                             line.split("[")[1].split("]")[0].split(",")]
                break
    yaml_lines = [
        # relative to configs/data.yaml, so it works on every PC
        "train: ../data/yolo_dataset/train/images",
        "val: ../data/yolo_dataset/valid/images",
        "test: ../data/yolo_dataset/test/images",
        "",
        "names:",
    ]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    DATA_YAML.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"    classes: {names}")
    print(f"    saved:   {DATA_YAML.relative_to(PROJECT_ROOT)}")

    # ---- 4. Verification summary ----
    print("[4] Verification:")
    ok = True
    for split, counts in summary.items():
        if counts is None:
            ok = False
            continue
        n_img, n_lbl = counts
        # negative samples legitimately have no label file, but every
        # label file must have a matching image
        orphan_labels = [f.name for f in (YOLO_DIR / split / "labels").glob("*.txt")
                         if not (YOLO_DIR / split / "images" / (f.stem + ".jpg")).exists()
                         and not (YOLO_DIR / split / "images" / (f.stem + ".png")).exists()]
        if orphan_labels:
            ok = False
            print(f"    [WARN] {split}: {len(orphan_labels)} labels without images "
                  f"(e.g. {orphan_labels[0]})")
        else:
            print(f"    {split:<6} OK ({n_img} images, {n_lbl} label files; "
                  f"images without labels = negatives)")

    print("\nDone. Next step: training (src/training/train.py) - not yet!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        print("Example:")
        print("  python src/annotation/prepare_yolo_dataset.py "
              "\"data/annotated/roboflow_exports/ElClasico.v1.yolov8.zip\"")
        sys.exit(1)
    prepare(Path(sys.argv[1]))
