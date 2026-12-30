"""
validate_annotations.py
-----------------------
Sanity-checks YOLO annotation label files BEFORE training.

Checks, per split (train / valid / test):
    1. Every non-negative image's label file parses correctly
       (5 values per line: class x_center y_center width height, normalized)
    2. All coordinates are within [0, 1]
    3. No zero/negative box sizes
    4. Class indices are valid (only class 0 = ball for this project)
    5. Reports boxes per image and total boxes (annotation workload stats)
    6. Lists negative samples (images with no label file) - expected,
       not an error

Usage (from the project root):
    python src/annotation/validate_annotations.py

This script is READ-ONLY: it never modifies labels or images.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLO_DIR = PROJECT_ROOT / "data" / "yolo_dataset"
REPORT_PATH = PROJECT_ROOT / "results" / "metrics" / "annotation_validation.txt"
SPLITS = ["train", "valid", "test"]
VALID_CLASSES = {0}  # 0 = ball


def check_label_file(lbl_path: Path):
    """Return (n_boxes, [problems]) for one label file."""
    problems = []
    n_boxes = 0
    try:
        lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()
    except Exception as e:
        return 0, [f"unreadable: {e}"]
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"line {i}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            problems.append(f"line {i}: non-numeric values")
            continue
        if cls not in VALID_CLASSES:
            problems.append(f"line {i}: invalid class {cls}")
        for name, v in (("x_center", xc), ("y_center", yc),
                        ("width", w), ("height", h)):
            if not (0.0 <= v <= 1.0):
                problems.append(f"line {i}: {name}={v} outside [0,1]")
        if w <= 0 or h <= 0:
            problems.append(f"line {i}: zero/negative box size ({w}x{h})")
        n_boxes += 1
    return n_boxes, problems


def main():
    print("=" * 60)
    print("Annotation Validation (read-only)")
    print("=" * 60)

    report_lines = ["ANNOTATION VALIDATION REPORT", "=" * 40]
    total_images = total_boxes = 0
    any_problems = False

    for split in SPLITS:
        img_dir = YOLO_DIR / split / "images"
        lbl_dir = YOLO_DIR / split / "labels"
        if not img_dir.is_dir():
            print(f"\n[SKIP] {split}: not found (run prepare_yolo_dataset.py first)")
            continue

        images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        n_boxes_split = 0
        n_annotated = 0
        problems = []

        for img in images:
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                continue  # negative sample - fine
            n_annotated += 1
            n, probs = check_label_file(lbl)
            n_boxes_split += n
            for p in probs:
                problems.append(f"{img.name}: {p}")

        negatives = len(images) - n_annotated
        total_images += len(images)
        total_boxes += n_boxes_split

        lines = [
            f"--- {split} ---",
            f"images:          {len(images)}",
            f"annotated:       {n_annotated}",
            f"negatives:       {negatives} (no label file - expected)",
            f"bounding boxes:  {n_boxes_split}",
            f"problems:        {len(problems)}",
        ]
        for p in problems[:10]:
            lines.append(f"  [WARN] {p}")
        if problems:
            any_problems = True

        print("\n".join(lines))
        report_lines.extend(lines + [""])

    if total_images == 0:
        sys.exit("\n[ERROR] No dataset images found - nothing was validated "
                 "(existing report left unchanged)")

    summary = [
        "",
        "=" * 40,
        f"TOTAL images: {total_images}",
        f"TOTAL bounding boxes: {total_boxes}",
        f"RESULT: {'ISSUES FOUND - review warnings above' if any_problems else 'ALL CHECKS PASSED'}",
    ]
    print("\n".join(summary))
    report_lines.extend(summary)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\n[INFO] Report saved: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
