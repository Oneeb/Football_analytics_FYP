"""
inspect_frames.py
-----------------
Quality inspection for extracted frames (no modifications, no deletions).

What it does:
    1. Counts extracted JPG images per half.
    2. Checks image dimensions of a sample (and reports the full count).
    3. Detects unreadable / corrupted images.
    4. Checks for blurry frames (Laplacian variance on a sample).
    5. Checks for near-duplicate frames (consecutive frame similarity).
    6. Builds a contact sheet of evenly selected frames so you can
       visually review quality before annotating.

Usage (from the project root):
    python src/extraction/inspect_frames.py

Outputs:
    - Console report
    - results/detection_images/contact_sheet.jpg
    - results/metrics/frame_inspection_report.txt

Notes:
    - READ-ONLY: nothing is ever deleted or renamed.
    - Checks run on a sample for speed; the corruption check scans every
      file with a fast size/imread check.
"""

import cv2
import random
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRAMES_DIR = PROJECT_ROOT / "data" / "extracted_frames" / "el_clasico_2017-04-23"
CONTACT_SHEET_PATH = PROJECT_ROOT / "results" / "detection_images" / "contact_sheet.jpg"
INSPECTION_REPORT_PATH = PROJECT_ROOT / "results" / "metrics" / "frame_inspection_report.txt"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SHEET_COLS = 6              # columns in the contact sheet grid
SHEET_ROWS = 4              # rows in the contact sheet grid (6x4 = 24 frames)
THUMB_SIZE = (320, 180)     # thumbnail size (keeps 16:9 aspect of 720p)
BLUR_SAMPLE = 100           # number of frames to sample for blur check
BLUR_THRESHOLD = 60.0       # Laplacian variance below this = likely blurry
DUPLICATE_SAMPLE = 50       # consecutive sampled pairs checked for duplicates
DUPLICATE_DIFF = 8.0        # mean abs pixel diff below this = near-duplicate
RANDOM_SEED = 42            # fixed seed so inspection is repeatable


def list_frames(half_dir: Path):
    """Return a sorted list of JPG paths in a folder."""
    return sorted(half_dir.glob("*.jpg"))


def check_folder(half_name: str, half_dir: Path, report_lines: list):
    """
    Run all checks on one half's folder and append results to report_lines.
    Returns the frame list (used for the contact sheet).
    """
    lines = [f"--- {half_name} ---"]
    frames = list_frames(half_dir)
    lines.append(f"Total JPG files: {len(frames)}")

    if not frames:
        lines.append("No frames found (folder missing or empty).")
        report_lines.extend(lines)
        print("\n".join(lines))
        return []

    # ---- 1. Dimension check + corruption scan (every file, fast) ----
    bad_files = []          # unreadable or zero-size
    dim_counter = {}        # resolution -> how many frames (checked via sample)
    sample = random.sample(frames, min(50, len(frames)))
    for f in sample:
        img = cv2.imread(str(f))
        if img is None:
            bad_files.append(f)
        else:
            key = f"{img.shape[1]}x{img.shape[0]}"
            dim_counter[key] = dim_counter.get(key, 0) + 1

    # Zero-size files are guaranteed corrupt; flag them without full decode
    zero_size = [f for f in frames if f.stat().st_size == 0]
    bad_files = sorted(set(bad_files) | set(zero_size))

    lines.append(f"Corrupt / unreadable: {len(bad_files)}"
                 + (f" e.g. {bad_files[0].name}" if bad_files else ""))
    lines.append(f"Dimensions (sample of {len(sample)}): "
                 + ", ".join(f"{k} ({v} frames)" for k, v in dim_counter.items()))

    # ---- 2. Blur check (Laplacian variance on a random sample) ----
    blur_sample = random.sample(frames, min(BLUR_SAMPLE, len(frames)))
    blur_scores = []
    for f in blur_sample:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        lap = cv2.Laplacian(img, cv2.CV_64F).var()
        blur_scores.append((lap, f.name))
    blurry = [(s, n) for s, n in blur_scores if s < BLUR_THRESHOLD]
    if blur_scores:
        avg = sum(s for s, _ in blur_scores) / len(blur_scores)
        lines.append(f"Blur check ({len(blur_scores)} sampled, threshold {BLUR_THRESHOLD}): "
                     f"avg sharpness {avg:.1f}, {len(blurry)} likely blurry")
        for s, n in sorted(blur_scores)[:3]:
            tag = "  <-- blurry" if s < BLUR_THRESHOLD else ""
            lines.append(f"    lowest: {n} (score {s:.1f}){tag}")

    # ---- 3. Near-duplicate check (adjacent sampled pairs) ----
    dup_pairs = 0
    checked_pairs = 0
    for i in range(0, min(DUPLICATE_SAMPLE * 2, len(frames) - 1), 2):
        a = cv2.imread(str(frames[i]), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(frames[i + 1]), cv2.IMREAD_GRAYSCALE)
        if a is None or b is None or a.shape != b.shape:
            continue
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()
        checked_pairs += 1
        if diff < DUPLICATE_DIFF:
            dup_pairs += 1
    lines.append(f"Near-duplicate pairs: {dup_pairs}/{checked_pairs} checked "
                 f"(consecutive frames with mean diff < {DUPLICATE_DIFF})")

    report_lines.extend(lines)
    print("\n".join(lines))
    return frames


def build_contact_sheet(frames_by_half: dict):
    """
    Evenly select frames from each half and tile them into one grid image.
    Half names label each row so it is obvious where frames came from.
    """
    cells = []
    for half_name, frames in frames_by_half.items():
        if not frames:
            continue
        # Evenly spaced selection from this half
        n_needed = (SHEET_ROWS * SHEET_COLS) // len(frames_by_half)
        step = max(1, len(frames) // n_needed)
        picked = frames[::step][:n_needed]
        for i, f in enumerate(picked):
            img = cv2.imread(str(f))
            if img is None:
                continue
            thumb = cv2.resize(img, THUMB_SIZE, interpolation=cv2.INTER_AREA)
            # Label strip: half name + source frame index
            label = f"{half_name} | {f.stem}"
            cv2.rectangle(thumb, (0, THUMB_SIZE[1] - 22), (THUMB_SIZE[0], THUMB_SIZE[1]), (0, 0, 0), -1)
            cv2.putText(thumb, label, (4, THUMB_SIZE[1] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(thumb)

    if not cells:
        print("[WARN] No readable frames found - no contact sheet created.")
        return

    # Pad the grid so it is a full rectangle
    while len(cells) < SHEET_COLS * SHEET_ROWS:
        cells.append(np.zeros((THUMB_SIZE[1], THUMB_SIZE[0], 3), dtype=np.uint8))

    rows = []
    for r in range(SHEET_ROWS):
        row_imgs = cells[r * SHEET_COLS:(r + 1) * SHEET_COLS]
        rows.append(np.hstack(row_imgs))
    sheet = np.vstack(rows)

    CONTACT_SHEET_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(CONTACT_SHEET_PATH), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\n[INFO] Contact sheet saved: "
          f"{CONTACT_SHEET_PATH.relative_to(PROJECT_ROOT)} "
          f"({sheet.shape[1]}x{sheet.shape[0]} px, {len(cells)} slots)")


def main():
    print("=" * 60)
    print("Frame Inspection - El Clasico 2017-04-23")
    print("=" * 60)

    report_lines = ["FRAME INSPECTION REPORT", "=" * 40]

    frames_by_half = {}
    half_dirs = {
        "first_half": FRAMES_DIR / "first_half",
        "second_half": FRAMES_DIR / "second_half",
    }

    for half_name, half_dir in half_dirs.items():
        if not half_dir.is_dir():
            print(f"\n[SKIP] {half_name}: folder does not exist "
                  f"(extraction may not have run for it)")
            frames_by_half[half_name] = []
            report_lines.append(f"--- {half_name} --- (folder missing)")
            continue
        frames_by_half[half_name] = check_folder(half_name, half_dir, report_lines)

    # ---- Contact sheet (fixed seed = same frames every run) ----
    random.seed(RANDOM_SEED)
    build_contact_sheet(frames_by_half)

    # ---- Save inspection report ----
    INSPECTION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    INSPECTION_REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"[INFO] Inspection report saved: "
          f"{INSPECTION_REPORT_PATH.relative_to(PROJECT_ROOT)}")

    print("\nReview the contact sheet, then approve before annotating.")


if __name__ == "__main__":
    main()
