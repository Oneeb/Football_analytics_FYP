"""
tracking_core.py
-----------------
Shared logic for the player-tracking frame selection (Workstream C).

This module contains everything that does NOT need a GUI, so both the
interactive tool (select_player_frames.py) and the command-line finalizer
(finalize_player_selection.py) use exactly the same rules.

Responsibilities:
    - Candidate list generation (diverse subset of the extracted frames)
    - Selection state persistence (resume at any time)
    - Exporting (COPYING, never moving) selected frames
    - Manifest CSV, report TXT, and contact sheet generation

Constraints enforced here:
    - Original extracted frames are NEVER modified, moved or deleted.
    - No bounding boxes are created. No players are labeled or tracked here.
"""

import csv
import hashlib
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Project paths (relative to the project root, derived from this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRAMES_ROOT = PROJECT_ROOT / "data" / "extracted_frames" / "el_clasico_2017-04-23"
OUTPUT_DIR = PROJECT_ROOT / "data" / "selected_frames" / "player_tracking"

HALVES = {
    "first_half": FRAMES_ROOT / "first_half",
    "second_half": FRAMES_ROOT / "second_half",
}

# Manifest / state / candidates live inside the output folder so that
# everything about the selection is in one place.
CANDIDATES_CSV = OUTPUT_DIR / "candidates.csv"
STATE_CSV = OUTPUT_DIR / "tracking_state.csv"
MANIFEST_CSV = OUTPUT_DIR / "tracking_manifest.csv"
REPORT_TXT = OUTPUT_DIR / "tracking_report.txt"
CONTACT_SHEET = PROJECT_ROOT / "results" / "tracking_images" / "selected_player_frames_sheet.jpg"

# ---------------------------------------------------------------------------
# Categories (keyboard key -> folder name, human description)
#
# For PLAYER TRACKING the question per frame is: how well are the players
# visible, so we know which frames are useful for building / evaluating
# tracking sequences?
# ---------------------------------------------------------------------------
CATEGORIES = {
    "1": ("players_clear", "Players clearly visible / well separated"),
    "2": ("players_small_distant", "Small or distant players (wide shot)"),
    "3": ("players_partially_occluded", "Some players partially occluded"),
    "4": ("players_heavily_occluded", "Heavily occluded / crowded overlaps"),
    "5": ("no_players_negative", "No players visible (negative sample)"),
    "6": ("unusable", "Unusable frame"),
}
CATEGORY_ORDER = ["players_clear", "players_small_distant",
                  "players_partially_occluded", "players_heavily_occluded",
                  "no_players_negative", "unusable"]
CATEGORY_LABELS = {folder: desc for folder, desc in CATEGORIES.values()}


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------
def generate_candidates(stride: int = 16):
    """
    Build a diverse candidate list without loading every image.

    Same strategy as the ball-detection selection (fixed seed -> identical
    candidates on every machine): one frame roughly every `stride` frames,
    with deterministic jitter so consecutive candidates are not perfectly
    regular. This keeps variety in camera angle / zoom while covering the
    whole match.

    Returns a list of dicts: {filename, half, source_folder}
    """
    rng = random.Random(42)
    candidates = []
    seen = set()

    for half, folder in HALVES.items():
        if not folder.is_dir():
            continue
        frames = sorted(folder.glob("*.jpg"))
        n = len(frames)
        for base in range(0, n, stride):
            jitter = rng.randint(0, stride - 1)
            idx = min(base + jitter, n - 1)
            f = frames[idx]
            if f.name in seen:
                idx = min(base, n - 1)
                f = frames[idx]
                if f.name in seen:
                    continue
            seen.add(f.name)
            candidates.append({
                "filename": f.name,
                "half": half,
                "source_folder": str(folder.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            })

    return candidates


def load_or_create_candidates(stride: int = 16):
    """
    Load candidates.csv if it exists (so a previous session resumes with
    the SAME candidates), otherwise generate and save it.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if CANDIDATES_CSV.exists():
        candidates = []
        with open(CANDIDATES_CSV, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                candidates.append({
                    "filename": row["filename"],
                    "half": row["half"],
                    "source_folder": row["source_folder"],
                })
        return candidates
    candidates = generate_candidates(stride)
    with open(CANDIDATES_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["filename", "half", "source_folder"])
        writer.writeheader()
        writer.writerows(candidates)
    return candidates


# ---------------------------------------------------------------------------
# Selection state (resume support)
# ---------------------------------------------------------------------------
def load_state():
    """
    Read tracking_state.csv -> dict keyed by filename:
        {filename: {"half":..., "source_folder":..., "category":..., "status":...}}
    Missing file = fresh session.
    """
    state = {}
    if not STATE_CSV.exists():
        return state
    with open(STATE_CSV, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            state[row["filename"]] = {
                "half": row["half"],
                "source_folder": row["source_folder"],
                "category": row["category"],
                "status": row["selection_status"],
            }
    return state


def save_state(state):
    """Write the full selection state to CSV (called after every action)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "half", "source_folder", "category", "selection_status"]
    with open(STATE_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for filename, info in state.items():
            writer.writerow({
                "filename": filename,
                "half": info["half"],
                "source_folder": info["source_folder"],
                "category": info["category"],
                "selection_status": info["status"],
            })


# ---------------------------------------------------------------------------
# Export / verification
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    """SHA-256 hash of a file (used to verify copies match originals)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_selections(state, verify=True):
    """
    COPY every 'selected' frame into its category subfolder.
    Originals are never touched. Returns a summary dict.
    If verify=True, every copy is hash-compared against its original.
    """
    counts = {c: 0 for c in CATEGORY_ORDER}
    mismatches = []

    # Remember originals BEFORE copying, for the no-modification check
    original_counts = {half: len(list(folder.glob("*.jpg")))
                       for half, folder in HALVES.items()}

    for filename, info in state.items():
        if info["status"] != "selected" or not info["category"]:
            continue
        src = PROJECT_ROOT / info["source_folder"] / filename
        if not src.is_file():
            mismatches.append(f"missing source: {src}")
            continue
        dest_dir = OUTPUT_DIR / info["category"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename
        shutil.copy2(src, dest)  # copy2 preserves timestamps; source untouched
        if verify:
            if sha256_of(src) != sha256_of(dest):
                mismatches.append(f"hash mismatch: {filename}")
        counts[info["category"]] += 1

    after_counts = {half: len(list(folder.glob("*.jpg")))
                    for half, folder in HALVES.items()}

    return {
        "counts": counts,
        "total": sum(counts.values()),
        "mismatches": mismatches,
        "original_counts_before": original_counts,
        "original_counts_after": after_counts,
        "originals_intact": original_counts == after_counts,
    }


def write_manifest(state):
    """
    Write tracking_manifest.csv with one row per reviewed candidate:
    filename, source_folder, category, selection_status.
    """
    rows = []
    for filename, info in state.items():
        rows.append({
            "filename": filename,
            "source_folder": info["source_folder"],
            "category": info["category"] or "",
            "selection_status": info["status"],
        })
    rows.sort(key=lambda r: (r["source_folder"], r["filename"]))
    fieldnames = ["filename", "source_folder", "category", "selection_status"]
    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return MANIFEST_CSV


def write_report(state, export_summary=None):
    """Write tracking_report.txt with real counts (never fabricated)."""
    counts = {c: 0 for c in CATEGORY_ORDER}
    status_counts = {"selected": 0, "skipped": 0, "unreviewed": 0}
    half_counts = {half: 0 for half in HALVES}

    for info in state.values():
        status_counts[info["status"]] = status_counts.get(info["status"], 0) + 1
        if info["status"] == "selected" and info["category"]:
            counts[info["category"]] += 1
            half_counts[info["half"]] += 1

    lines = []
    lines.append("=" * 60)
    lines.append("PLAYER TRACKING FRAME SELECTION REPORT")
    lines.append("Match: Real Madrid 2 - 3 Barcelona (2017-04-23)")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Frames reviewed:  {status_counts['selected'] + status_counts['skipped']}")
    lines.append(f"Selected total:   {status_counts['selected']}")
    lines.append(f"Skipped:          {status_counts['skipped']}")
    lines.append(f"Unreviewed:       {status_counts['unreviewed']}")
    lines.append("")
    lines.append("Selected frames per category:")
    for cat in CATEGORY_ORDER:
        lines.append(f"  {CATEGORY_LABELS[cat]:<42} {counts[cat]}")
    lines.append("")
    lines.append("Selected frames per half:")
    for half, n in half_counts.items():
        lines.append(f"  {half:<42} {n}")
    lines.append("")

    if export_summary:
        lines.append("Export verification:")
        lines.append(f"  Files copied:        {export_summary['total']}")
        lines.append(f"  Hash mismatches:     {len(export_summary['mismatches'])}")
        lines.append(f"  Originals intact:    {export_summary['originals_intact']} "
                     f"(first_half {export_summary['original_counts_after']['first_half']}, "
                     f"second_half {export_summary['original_counts_after']['second_half']})")
        for m in export_summary["mismatches"][:10]:
            lines.append(f"  [WARN] {m}")
    lines.append("")

    REPORT_TXT.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_TXT


def build_contact_sheet(state, max_frames=60):
    """
    Contact sheet of SELECTED frames for quick visual review.
    Evenly samples from the selection if there are more than max_frames.
    Returns the output path, or None if nothing was selected.
    """
    selected = [(fn, info) for fn, info in state.items()
                if info["status"] == "selected" and info["category"]]
    if not selected:
        return None

    selected.sort(key=lambda x: (x[1]["half"], x[0]))
    if len(selected) > max_frames:
        step = len(selected) / max_frames
        selected = [selected[int(i * step)] for i in range(max_frames)]

    cols, rows = 6, max(1, (len(selected) + 5) // 6)
    thumb_w, thumb_h = 320, 180
    cells = []
    for fn, info in selected:
        src = PROJECT_ROOT / info["source_folder"] / fn
        img = cv2.imread(str(src))
        if img is None:
            continue
        thumb = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        label = f"{info['category'][:14]} | {fn}"
        cv2.rectangle(thumb, (0, thumb_h - 20), (thumb_w, thumb_h), (0, 0, 0), -1)
        cv2.putText(thumb, label, (4, thumb_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(thumb)
    while len(cells) < cols * rows:
        cells.append(np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8))

    sheet_rows = [np.hstack(cells[r * cols:(r + 1) * cols]) for r in range(rows)]
    sheet = np.vstack(sheet_rows)
    CONTACT_SHEET.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(CONTACT_SHEET), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return CONTACT_SHEET
