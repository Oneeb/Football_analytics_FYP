"""
finalize_player_selection.py
-----------------------------
Command-line finalizer for the player-tracking frame selection (Workstream C).

Reads tracking_state.csv (written by select_player_frames.py) and produces:
    - Copies of all selected frames into per-category folders
    - tracking_manifest.csv
    - tracking_report.txt
    - A contact sheet of selected frames

Usage (from the project root):
    python src/tracking/finalize_player_selection.py

Use this after you finish (or pause) selecting in the GUI. It is safe to
run multiple times; copies are simply refreshed. Original frames are
never modified, moved or deleted.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracking_core as core


def main():
    state = core.load_state()
    if not state:
        print("No selection state found. Run the GUI first:")
        print("    python src/tracking/select_player_frames.py")
        sys.exit(1)

    selected = sum(1 for i in state.values() if i["status"] == "selected")
    print(f"Found {len(state)} reviewed frames, {selected} selected. Exporting...")

    summary = core.export_selections(state)
    manifest = core.write_manifest(state)
    report = core.write_report(state, summary)
    sheet = core.build_contact_sheet(state)

    print(f"Copied:            {summary['total']} images")
    print(f"Hash mismatches:   {len(summary['mismatches'])}")
    print(f"Originals intact:  {summary['originals_intact']}")
    print(f"Manifest:          {manifest.relative_to(core.PROJECT_ROOT)}")
    print(f"Report:            {report.relative_to(core.PROJECT_ROOT)}")
    print(f"Contact sheet:     {sheet.relative_to(core.PROJECT_ROOT) if sheet else '(nothing selected)'}")

    print("\nPer-category counts:")
    for cat, n in summary["counts"].items():
        print(f"  {core.CATEGORY_LABELS[cat]:<42} {n}")


if __name__ == "__main__":
    main()
