"""
extract_frames.py
-----------------
Extracts frames from the raw SoccerNet match videos at a fixed rate
(default: 2 frames per second) and saves them as JPG images.

Usage (from the project root):
    python src/extraction/extract_frames.py

Output structure:
    data/extracted_frames/el_clasico_2017-04-23/
        first_half/frame_00000.jpg, frame_00001.jpg, ...
        second_half/frame_00000.jpg, frame_00001.jpg, ...

Notes:
    - CPU only (no GPU used).
    - Original videos in data/raw/ are NEVER modified.
    - Output folders are only created for videos that actually exist.
    - After extraction, a statistics report is written to
      results/metrics/extraction_report.txt
"""

import cv2
import json
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths (relative to this file's location, so the script works
# no matter which directory it is run from)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "el_clasico_2017-04-23"
OUT_DIR = PROJECT_ROOT / "data" / "extracted_frames" / "el_clasico_2017-04-23"
REPORT_PATH = PROJECT_ROOT / "results" / "metrics" / "extraction_report.txt"
REPORT_DIR = REPORT_PATH.parent

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TARGET_FPS = 2          # frames per second we want to keep
JPEG_QUALITY = 95       # good quality for annotation work

# Map each half to its expected video file inside data/raw/
VIDEO_MAP = {
    "first_half": "1_720p.mkv",
    "second_half": "2_720p.mkv",
}


def extract_half(half_name: str, video_path: Path) -> dict:
    """
    Extract frames from one video at TARGET_FPS.

    Returns a stats dict describing what happened (used for the report).
    """
    stats = {
        "half": half_name,
        "video": video_path.name,
        "status": "ok",
        "extracted": 0,
        "source_fps": 0.0,
        "resolution": "",
        "duration_min": 0.0,
        "output_dir": "",
    }

    out_folder = OUT_DIR / half_name
    stats["output_dir"] = str(out_folder.relative_to(PROJECT_ROOT)).replace("\\", "/")

    # Open the video (read-only; we never write to the source file)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        stats["status"] = "unreadable"
        return stats

    try:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if source_fps <= 0 or total_frames <= 0:
            print(f"[ERROR] Invalid video properties in {video_path.name}")
            stats["status"] = "invalid_properties"
            return stats

        # How many source frames to skip to reach TARGET_FPS.
        # e.g. 25 fps source / 2 fps target -> keep every 12th frame
        frame_step = max(1, round(source_fps / TARGET_FPS))

        stats["source_fps"] = source_fps
        stats["resolution"] = f"{width}x{height}"
        stats["duration_min"] = (total_frames / source_fps) / 60.0

        # Make sure the output folder exists (only called for existing videos)
        out_folder.mkdir(parents=True, exist_ok=True)

        print(f"\n--- Extracting: {half_name} ({video_path.name}) ---")
        print(f"    Source: {source_fps:.2f} fps, {width}x{height}, "
              f"{total_frames} frames ({stats['duration_min']:.1f} min)")
        print(f"    Keeping every {frame_step}th frame -> ~{TARGET_FPS} fps "
              f"(~{total_frames // frame_step} frames expected)")

        frame_idx = 0      # index in the source video
        saved_idx = 0      # index of saved output frames
        start_time = time.time()

        while True:
            ok, frame = cap.read()
            if not ok:
                # End of video, or a single unreadable frame near the end.
                if frame_idx >= total_frames - 2:
                    print("    Reached end of video.")
                else:
                    print(f"    [WARN] Stopped early at source frame {frame_idx}")
                    stats["status"] = "stopped_early"
                break

            # Keep only every Nth frame
            if frame_idx % frame_step == 0:
                filename = out_folder / f"frame_{saved_idx:05d}.jpg"
                ok_write = cv2.imwrite(str(filename), frame,
                                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok_write:
                    print(f"    [WARN] Failed to write {filename.name}")
                else:
                    saved_idx += 1

                # Progress display (every 100 saved frames)
                if saved_idx % 100 == 0:
                    elapsed = time.time() - start_time
                    speed = saved_idx / elapsed if elapsed > 0 else 0
                    pct = 100.0 * frame_idx / total_frames
                    print(f"\r    Progress: {saved_idx} frames saved "
                          f"({pct:5.1f}% of video) | {speed:.1f} frames/s",
                          end="", flush=True)

            frame_idx += 1

        elapsed = time.time() - start_time
        print()  # finish the progress line
        stats["extracted"] = saved_idx
        print(f"    Done: {saved_idx} frames extracted in {elapsed:.1f}s "
              f"({saved_idx / elapsed:.1f} frames/s)")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        stats["status"] = "interrupted"
    except Exception as e:
        print(f"\n[ERROR] Unexpected error while extracting {half_name}: {e}")
        stats["status"] = f"error: {e}"
    finally:
        # Always release the video capture resource
        cap.release()

    return stats


def write_report(all_stats: list):
    """Write a plain-text extraction report with real measured values."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("=" * 70)
    lines.append("FRAME EXTRACTION REPORT")
    lines.append("Match: Real Madrid 2 - 3 Barcelona (2017-04-23, La Liga)")
    lines.append("Source: SoccerNet/SoccerNet_raw_HQ, revision videos-720p")
    lines.append("=" * 70)
    lines.append("")

    total_extracted = 0
    total_size = 0
    for s in all_stats:
        lines.append(f"Half:            {s['half']}")
        lines.append(f"Video file:      {s['video']}")
        lines.append(f"Status:          {s['status']}")
        lines.append(f"Duration:        {s['duration_min']:.1f} min")
        lines.append(f"Source FPS:      {s['source_fps']:.2f}")
        lines.append(f"Resolution:      {s['resolution']}")
        lines.append(f"Frames saved:    {s['extracted']}")
        if s["extracted"] > 0 and s["duration_min"] > 0:
            rate = s["extracted"] / (s["duration_min"] * 60.0)
            lines.append(f"Extraction rate: {rate:.2f} frames/sec of footage")
        out_dir = PROJECT_ROOT / s["output_dir"]
        size_mb = sum(f.stat().st_size for f in out_dir.glob("*.jpg")) / 1e6
        lines.append(f"Output size:     {size_mb:.1f} MB")
        lines.append(f"Output dir:      {s['output_dir']}")
        lines.append("-" * 70)
        total_extracted += s["extracted"]
        total_size += size_mb

    lines.append("")
    lines.append(f"Videos processed:  {len(all_stats)}")
    lines.append(f"Total frames:      {total_extracted}")
    lines.append(f"Total output size: {total_size:.1f} MB")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[INFO] Report saved to: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


def main():
    print("=" * 60)
    print("Frame Extraction - El Clasico 2017-04-23")
    print("=" * 60)
    print(f"Raw videos dir : {RAW_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Output dir     : {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Target rate    : {TARGET_FPS} frames per second")

    all_stats = []
    processed_any = False

    for half_name, video_name in VIDEO_MAP.items():
        video_path = RAW_DIR / video_name

        # Only process videos that actually exist
        if not video_path.is_file():
            print(f"\n[SKIP] {half_name}: video not found ({video_name})")
            continue

        stats = extract_half(half_name, video_path)
        all_stats.append(stats)
        if stats["extracted"] > 0:
            processed_any = True

    if all_stats:
        write_report(all_stats)

    total = sum(s["extracted"] for s in all_stats)
    print("\n" + "=" * 60)
    if processed_any:
        print(f"TOTAL FRAMES EXTRACTED: {total}")
    else:
        print("No frames were extracted. Check the errors above.")
    print("=" * 60)

    # Non-zero exit code if nothing was extracted, so other tools can detect it
    sys.exit(0 if processed_any else 1)


if __name__ == "__main__":
    main()
