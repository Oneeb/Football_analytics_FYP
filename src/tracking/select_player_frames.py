"""
select_player_frames.py
------------------------
Interactive Tkinter tool for manually selecting frames for PLAYER
TRACKING (Workstream C). One frame at a time, keyboard-driven.

Same workflow as the ball-detection selector (src/selection/select_frames.py),
but each frame is judged by how well the PLAYERS are visible, which tells
you later which frames/sequences are usable for tracking.

Usage (from the project root):
    python src/tracking/select_player_frames.py

Options:
    --stride N     regenerate candidate spacing (default 16). Only used the
                   FIRST time; afterwards candidates.csv is reused so your
                   session can resume.
    --selftest     run automated checks without opening the GUI.

Keyboard shortcuts (also shown inside the app):
    -> / Space     next frame
    <-             previous frame
    1              mark: Players clearly visible / well separated (auto-advances)
    2              mark: Small or distant players (wide shot)   (auto-advances)
    3              mark: Some players partially occluded        (auto-advances)
    4              mark: Heavily occluded / crowded overlaps    (auto-advances)
    5              mark: No players visible (negative)          (auto-advances)
    6              mark: Unusable frame                         (auto-advances)
    s              skip (come back later)
    u              unmark current frame
    e              export selected copies + reports
    q              quit (progress is saved automatically)

Notes:
    - Progress is saved to tracking_state.csv after EVERY action, so you
      can close the app any time and resume later.
    - Selected images are COPIED (originals never move or change).
    - No bounding boxes are created here; player detection/tracking
      happens later in the pipeline.
"""

import sys
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

import cv2
from PIL import Image, ImageTk

# Allow running as a script from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracking_core as core

PREVIEW_W, PREVIEW_H = 960, 540

STATUS_COLORS = {
    "selected": "#1a7f37",
    "skipped": "#9a6700",
    "unreviewed": "#666666",
}


class PlayerSelectorApp(tk.Tk):
    def __init__(self, candidates, state):
        super().__init__()
        self.title("Player Tracking Frame Selector - El Clasico 2017-04-23 (Workstream C)")
        self.resizable(False, False)
        self.candidates = candidates
        self.state = state
        self.index = 0
        self.photo = None  # keep a reference so the image is not garbage-collected

        # Start at the first unreviewed frame (resume support)
        for i, cand in enumerate(candidates):
            if cand["filename"] not in state:
                self.index = i
                break

        self._build_ui()
        self._bind_keys()
        self.show_current()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        header = tk.Frame(self)
        header.pack(fill="x", padx=8, pady=(8, 2))
        self.info_label = tk.Label(header, text="", font=("Consolas", 11), anchor="w")
        self.info_label.pack(fill="x")

        self.canvas = tk.Label(self, bg="#222")
        self.canvas.pack(padx=8, pady=4)

        buttons = tk.Frame(self)
        buttons.pack(pady=2)
        specs = [
            ("<- Prev", lambda: self.step(-1)),
            ("Skip (s)", self.skip),
            ("Unmark (u)", self.unmark),
            ("Next ->", lambda: self.step(1)),
            ("Export (e)", self.export),
        ]
        for text, cmd in specs:
            tk.Button(buttons, text=text, command=cmd, width=12).pack(side="left", padx=3)

        legend = tk.Label(self, justify="left", font=("Consolas", 9), anchor="w", fg="#333")
        legend.pack(padx=8, pady=(2, 0), fill="x")
        legend_text = "\n".join(
            f"  {key}  {desc:<38} -> folder: {folder}"
            for key, (folder, desc) in core.CATEGORIES.items()
        )
        legend.config(text=legend_text
                      + "\n  -> / Space next | <- prev | s skip | u unmark | e export | q quit")

        self.status_label = tk.Label(self, text="", font=("Consolas", 10),
                                     anchor="w", fg="white", bg="#444")
        self.status_label.pack(fill="x", side="bottom")

    def _bind_keys(self):
        self.bind("<Right>", lambda e: self.step(1))
        self.bind("<space>", lambda e: self.step(1))
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("s", lambda e: self.skip())
        self.bind("u", lambda e: self.unmark())
        self.bind("e", lambda e: self.export())
        self.bind("q", lambda e: self.quit())
        self.bind("<Escape>", lambda e: self.quit())
        for key in core.CATEGORIES:
            self.bind(key, lambda e, k=key: self.mark(k))
            self.bind(f"<KP_{key}>", lambda e, k=key: self.mark(k))
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------ actions
    def show_current(self):
        if not self.candidates:
            tk.Label(self, text="No candidate frames found.").pack()
            return
        cand = self.candidates[self.index]
        path = core.PROJECT_ROOT / cand["source_folder"] / cand["filename"]

        img = cv2.imread(str(path))
        if img is None:
            self.info_label.config(text=f"[UNREADABLE] {path}", fg="red")
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(img))
        self.canvas.config(image=self.photo)

        info = self.state.get(cand["filename"])
        category = info["category"] if info and info["status"] == "selected" else "-"
        status = info["status"] if info else "unreviewed"
        self.info_label.config(
            text=(f"{self.index + 1}/{len(self.candidates)}  |  "
                  f"{cand['half']}  |  {cand['filename']}  |  "
                  f"category: {category}  |  status: {status}"),
            fg=STATUS_COLORS.get(status, "black"))

        # Category tally in the status bar (live counts, real data)
        counts = {c: 0 for c in core.CATEGORY_ORDER}
        for i2 in self.state.values():
            if i2["status"] == "selected" and i2["category"]:
                counts[i2["category"]] += 1
        tally = "  ".join(f"{k}:{v}" for k, v in counts.items())
        self.status_label.config(
            text=f"  selected: {sum(counts.values())}/{len(self.candidates)}   {tally}")

    def step(self, delta):
        new_index = self.index + delta
        if 0 <= new_index < len(self.candidates):
            self.index = new_index
            self.show_current()

    def mark(self, key):
        folder, _desc = core.CATEGORIES[key]
        cand = self.candidates[self.index]
        self.state[cand["filename"]] = {
            "half": cand["half"],
            "source_folder": cand["source_folder"],
            "category": folder,
            "status": "selected",
        }
        core.save_state(self.state)   # persist immediately (resume safety)
        self.step(1)                  # auto-advance for fast reviewing

    def skip(self):
        cand = self.candidates[self.index]
        self.state[cand["filename"]] = {
            "half": cand["half"],
            "source_folder": cand["source_folder"],
            "category": "",
            "status": "skipped",
        }
        core.save_state(self.state)
        self.step(1)

    def unmark(self):
        cand = self.candidates[self.index]
        if cand["filename"] in self.state:
            del self.state[cand["filename"]]
            core.save_state(self.state)
        self.show_current()

    def export(self):
        summary = core.export_selections(self.state)
        core.write_manifest(self.state)
        core.write_report(self.state, summary)
        core.build_contact_sheet(self.state)
        msg = (f"Copied {summary['total']} images.\n"
               f"Hash mismatches: {len(summary['mismatches'])}\n"
               f"Originals intact: {summary['originals_intact']}\n\n"
               f"Manifest:  {core.MANIFEST_CSV}\n"
               f"Report:    {core.REPORT_TXT}\n"
               f"Sheet:     {core.CONTACT_SHEET}")
        messagebox.showinfo("Export complete", msg)
        self.show_current()

    def on_close(self):
        core.save_state(self.state)
        self.destroy()


# ---------------------------------------------------------------------------
# Automated self-test (no GUI): verifies copy integrity + originals intact
# ---------------------------------------------------------------------------
def run_selftest():
    """Run the checks in a temporary folder so real selections are never touched."""
    import tempfile
    names = ("OUTPUT_DIR", "MANIFEST_CSV", "REPORT_TXT", "CONTACT_SHEET")
    saved = {n: getattr(core, n) for n in names}
    with tempfile.TemporaryDirectory() as tmp:
        core.OUTPUT_DIR = Path(tmp)
        for n in names[1:]:
            setattr(core, n, core.OUTPUT_DIR / saved[n].name)
        try:
            return _run_selftest_checks()
        finally:
            for n, value in saved.items():
                setattr(core, n, value)


def _run_selftest_checks():
    print("=" * 60)
    print("SELF-TEST (no GUI) - player tracking selection")
    print("=" * 60)

    candidates = core.generate_candidates(stride=16)
    print(f"[1] Candidates generated: {len(candidates)}")
    halves = {c["half"] for c in candidates}
    print(f"    halves covered: {halves}")
    assert len(candidates) >= len(core.CATEGORIES), "too few candidates"
    assert halves == {"first_half", "second_half"}, "not both halves covered"

    before = {h: len(list(f.glob('*.jpg'))) for h, f in core.HALVES.items()}
    print(f"[2] Original frame counts before: {before}")

    # Simulate marking one frame per category from the candidate list
    fake_state = {}
    cats = list(core.CATEGORIES.values())
    for i, (folder, _desc) in enumerate(cats):
        cand = candidates[i * len(candidates) // len(cats)]
        fake_state[cand["filename"]] = {
            "half": cand["half"],
            "source_folder": cand["source_folder"],
            "category": folder,
            "status": "selected",
        }
    print(f"[3] Simulated {len(fake_state)} selections (one per category)")

    summary = core.export_selections(fake_state)
    print(f"[4] Exported: {summary['total']} images, "
          f"mismatches: {len(summary['mismatches'])}")
    print(f"    per-category: {summary['counts']}")

    # Verify every copied file is byte-identical to its original
    all_ok = True
    for filename, info in fake_state.items():
        src = Path(core.PROJECT_ROOT) / info["source_folder"] / filename
        dst = core.OUTPUT_DIR / info["category"] / filename
        if core.sha256_of(src) != core.sha256_of(dst):
            print(f"    [FAIL] copy differs: {filename}")
            all_ok = False
    print(f"[5] Copy integrity (SHA-256): {'PASS' if all_ok else 'FAIL'}")

    # Verify originals untouched (count + no writes to the source folders)
    after = {h: len(list(f.glob('*.jpg'))) for h, f in core.HALVES.items()}
    print(f"[6] Original frame counts after:  {after}")
    intact = before == after
    print(f"[7] Originals intact: {'PASS' if intact else 'FAIL'}")

    manifest = core.write_manifest(fake_state)
    report = core.write_report(fake_state, summary)
    sheet = core.build_contact_sheet(fake_state)
    print(f"[8] Manifest written: {manifest.name}")
    print(f"    Report written:   {report.name}")
    print(f"    Contact sheet:    {sheet.name}")

    print("[9] Temporary export is removed automatically (real selections untouched)")

    ok = all_ok and intact and summary["total"] == len(fake_state)
    print("=" * 60)
    print("SELF-TEST RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    stride = 16
    args = sys.argv[1:]
    if "--selftest" in args:
        sys.exit(run_selftest())
    if "--stride" in args:
        stride = int(args[args.index("--stride") + 1])

    candidates = core.load_or_create_candidates(stride)
    state = core.load_state()
    n_done = sum(1 for c in candidates if c["filename"] in state)
    print(f"Candidates: {len(candidates)} | already reviewed: {n_done} "
          f"| resuming session" if n_done else f"Candidates: {len(candidates)} | new session")
    app = PlayerSelectorApp(candidates, state)
    app.mainloop()


if __name__ == "__main__":
    main()
