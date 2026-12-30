"""Cloud runner: executes train.py inside the Colab kernel (keeps kernel BUSY)."""
import sys

sys.argv = [
    "train.py",
    "--device", "0",
    "--batch", "16",
    "--imgsz", "1280",
    "--epochs", "60",
    "--workers", "2",
]

TRAIN = "/content/Football_FYP/src/training/train.py"
exec(compile(open(TRAIN).read(), TRAIN, "exec"),
     {"__name__": "__main__", "__file__": TRAIN})
