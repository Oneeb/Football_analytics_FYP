"""Diagnostic only - tests whether a non-internet kernel starts on this account."""
import torch
print('cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
try:
    import ultralytics
    print('ultralytics preinstalled:', ultralytics.__version__)
except ImportError as e:
    print('ultralytics NOT preinstalled:', e)
print('DIAG OK')
