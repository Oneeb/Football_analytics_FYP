# ============================================================
# Football FYP - Ball Detection Training (paste into ONE cell)
# ============================================================
!pip -q install ultralytics

import zipfile, yaml, pathlib, shutil, glob

root = pathlib.Path('/kaggle/working/dataset')
if root.exists():
    shutil.rmtree(root)

zips = glob.glob('/kaggle/input/*/yolo_dataset_colab.zip')
assert zips, 'dataset zip not found in /kaggle/input'
with zipfile.ZipFile(zips[0]) as z:
    z.extractall(root)

for split in ('train', 'valid', 'test'):
    n_img = len(list((root / split / 'images').glob('*')))
    n_lbl = len(list((root / split / 'labels').glob('*')))
    print(f'{split}: {n_img} images, {n_lbl} labels')
    assert n_img == n_lbl, f'{split} mismatch!'

yaml.safe_dump({
    'path': str(root),
    'train': 'train/images',
    'val': 'valid/images',
    'test': 'test/images',
    'names': {0: 'ball'},
}, open('/kaggle/working/data.yaml', 'w'))
print('data.yaml written')

import torch
assert torch.cuda.is_available(), 'No GPU - enable GPU in notebook settings'
print('GPU:', torch.cuda.get_device_name(0))

from ultralytics import YOLO
model = YOLO('yolov8n.pt')
results = model.train(
    data='/kaggle/working/data.yaml',
    epochs=100,
    imgsz=1280,
    batch=16,
    device=0,
    seed=42,
    patience=20,
    plots=True,
    hsv_h=0.005, hsv_s=0.5, hsv_v=0.4,
    degrees=3.0, translate=0.1, scale=0.5,
    flipud=0.0, fliplr=0.5,
    mosaic=1.0, close_mosaic=10,
    erasing=0.0,
)
run = pathlib.Path(results.save_dir)
print('run dir:', run)

# /kaggle/working contents become the notebook output (downloadable via API)
shutil.copy2(run / 'weights' / 'best.pt', '/kaggle/working/ball_best.pt')
for f in [*run.glob('*.png'), *run.glob('*.svg')]:
    shutil.copy2(f, '/kaggle/working/' + f.name)

print('--- FINAL METRICS ---')
for k, v in results.results_dict.items():
    print(f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}')
print('DONE - ball_best.pt saved to notebook output')
