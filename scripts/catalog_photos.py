import os
import json
from PIL import Image

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
OUT_PATH = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector/data/photo_catalog.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

rows = []
for fname in sorted(os.listdir(PHOTOS_DIR)):
    if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        continue
    fpath = os.path.join(PHOTOS_DIR, fname)
    with Image.open(fpath) as im:
        w, h = im.size
        mode = im.mode
    rows.append({"file": fname, "width": w, "height": h, "mode": mode})

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)

print(f"Cataloged {len(rows)} photos:")
for r in rows:
    print(f"  {r['file']:55s} {r['width']:4d}x{r['height']:<4d} ({r['mode']})")
