"""
render_grid_sheets.py - Renders contact sheets of all 45 photos with a [0..1000] normalized
coordinate grid overlay (every 100 units labeled) so every bounding box can be annotated
and visually verified with high precision.
"""
import json
import math
import os
from PIL import Image, ImageDraw, ImageFont

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
OUT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector/data/grid_sheets"
os.makedirs(OUT_DIR, exist_ok=True)

files = sorted(
    f for f in os.listdir(PHOTOS_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
except Exception:
    font = ImageFont.load_default()
    title_font = font

CELL_W, CELL_H = 480, 600
HEADER_H = 34
COLS, ROWS = 3, 3
PER_SHEET = COLS * ROWS

for sheet_idx in range(math.ceil(len(files) / PER_SHEET)):
    chunk = files[sheet_idx * PER_SHEET : (sheet_idx + 1) * PER_SHEET]
    sheet = Image.new("RGB", (COLS * CELL_W, ROWS * (CELL_H + HEADER_H)), (24, 24, 28))
    sdraw = ImageDraw.Draw(sheet)

    for i, fname in enumerate(chunk):
        global_idx = sheet_idx * PER_SHEET + i
        col = i % COLS
        row = i // COLS
        ox = col * CELL_W
        oy = row * (CELL_H + HEADER_H)

        sdraw.rectangle([ox, oy, ox + CELL_W - 1, oy + HEADER_H], fill=(40, 42, 54))
        sdraw.text((ox + 8, oy + 8), f"#{global_idx:02d}: {fname[:42]}", fill=(255, 255, 120), font=title_font)

        im = Image.open(os.path.join(PHOTOS_DIR, fname)).convert("RGB")
        # Stretch into CELL_W x CELL_H because normalized [0..1000] coordinates are aspect-independent!
        im_resized = im.resize((CELL_W - 40, CELL_H - 36), Image.Resampling.BILINEAR)
        ix0, iy0 = ox + 32, oy + HEADER_H + 24
        iw, ih = CELL_W - 40, CELL_H - 36
        sheet.paste(im_resized, (ix0, iy0))

        # Draw 0..1000 grid lines every 100 units (major) and 50 units (minor)
        for g in range(0, 1001, 50):
            gx = ix0 + int(round(g / 1000.0 * iw))
            gy = iy0 + int(round(g / 1000.0 * ih))
            if g % 100 == 0:
                color = (0, 255, 255) if g % 200 == 0 else (180, 255, 180)
                sdraw.line([(gx, iy0), (gx, iy0 + ih)], fill=color, width=1)
                sdraw.line([(ix0, gy), (ix0 + iw, gy)], fill=color, width=1)
                if g < 1000:
                    sdraw.text((gx - 10, oy + HEADER_H + 5), f"{g//10:02d}", fill=(0, 255, 255), font=font)
                    sdraw.text((ox + 3, gy - 7), f"{g//10:02d}", fill=(0, 255, 255), font=font)
            else:
                # Subtle dashed ticks
                for d in range(0, ih, 16):
                    sdraw.point((gx, iy0 + d), fill=(255, 255, 255))
                for d in range(0, iw, 16):
                    sdraw.point((ix0 + d, gy), fill=(255, 255, 255))

        sdraw.rectangle([ix0, iy0, ix0 + iw, iy0 + ih], outline=(200, 200, 200), width=1)

    out_p = os.path.join(OUT_DIR, f"sheet_{sheet_idx+1}.jpg")
    sheet.save(out_p, quality=92)
    print("Saved", out_p)
