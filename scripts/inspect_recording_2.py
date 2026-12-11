import os
import math
import zipfile
import cv2
from PIL import Image, ImageDraw, ImageFont

ZIP_PATH = "/mnt/c/Users/Administrator/Videos/Screen Recordings/Screen Recording 2026-12-10 151721.zip"
OUT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_2"
os.makedirs(OUT_DIR, exist_ok=True)

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(OUT_DIR)
    print("Extracted:", zf.namelist())

vids = [f for f in os.listdir(OUT_DIR) if f.lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm"))]
vpath = os.path.join(OUT_DIR, vids[0])

cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
dur = total / fps
print(f"Video: {w}x{h} @ {fps:.2f} FPS, {total} frames, duration={dur:.1f}s")

n_samples = 18
indices = [min(total - 1, int(round(i * (total - 1) / max(1, n_samples - 1)))) for i in range(n_samples)]
sampled = []
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, bgr = cap.read()
    if not ok:
        continue
    ts = idx / fps
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    sampled.append((ts, im))
cap.release()

COLS, ROWS = 2, 3
CW, CH = 900, 520
PER = COLS * ROWS
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
except Exception:
    font = ImageFont.load_default()

for s in range(math.ceil(len(sampled) / PER)):
    chunk = sampled[s * PER : (s + 1) * PER]
    sheet = Image.new("RGB", (COLS * CW, ROWS * CH), (15, 18, 26))
    draw = ImageDraw.Draw(sheet)
    for i, (ts, im) in enumerate(chunk):
        c, r = i % COLS, i // COLS
        ox, oy = c * CW, r * CH
        thumb = im.copy()
        thumb.thumbnail((CW - 12, CH - 38), Image.Resampling.BILINEAR)
        sheet.paste(thumb, (ox + 6, oy + 32))
        draw.text((ox + 10, oy + 6), f"t = {ts:.1f}s", fill=(255, 230, 80), font=font)
    sp = os.path.join(OUT_DIR, f"rec2_sheet_{s+1}.jpg")
    sheet.save(sp, quality=92)
    print("Saved", sp)
