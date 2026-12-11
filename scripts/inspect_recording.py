import os
import math
import cv2
from PIL import Image, ImageDraw, ImageFont

REC_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording"
OUT_DIR = os.path.join(REC_DIR, "frames")
os.makedirs(OUT_DIR, exist_ok=True)

vids = [f for f in os.listdir(REC_DIR) if f.lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm"))]
print("Found videos:", vids)
vpath = os.path.join(REC_DIR, vids[0])

cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
dur = total / fps
print(f"Video: {w}x{h} @ {fps:.2f} FPS, {total} frames, duration={dur:.1f}s")

# Sample ~18 evenly spaced frames across the entire recording
n_samples = min(18, max(6, int(dur // 3) + 1))
indices = [min(total - 1, int(round(i * (total - 1) / max(1, n_samples - 1)))) for i in range(n_samples)]

sampled = []
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, bgr = cap.read()
    if not ok:
        continue
    ts = idx / fps
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    fname = f"frame_{ts:06.1f}s.jpg"
    im.save(os.path.join(OUT_DIR, fname), quality=92)
    sampled.append((ts, fname, im))
cap.release()

# Build 2x3 high-res contact sheets so every UI label and webcam frame is crystal clear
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
    for i, (ts, fn, im) in enumerate(chunk):
        c, r = i % COLS, i // COLS
        ox, oy = c * CW, r * CH
        thumb = im.copy()
        thumb.thumbnail((CW - 12, CH - 38), Image.Resampling.BILINEAR)
        sheet.paste(thumb, (ox + 6, oy + 32))
        draw.text((ox + 10, oy + 6), f"t = {ts:.1f}s ({fn})", fill=(255, 230, 80), font=font)
    sp = os.path.join(OUT_DIR, f"rec_sheet_{s+1}.jpg")
    sheet.save(sp, quality=92)
    print("Saved", sp)
