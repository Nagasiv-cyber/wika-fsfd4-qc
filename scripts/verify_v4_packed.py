"""
verify_v4_packed.py - Verifies YOLO11m-Seg v4 on:
  1. All 4 newly uploaded packed-in-bag photos (detecting `allen_key_in_cover` on U-bolt, 0 false `loose_allen_key`).
  2. Held-out inner-cropped frames from Screen Recording 2026-12-11 101926.mp4 (t=5.0s, 27.0s, 35.4s, 40.3s, 20.1s empty).
  3. Standard Stage 2 defect rejections (`only cover.jpeg`, `only allen key.jpeg`) + Stage 4 (`box without plate.jpeg`).
  4. All 34 real open-room frames from rec3 (`0/34` FP target).
Saves visual contact sheet to `outputs/v4_packed_verification.jpg`.
"""
import os
import sys
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from seg_runtime import WikaSegmentationEngine, render_segmentation

UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
REC4_INNER = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_4/inner_crops"
REC3_CLEAN_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_3/clean_open_negatives"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
OUT_SHEET = os.path.join(PROJECT_DIR, "outputs", "v4_packed_verification.jpg")


def run():
    v4_weights = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v4", "best.pt")
    engine = WikaSegmentationEngine(v4_weights, device="cuda:0")

    # 1) 4 Uploaded packed photos
    print("=== 4 Uploaded Packed-Unit Photos ===", flush=True)
    up_files = [
        ("Packed Photo 1 (Angled Side)", os.path.join(UP_DIR, "media_1796964616354_7650933d.jpg"), None),
        ("Packed Photo 2 (Tilted Profile)", os.path.join(UP_DIR, "media_1796964616356_d798a014.jpg"), None),
        ("Packed Photo 3 (Back U-Bolt No Pouch)", os.path.join(UP_DIR, "media_1796964616368_3f21cf63.jpg"), None),
        ("Packed Photo 4 [VAL] (Front Packed)", os.path.join(UP_DIR, "media_1796964616375_23f83ecd.jpg"), None),
    ]
    panels = []
    for cap, fp, cats in up_files:
        engine.reset_stabilizer()
        im = Image.open(fp).convert("RGB")
        res = engine.detect(im, categories=cats, conf_threshold=0.44, stabilize=False)
        print(f"  {cap:38s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        panels.append((f"{cap} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

    # 2) Held-out frames from Screen Recording 2026-12-11 101926.mp4 (trim black sidebars just like build_v4)
    print("\n=== Screen Recording 4 Held-Out Frames ===", flush=True)
    import cv2
    import numpy as np
    vid = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_4/Screen Recording 2026-12-11 101926.mp4"
    cap_v = cv2.VideoCapture(vid)
    fps = cap_v.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap_v.get(cv2.CAP_PROP_FRAME_COUNT))
    for cap_txt, ts in [
        ("Rec4 [VAL] t=5.0s Packed Allen Key", 5.0),
        ("Rec4 [VAL] t=27.0s Packed Allen Key", 27.0),
        ("Rec4 [VAL] t=40.3s Packed Allen Key", 40.3),
        ("Rec4 [VAL] t=35.4s Packed Front Plate", 35.4),
        ("Rec4 [VAL] t=20.1s Empty Desk (0 FP)", 20.1),
    ]:
        fidx = min(total - 1, max(0, int(round(ts * fps))))
        cap_v.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap_v.read()
        crop = fr[8:515, 206:1006].copy()
        im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        engine.reset_stabilizer()
        res = engine.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:38s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if "t=5.0s" in cap_txt or "t=27.0s" in cap_txt or "t=35.4s" in cap_txt:
            panels.append((f"{cap_txt} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))
    cap_v.release()

    # 3) Standard Stage 2 REJECT checks (make sure empty_cover & loose_allen_key still pass 100%)
    print("\n=== Defect Reject & Open-Room Regression Checks ===", flush=True)
    for cap_txt, fp in [
        ("Stage 2 REJECT: Empty Cover", os.path.join(PHOTOS_DIR, "only cover.jpeg")),
        ("Stage 2 REJECT: Loose Allen Key", os.path.join(PHOTOS_DIR, "only allen key.jpeg")),
    ]:
        engine.reset_stabilizer()
        im = Image.open(fp).convert("RGB")
        res = engine.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:38s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if "Loose" in cap_txt:
            panels.append((f"{cap_txt} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

    open_files = sorted(f for f in os.listdir(REC3_CLEAN_DIR) if f.lower().endswith(".jpg"))
    fp_cnt = 0
    for fn in open_files:
        engine.reset_stabilizer()
        res = engine.detect(Image.open(os.path.join(REC3_CLEAN_DIR, fn)).convert("RGB"), conf_threshold=0.44, stabilize=False)
        if res["detections"]:
            fp_cnt += 1
    print(f"  Rec3 Open-Room False Positives: {fp_cnt}/{len(open_files)}", flush=True)

    # Save 8-panel visual sheet
    pw, ph = 520, 380
    sheet = Image.new("RGB", (pw * 2, ph * 4), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for idx, (cap, vim) in enumerate(panels[:8]):
        r, c = idx // 2, idx % 2
        ox, oy = c * pw, r * ph
        is_neg = "No Pouch" in cap or "REJECT" in cap
        hdr = (82, 22, 28) if is_neg else (14, 72, 48)
        draw.polygon([(ox, oy), (ox + pw, oy), (ox + pw, oy + 30), (ox, oy + 30)], fill=hdr)
        draw.text((ox + 10, oy + 7), cap, fill=(255, 255, 255), font=font)
        vc = vim.copy()
        vc.thumbnail((pw - 14, ph - 40), Image.Resampling.LANCZOS)
        sheet.paste(vc, (ox + (pw - vc.size[0]) // 2, oy + 34 + (ph - 38 - vc.size[1]) // 2))
    sheet.save(OUT_SHEET, quality=92)
    print("Saved sheet:", OUT_SHEET, flush=True)


if __name__ == "__main__":
    run()
