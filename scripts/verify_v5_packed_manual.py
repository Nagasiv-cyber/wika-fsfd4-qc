"""
verify_v5_packed_manual.py - Verifies YOLO11m-Seg v5 on:
  1. All 7 uploaded packed-manual photos (detecting WIKA Manual inside packing bag behind U-bolt/paddle,
     WITHOUT confusing background `Nature of Expenses` office wall sheets for `manual`!).
  2. Held-out inner-cropped frames from Screen Recording 2026-12-11 114322.mp4 (t=15.0s, 37.5s, 75.5s,
     AND empty grey-wall desk frames t=45.0s, 142.6s -> 0 false `manual`!).
  3. Packed Photo 4 (from v4), Rec4 packed Allen Key & Front Plate, Stage 2 defects, and Rec3 0/34 open-room.
Saves 8-panel visual verification to `outputs/v5_packed_manual_verification.jpg`.
"""
import os
import sys
import cv2
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from seg_runtime import WikaSegmentationEngine, render_segmentation

UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
REC5_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_5/Screen Recording 2026-12-11 114322.mp4"
REC3_CLEAN_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_3/clean_open_negatives"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
OUT_SHEET = os.path.join(PROJECT_DIR, "outputs", "v5_packed_manual_verification.jpg")


def run():
    v5_w = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v5", "best.pt")
    eng = WikaSegmentationEngine(v5_w, device="cuda:0")

    print("=== 7 Uploaded Packed-Manual Photos (v5 @ conf=0.44) ===", flush=True)
    up7 = [
        ("Photo 1 Front Manual+Pouch", "media_1796969936570_2ee3ed14.jpg"),
        ("Photo 2 [VAL] Manual+Wall Poster", "media_1796969936571_05c98329.jpg"),
        ("Photo 3 Side Spine+Wall Poster", "media_1796969936571_3e38ce92.jpg"),
        ("Photo 4 Angled Manual+Pouch", "media_1796969936572_868159f2.jpg"),
        ("Photo 5 Back Contents+Wall", "media_1796969936572_d4320aab.jpg"),
        ("Photo 6 [VAL] Back Contents+Wall", "media_1796969936573_f01e45fc.jpg"),
        ("Photo 7 Close Back Contents", "media_1796969936573_dd99ce96.jpg"),
    ]
    panels = []
    for cap, fn in up7:
        eng.reset_stabilizer()
        im = Image.open(os.path.join(UP_DIR, fn)).convert("RGB")
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap:35s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if fn in ("media_1796969936570_2ee3ed14.jpg", "media_1796969936571_05c98329.jpg", "media_1796969936573_f01e45fc.jpg", "media_1796969936573_dd99ce96.jpg"):
            panels.append((f"{cap} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

    print("\n=== Screen Recording 5 Held-Out Frames ===", flush=True)
    cap_v = cv2.VideoCapture(REC5_VID)
    fps = cap_v.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap_v.get(cv2.CAP_PROP_FRAME_COUNT))
    for cap_txt, ts in [
        ("Rec5 [VAL] t=15.0s Manual+Pouch", 15.0),
        ("Rec5 [VAL] t=37.5s Packed Manual", 37.5),
        ("Rec5 [VAL] t=75.5s Packed Manual", 75.5),
        ("Rec5 [VAL] t=45.0s Empty Desk/Wall", 45.0),
        ("Rec5 [VAL] t=142.6s Empty Desk/Wall", 142.6),
    ]:
        fidx = min(total - 1, max(0, int(round(ts * fps))))
        cap_v.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap_v.read()
        crop = fr[28:508, 180:870].copy()
        im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        eng.reset_stabilizer()
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:35s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if "t=15.0s" in cap_txt or "t=37.5s" in cap_txt or "t=75.5s" in cap_txt or "t=45.0s" in cap_txt:
            panels.append((f"{cap_txt} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))
    cap_v.release()

    print("\n=== Core Regression Checks ===", flush=True)
    for cap_txt, fp in [
        ("Packed Photo 4 [v4 VAL]", os.path.join(UP_DIR, "media_1796964616375_23f83ecd.jpg")),
        ("Empty Cover [REJECT]", os.path.join(PHOTOS_DIR, "only cover.jpeg")),
        ("Loose Allen Key [REJECT]", os.path.join(PHOTOS_DIR, "only allen key.jpeg")),
        ("Front Plate [PASS]", os.path.join(PHOTOS_DIR, "box with plate front view.jpeg")),
    ]:
        eng.reset_stabilizer()
        res = eng.detect(Image.open(fp).convert("RGB"), conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:35s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)

    open_files = sorted(f for f in os.listdir(REC3_CLEAN_DIR) if f.lower().endswith(".jpg"))
    fp_cnt = 0
    for fn in open_files:
        eng.reset_stabilizer()
        res = eng.detect(Image.open(os.path.join(REC3_CLEAN_DIR, fn)).convert("RGB"), conf_threshold=0.44, stabilize=False)
        if res["detections"]:
            fp_cnt += 1
    print(f"  Rec3 Open-Room False Positives: {fp_cnt}/{len(open_files)}", flush=True)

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
        hdr = (82, 22, 28) if "Empty" in cap else (14, 72, 48)
        draw.polygon([(ox, oy), (ox + pw, oy), (ox + pw, oy + 30), (ox, oy + 30)], fill=hdr)
        draw.text((ox + 10, oy + 7), cap, fill=(255, 255, 255), font=font)
        vc = vim.copy()
        vc.thumbnail((pw - 14, ph - 40), Image.Resampling.LANCZOS)
        sheet.paste(vc, (ox + (pw - vc.size[0]) // 2, oy + 34 + (ph - 38 - vc.size[1]) // 2))
    sheet.save(OUT_SHEET, quality=92)
    print("Saved sheet:", OUT_SHEET, flush=True)


if __name__ == "__main__":
    run()
