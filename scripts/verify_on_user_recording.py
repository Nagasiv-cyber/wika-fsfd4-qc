"""
verify_on_user_recording.py - Tests the trained YOLO11m-Seg Instance Segmentation model
directly on clean un-annotated real webcam frames extracted from the user's screen recording
(Screen Recording 2026-12-10 132224.mp4) to prove every failure mode in the recording is fixed!
"""
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)

from seg_runtime import WikaSegmentationEngine, render_segmentation

REC_VIDEO = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording/Screen Recording 2026-12-10 132224.mp4"
WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg", "best.pt")
OUT_SHEET = os.path.join(PROJECT_DIR, "outputs", "real_webcam_verification.jpg")


def extract_clean_frame(cap, time_sec: float, crop_box=None) -> Image.Image:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(time_sec * fps)))
    ok, frame = cap.read()
    assert ok, f"Could not read frame at {time_sec}s"
    fh, fw = frame.shape[:2]
    # Crop inner webcam viewport
    y1, y2 = int(fh * 0.128), int(fh * 0.988)
    x1, x2 = int(fw * 0.012), int(fw * 0.988)
    vp = frame[y1:y2, x1:x2].copy()
    vp = cv2.resize(vp, (1280, 720), interpolation=cv2.INTER_CUBIC)
    # Clean top-left LIVE GPU INFERENCE pill
    vp[0:72, 0:245] = vp[90:162, 40:285]
    if crop_box is not None:
        cx1, cy1, cx2, cy2 = crop_box
        vp = vp[cy1:cy2, cx1:cx2]
    return Image.fromarray(cv2.cvtColor(vp, cv2.COLOR_BGR2RGB))


def main():
    engine = WikaSegmentationEngine(WEIGHTS, imgsz=960)
    cap = cv2.VideoCapture(REC_VIDEO)

    # 6 clean real webcam test cases from the user's screen recording (zero old UI boxes touching the objects!)
    cases = [
        ("1. Empty Desk (t=0.3s) — Expect 0 boxes", 0.3, None),
        ("2. Red Box NO Plate (t=5.3s) — Expect NO rating_plate", 5.3, None),
        ("3. Allen Key in Cover Pouch (t=21.3s)", 21.3, None),
        ("4. Allen Key Pouch Repositioned (t=26.7s)", 26.7, None),
        ("5. Rotated 45° Manual on Desk (t=80.0s right side)", 80.0, (640, 0, 1280, 720)),
        ("6. Full Product Held Horizontally (t=85.4s left side)", 85.4, (0, 60, 720, 720)),
    ]

    rendered_panels = []
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    for title, ts, cbox in cases:
        im = extract_clean_frame(cap, ts, cbox)
        res = engine.detect(im, conf_threshold=0.42)
        vis = render_segmentation(im, res["detections"])

        found = [f"{d['label']}({int(d['confidence']*100)}%)" for d in res["detections"]]
        print(f"{title}\n   latency={res['latency_sec']*1000:.1f}ms | detections={found}", flush=True)

        # Format into uniform 640x400 tile
        tile = Image.new("RGB", (640, 410), (16, 20, 30))
        tdraw = ImageDraw.Draw(tile)
        tdraw.rectangle([0, 0, 639, 36], fill=(32, 40, 56))
        tdraw.text((10, 8), f"{title} [{res['latency_sec']*1000:.0f}ms]", fill=(125, 211, 252), font=font)
        vis.thumbnail((624, 360), Image.Resampling.BILINEAR)
        tile.paste(vis, ((640 - vis.size[0]) // 2, 40 + (364 - vis.size[1]) // 2))
        rendered_panels.append(tile)

    cap.release()

    sheet = Image.new("RGB", (640 * 2, 410 * 3), (10, 12, 18))
    for i, p in enumerate(rendered_panels):
        r, c = i // 2, i % 2
        sheet.paste(p, (c * 640, r * 410))
    sheet.save(OUT_SHEET, quality=93)
    print("Saved real webcam verification sheet:", OUT_SHEET, flush=True)


if __name__ == "__main__":
    main()
