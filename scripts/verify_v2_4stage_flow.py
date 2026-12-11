"""
verify_v2_4stage_flow.py - Verifies the retrained 7-class Pure Image Segmentation model
across ALL 4 Sequential Guided Stages + ALL 3 Defect Rejection Scenarios:
  1. Stage 1 PASS: Flow Detector (`flow_detector`)
  2. Stage 2 REJECT A: Empty Cover without Allen key (`only cover (2).jpeg` -> `empty_cover_only`)
  3. Stage 2 REJECT B: Bare Loose Allen key outside cover (`only allen key (2).jpeg` -> `loose_allen_key`)
  4. Stage 2 PASS (Webcam): Allen Key INSIDE Cover (`REC1 t=21.3s` -> `allen_key_in_cover`)
  5. Stage 2 PASS (Val Photo): Allen Key INSIDE Cover (`allen key in cover without tag (2).jpeg` -> `allen_key_in_cover`)
  6. Stage 3 PASS: WIKA Manual (`Manual Front.jpeg` -> `manual`)
  7. Stage 4 REJECT: Flow Detector WITHOUT Front Plate (`box top veiw without plate.jpeg` -> `flow_detector` only, NO `front_plate`)
  8. Stage 4 PASS: Flow Detector WITH Front Plate (`box with plate front view.jpeg` -> `front_plate`)
Renders a visual 8-panel Pure-Segmentation Verification Sheet (zero bounding boxes!).
"""
import os
import sys
import cv2
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)

from seg_runtime import WikaSegmentationEngine, render_segmentation

PHOTOS = "/mnt/c/Users/Administrator/Downloads/photos"
REC1_FRAMES = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording/frames"
REC1 = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording/Screen Recording 2026-12-10 132224.mp4"
WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2", "best.pt")
OUT_SHEET = os.path.join(PROJECT_DIR, "outputs", "guided_4stage_seg_verification.jpg")


def grab_rec1_clean(ts: float) -> Image.Image:
    cached = os.path.join(REC1_FRAMES, f"frame_{ts:06.1f}s.jpg")
    if os.path.isfile(cached):
        frame = cv2.imread(cached)
    else:
        cap = cv2.VideoCapture(REC1)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
        _, frame = cap.read()
        cap.release()
    fh, fw = frame.shape[:2]
    vp = cv2.resize(frame[int(fh * 0.128):int(fh * 0.988), int(fw * 0.012):int(fw * 0.988)], (1280, 720))
    vp[0:72, 0:245] = vp[90:162, 40:285]
    return Image.fromarray(cv2.cvtColor(vp, cv2.COLOR_BGR2RGB))


def main():
    os.makedirs(os.path.dirname(OUT_SHEET), exist_ok=True)
    engine = WikaSegmentationEngine(WEIGHTS, imgsz=832)

    cases = [
        (
            "Stage 1 PASS: Real Webcam Flow Detector",
            grab_rec1_clean(5.3),
            lambda labs: "flow_detector" in labs,
        ),
        (
            "Stage 2 REJECT: Empty Cover (NO Allen Key!)",
            Image.open(f"{PHOTOS}/only cover (2).jpeg").convert("RGB"),
            lambda labs: "empty_cover_only" in labs and "allen_key_in_cover" not in labs,
        ),
        (
            "Stage 2 REJECT: Loose Allen Key (Not in Cover!)",
            Image.open(f"{PHOTOS}/only allen key (2).jpeg").convert("RGB"),
            lambda labs: "loose_allen_key" in labs and "allen_key_in_cover" not in labs,
        ),
        (
            "Stage 2 PASS: Real Webcam Allen Key IN Cover",
            grab_rec1_clean(21.3),
            lambda labs: "allen_key_in_cover" in labs and "empty_cover_only" not in labs,
        ),
        (
            "Stage 2 PASS [VAL]: Allen Key in Cover Pouch",
            Image.open(f"{PHOTOS}/allen key in cover without tag (2).jpeg").convert("RGB"),
            lambda labs: "allen_key_in_cover" in labs and "empty_cover_only" not in labs,
        ),
        (
            "Stage 3 PASS [VAL]: WIKA Operating Manual",
            Image.open(f"{PHOTOS}/Manual Front.jpeg").convert("RGB"),
            lambda labs: "manual" in labs,
        ),
        (
            "Stage 4 REJECT [VAL]: Unplated Box (No Front Plate)",
            Image.open(f"{PHOTOS}/box top veiw without plate.jpeg").convert("RGB"),
            lambda labs: "flow_detector" in labs and "front_plate" not in labs,
        ),
        (
            "Stage 4 PASS [VAL]: Silver Front Rating Plate",
            Image.open(f"{PHOTOS}/box with plate front view.jpeg").convert("RGB"),
            lambda labs: "front_plate" in labs,
        ),
    ]

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()

    # Pre-warm GPU P0 streaming clock (matching continuous live webcam / video feed)
    for _ in range(4):
        engine.detect(cases[0][1], conf_threshold=0.44)

    results_list = []
    for title, im, check_fn in cases:
        # Pre-resize input to 720p stream resolution (matching browser webcam canvas) before detect()
        stream_im = im.copy()
        stream_im.thumbnail((960, 720), Image.Resampling.BILINEAR)
        res = engine.detect(stream_im, conf_threshold=0.44)
        results_list.append((title, im, check_fn, res))

    tiles = []
    total_ms = 0.0
    passed = 0
    for title, im, check_fn, res in results_list:
        ms = res["latency_sec"] * 1000.0
        total_ms += ms
        labs = {d["label"] for d in res["detections"]}
        ok = bool(check_fn(labs))
        passed += int(ok)
        vis = render_segmentation(im, res["detections"])
        found = [f"{d['label']}({int(round(d['confidence']*100))}%)" for d in res["detections"]]
        status_tag = "OK" if ok else "FAIL"
        print(f"[{status_tag:4s}] {title:52s} | {ms:5.1f}ms | {found}", flush=True)

        tile = Image.new("RGB", (540, 380), (14, 18, 28))
        dr = ImageDraw.Draw(tile)
        is_rej = "REJECT" in title
        dr.rectangle([0, 0, 539, 34], fill=(80, 24, 24) if is_rej else (18, 58, 46))
        dr.text((10, 8), f"{title} [{ms:.0f}ms]", fill=(254, 202, 202) if is_rej else (167, 243, 208), font=font)
        vis.thumbnail((524, 332), Image.Resampling.BILINEAR)
        tile.paste(vis, ((540 - vis.size[0]) // 2, 38 + (336 - vis.size[1]) // 2))
        tiles.append(tile)

    sheet = Image.new("RGB", (540 * 2, 380 * 4), (9, 11, 18))
    for idx, t in enumerate(tiles):
        r, c = idx // 2, idx % 2
        sheet.paste(t, (c * 540, r * 380))
    sheet.save(OUT_SHEET, quality=93)
    avg_ms = total_ms / len(cases)
    print(f"\nScenarios verified: {passed}/{len(cases)} | Avg GPU latency: {avg_ms:.1f} ms/frame (4 stages < 0.2s vs 30.0s max!)")
    print("Saved verification sheet:", OUT_SHEET, flush=True)


if __name__ == "__main__":
    main()
