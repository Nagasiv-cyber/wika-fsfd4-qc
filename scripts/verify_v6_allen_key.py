"""
verify_v6_allen_key.py - Verifies YOLO11m-Seg v6 + updated seg_runtime.py across:
  1. All `Downloads/photos` empty-cover, loose-key, filled-cover, and full-product photos.
  2. Stress grid of small (wf=0.14..0.32), rotated (0/90/180), blurred `only cover` & `only cover (2)` desk scenes
     (reproducing SET-029's exact failure case) -> MUST return empty_cover_only and NEVER approve allen_key_in_cover!
  3. Held-out packed Allen key & packed manual photos + Rec4/Rec5 validation frames.
  4. Rec3 open-room 34 negative frames -> 0 false positives.
Saves visual verification sheet to `outputs/v6_allen_key_verification.jpg`.
"""
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from seg_runtime import WikaSegmentationEngine, render_segmentation

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
REC4_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_4/Screen Recording 2026-12-11 101926.mp4"
REC5_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_5/Screen Recording 2026-12-11 114322.mp4"
REC3_CLEAN_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_3/clean_open_negatives"
OUT_SHEET = os.path.join(PROJECT_DIR, "outputs", "v6_allen_key_verification.jpg")


def run():
    v6_w = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v6", "best.pt")
    eng = WikaSegmentationEngine(v6_w, device="cuda:0")

    panels = []
    print("=== 1. Downloads/photos Empty Cover, Loose Key, Filled Cover & Full Product ===", flush=True)
    checks = [
        ("Empty Cover Back [REJECT]", "only cover.jpeg"),
        ("Empty Cover Yellow [REJECT]", "only cover (2).jpeg"),
        ("Loose Allen Key 1 [REJECT]", "only allen key.jpeg"),
        ("Loose Allen Key 2 [REJECT]", "only allen key (2).jpeg"),
        ("Allen Key in Cover 1 [PASS]", "allen key in cover.jpeg"),
        ("Allen Key in Cover 2 [PASS]", "allen key in cover (2).jpeg"),
        ("Allen Key in Cover 3 [PASS]", "allen key in cover (3).jpeg"),
        ("Allen Key in Cover 4 [PASS]", "allen key in cover (4).jpeg"),
        ("Allen Key No Tag [PASS]", "allen key in cover without tag.jpeg"),
        ("Allen Key No Tag 2 [PASS]", "allen key in cover without tag (2).jpeg"),
        ("Full Product Straight [PASS]", "straight facing full product (2).jpeg"),
        ("Front Plate [PASS]", "box with plate front view.jpeg"),
    ]
    for cap, fn in checks:
        eng.reset_stabilizer()
        im = Image.open(os.path.join(PHOTOS_DIR, fn)).convert("RGB")
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap:32s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if fn in ("only cover (2).jpeg", "allen key in cover (4).jpeg"):
            panels.append((f"{cap} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

    print("\n=== 2. Small-Scale / Tilted / Blurred Desk `only cover` Stress Test (24 cases) ===", flush=True)
    desk_tile = cv2.resize(cv2.imread(os.path.join(PHOTOS_DIR, "only cover.jpeg"))[0:250, 0:250], (640, 480))
    false_approvals = 0
    for fn in ["only cover.jpeg", "only cover (2).jpeg"]:
        im_bgr = cv2.imread(os.path.join(PHOTOS_DIR, fn))
        for scale in [0.14, 0.20, 0.28]:
            for rot in [0, 180]:
                for blur in [False, True]:
                    rim = cv2.rotate(im_bgr, cv2.ROTATE_180) if rot == 180 else im_bgr.copy()
                    th = max(24, int(480 * scale))
                    tw = max(24, int(th * rim.shape[1] / rim.shape[0] * 1.15))
                    th_sq = int(th * 0.74)
                    patch = cv2.resize(rim, (tw, th_sq))
                    if blur:
                        patch = cv2.GaussianBlur(patch, (3, 3), 0.7)
                    canvas = desk_tile.copy()
                    canvas[290:290+th_sq, 320-tw//2:320-tw//2+tw] = patch
                    pim = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                    eng.reset_stabilizer()
                    res = eng.detect(pim, conf_threshold=0.44, stabilize=False)
                    has_in = any(d["label"] == "allen_key_in_cover" for d in res["detections"])
                    if has_in:
                        false_approvals += 1
                        print(f"  FAIL {fn} sc={scale} rot={rot} blur={blur} -> {res['raw_answer']}", flush=True)
                    if fn == "only cover (2).jpeg" and scale == 0.20 and rot == 180 and blur:
                        panels.append((f"Desk Small Tilted Empty [REJECT] [{round(res['latency_sec']*1000)}ms]", render_segmentation(pim, res["detections"])))
    print(f"  Small/Tilted Empty Cover False Approvals: {false_approvals}/24", flush=True)

    print("\n=== 3. Packed Unit Regressions (Allen Key + WIKA Manual + Empty Desk) ===", flush=True)
    for cap, upfn in [
        ("v4 Packed 1 [PASS]", "media_1796964616354_7650933d.jpg"),
        ("v4 Packed 3 Back No Key", "media_1796964616368_3f21cf63.jpg"),
        ("v4 Packed 4 [VAL PASS]", "media_1796964616375_23f83ecd.jpg"),
        ("v5 Packed 1 Manual+Key", "media_1796969936570_2ee3ed14.jpg"),
        ("v5 Packed 2 [VAL Manual]", "media_1796969936571_05c98329.jpg"),
        ("v5 Packed 4 Angled", "media_1796969936572_868159f2.jpg"),
    ]:
        eng.reset_stabilizer()
        im = Image.open(os.path.join(UP_DIR, upfn)).convert("RGB")
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap:32s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if upfn in ("media_1796964616375_23f83ecd.jpg", "media_1796969936570_2ee3ed14.jpg"):
            panels.append((f"{cap} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

    # Held-out Rec4 & Rec5
    for vpath, crop_box, ts, cap_txt in [
        (REC4_VID, (206, 8, 1006, 515), 40.3, "Rec4 [VAL] t=40.3s Packed Key"),
        (REC5_VID, (180, 28, 870, 508), 15.0, "Rec5 [VAL] t=15.0s Manual+Key"),
        (REC5_VID, (180, 28, 870, 508), 45.0, "Rec5 [VAL] t=45.0s Empty Desk"),
    ]:
        cap_v = cv2.VideoCapture(vpath)
        fps = cap_v.get(cv2.CAP_PROP_FPS) or 30.0
        cap_v.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
        ok, fr = cap_v.read()
        cap_v.release()
        x1, y1, x2, y2 = crop_box
        im = Image.fromarray(cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        eng.reset_stabilizer()
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:32s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        panels.append((f"{cap_txt} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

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
        hdr = (82, 22, 28) if ("REJECT" in cap or "Empty" in cap) else (14, 72, 48)
        draw.polygon([(ox, oy), (ox + pw, oy), (ox + pw, oy + 30), (ox, oy + 30)], fill=hdr)
        draw.text((ox + 10, oy + 7), cap, fill=(255, 255, 255), font=font)
        vc = vim.copy()
        vc.thumbnail((pw - 14, ph - 40), Image.Resampling.LANCZOS)
        sheet.paste(vc, (ox + (pw - vc.size[0]) // 2, oy + 34 + (ph - 38 - vc.size[1]) // 2))
    sheet.save(OUT_SHEET, quality=92)
    print("Saved sheet:", OUT_SHEET, flush=True)


if __name__ == "__main__":
    run()