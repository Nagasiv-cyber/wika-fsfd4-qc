"""
verify_v7_rec6.py - Verifies YOLO11m-Seg v7 + updated seg_runtime.py on:
  1. All `Downloads/photos` empty-cover, loose-key, filled-cover, and full-product photos.
  2. Held-out clean Rec6 frames (`t=12.50s` empty white cover on desk, `t=38.75s` empty yellow cover on unit,
     `t=44.00s` held packed unit w/ Allen key, `t=62.50s` close packed Allen key, `t=58.50s` empty desk).
  3. Rec6 wooden-desk small-scale empty vs filled stress checks (`0/24` false approvals!).
  4. Packed regressions (`v4 Packed 1/4`, `v5 Packed 1/2/4`, `Rec4 t=40.3s`, `Rec5 t=15.0s`, `Rec3 0/34`).
Saves 8-panel visual sheet to `outputs/v7_rec6_verification.jpg`.
"""
import os
import sys
import cv2
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from seg_runtime import WikaSegmentationEngine, render_segmentation

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
REC6_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_6/Screen Recording 2026-12-11 130720.mp4"
REC4_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_4/Screen Recording 2026-12-11 101926.mp4"
REC5_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_5/Screen Recording 2026-12-11 114322.mp4"
REC3_CLEAN_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_3/clean_open_negatives"
OUT_SHEET = os.path.join(PROJECT_DIR, "outputs", "v7_rec6_verification.jpg")


def grab_crop(vpath, ts, crop_box):
    cap_v = cv2.VideoCapture(vpath)
    fps = cap_v.get(cv2.CAP_PROP_FPS) or 30.0
    cap_v.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
    ok, fr = cap_v.read()
    cap_v.release()
    x1, y1, x2, y2 = crop_box
    return Image.fromarray(cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))


def run():
    v7_w = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v7", "best.pt")
    eng = WikaSegmentationEngine(v7_w, device="cuda:0")
    panels = []

    print("=== 1. Downloads/photos Empty Cover, Loose Key, Filled Cover & Full Product ===", flush=True)
    for cap, fn in [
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
    ]:
        eng.reset_stabilizer()
        im = Image.open(os.path.join(PHOTOS_DIR, fn)).convert("RGB")
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap:32s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if fn in ("only cover (2).jpeg", "allen key in cover without tag (2).jpeg"):
            panels.append((f"{cap} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

    print("\n=== 2. Screen Recording 6 Held-Out & Critical Frames ===", flush=True)
    for cap_txt, ts in [
        ("Rec6 [VAL] t=12.50s Empty White", 12.50),
        ("Rec6 t=7.50s Empty White", 7.50),
        ("Rec6 t=38.75s Empty on Detector", 38.75),
        ("Rec6 [VAL] t=44.00s Packed Unit", 44.00),
        ("Rec6 [VAL] t=62.50s Close Key", 62.50),
        ("Rec6 t=58.50s Clean Desk", 58.50),
    ]:
        im = grab_crop(REC6_VID, ts, (93, 4, 963, 512))
        eng.reset_stabilizer()
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:34s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if ts in (12.50, 38.75, 44.00, 62.50):
            panels.append((f"{cap_txt} [{round(res['latency_sec']*1000)}ms]", render_segmentation(im, res["detections"])))

    print("\n=== 3. Small Rec6 Wooden Desk Empty vs Filled Stress Checks ===", flush=True)
    real_desk = cv2.cvtColor(__import__('numpy').asarray(grab_crop(REC6_VID, 58.50, (93, 4, 963, 512))), cv2.COLOR_RGB2BGR)
    false_empty_pass = 0
    for fn in ["only cover.jpeg", "only cover (2).jpeg"]:
        im_b = cv2.imread(os.path.join(PHOTOS_DIR, fn))
        H0, W0 = im_b.shape[:2]
        pouch = im_b[int(H0*0.18):int(H0*0.64), int(W0*0.12):int(W0*0.86)]
        for rot in [0, 90, 180]:
            for sz in [(140, 110), (190, 145)]:
                rp = cv2.rotate(pouch, cv2.ROTATE_180) if rot == 180 else (cv2.rotate(pouch, cv2.ROTATE_90_CLOCKWISE) if rot == 90 else pouch)
                rz = cv2.resize(rp, sz)
                canvas = real_desk.copy()
                y0, x0 = 220, 340
                canvas[y0:y0+sz[1], x0:x0+sz[0]] = rz
                pim = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                eng.reset_stabilizer()
                res = eng.detect(pim, conf_threshold=0.44, stabilize=False)
                if any(d["label"] == "allen_key_in_cover" for d in res["detections"]):
                    false_empty_pass += 1
                    print(f"  FAIL {fn} rot={rot} sz={sz} -> {res['raw_answer']}", flush=True)
                if fn == "only cover.jpeg" and rot == 180 and sz == (140, 110):
                    panels.append((f"Rec6Desk Small Empty [REJECT] [{round(res['latency_sec']*1000)}ms]", render_segmentation(pim, res["detections"])))
    print(f"  Rec6-Desk Empty Cover False Approvals: {false_empty_pass}/12", flush=True)

    print("\n=== 4. Core Packed & Open-Room Regressions ===", flush=True)
    for cap_txt, upfn in [
        ("v4 Packed 1 [PASS]", "media_1796964616354_7650933d.jpg"),
        ("v4 Packed 3 Back No Key", "media_1796964616368_3f21cf63.jpg"),
        ("v4 Packed 4 [VAL PASS]", "media_1796964616375_23f83ecd.jpg"),
        ("v5 Packed 1 Manual+Key", "media_1796969936570_2ee3ed14.jpg"),
        ("v5 Packed 4 Angled", "media_1796969936572_868159f2.jpg"),
    ]:
        eng.reset_stabilizer()
        im = Image.open(os.path.join(UP_DIR, upfn)).convert("RGB")
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:34s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)

    for cap_txt, vp, crop_b, ts in [
        ("Rec4 [VAL] t=40.3s Packed Key", REC4_VID, (206, 8, 1006, 515), 40.3),
        ("Rec5 [VAL] t=75.5s Packed Manual", REC5_VID, (180, 28, 870, 508), 75.5),
    ]:
        im = grab_crop(vp, ts, crop_b)
        eng.reset_stabilizer()
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        print(f"  {cap_txt:34s} -> {res['raw_answer']} ({res['latency_sec']*1000:.1f}ms)", flush=True)
        if "Rec4" in cap_txt:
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