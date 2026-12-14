"""
verify_v7_onnx_cpu.py - Pure PyTorch-free CPU verification + RSS benchmark for YOLO11n-seg ONNX.
"""
import os
import resource
import sys
import time
import cv2
import numpy as np
from PIL import Image

# Simulate PyTorch-free container environment BEFORE importing seg_runtime
sys.modules["torch"] = None
sys.modules["ultralytics"] = None

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from seg_runtime import WikaSegmentationEngine

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
REC6_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_6/Screen Recording 2026-12-11 130720.mp4"
REC4_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_4/Screen Recording 2026-12-11 101926.mp4"
REC5_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_5/Screen Recording 2026-12-11 114322.mp4"
REC3_CLEAN_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_3/clean_open_negatives"


def grab_crop(vpath, ts, crop_box):
    cap_v = cv2.VideoCapture(vpath)
    fps = cap_v.get(cv2.CAP_PROP_FPS) or 30.0
    cap_v.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
    ok, fr = cap_v.read()
    cap_v.release()
    x1, y1, x2, y2 = crop_box
    return Image.fromarray(cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))


def get_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def main():
    rel = sys.argv[1] if len(sys.argv) > 1 else "wika_yolo11s_seg_v7/best.onnx"
    onnx_path = rel if os.path.isabs(rel) else os.path.join(PROJECT_DIR, "checkpoints", rel)
    onnx_name = rel
    t0 = time.perf_counter()
    eng = WikaSegmentationEngine(onnx_path, device="cpu")
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Loaded {onnx_name} (torch-free CPU, OMP={os.environ.get('OMP_NUM_THREADS','default')}) in {load_s}s, RSS={get_rss_mb()} MB", flush=True)

    latencies = []
    print("\n=== 1. Downloads/photos ===", flush=True)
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
        ms = res["latency_sec"] * 1000.0
        latencies.append(ms)
        print(f"  {cap:32s} -> {res['raw_answer']} ({ms:.1f}ms)", flush=True)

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
        ms = res["latency_sec"] * 1000.0
        latencies.append(ms)
        print(f"  {cap_txt:34s} -> {res['raw_answer']} ({ms:.1f}ms)", flush=True)

    print("\n=== 3. Small Rec6 Desk Empty Cover Stress (0/12 target) ===", flush=True)
    real_desk = cv2.cvtColor(np.asarray(grab_crop(REC6_VID, 58.50, (93, 4, 963, 512))), cv2.COLOR_RGB2BGR)
    false_empty_pass = 0
    for fn in ["only cover.jpeg", "only cover (2).jpeg"]:
        im_b = cv2.imread(os.path.join(PHOTOS_DIR, fn))
        H0, W0 = im_b.shape[:2]
        pouch = im_b[int(H0 * 0.18):int(H0 * 0.64), int(W0 * 0.12):int(W0 * 0.86)]
        for rot in [0, 90, 180]:
            for sz in [(140, 110), (190, 145)]:
                rp = cv2.rotate(pouch, cv2.ROTATE_180) if rot == 180 else (cv2.rotate(pouch, cv2.ROTATE_90_CLOCKWISE) if rot == 90 else pouch)
                rz = cv2.resize(rp, sz)
                canvas = real_desk.copy()
                canvas[220:220 + sz[1], 340:340 + sz[0]] = rz
                pim = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                eng.reset_stabilizer()
                res = eng.detect(pim, conf_threshold=0.44, stabilize=False)
                if any(d["label"] == "allen_key_in_cover" for d in res["detections"]):
                    false_empty_pass += 1
                    print(f"  FAIL {fn} rot={rot} sz={sz} -> {res['raw_answer']}", flush=True)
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
        ms = res["latency_sec"] * 1000.0
        latencies.append(ms)
        print(f"  {cap_txt:34s} -> {res['raw_answer']} ({ms:.1f}ms)", flush=True)

    for cap_txt, vp, crop_b, ts in [
        ("Rec4 [VAL] t=40.3s Packed Key", REC4_VID, (206, 8, 1006, 515), 40.3),
        ("Rec5 [VAL] t=75.5s Packed Manual", REC5_VID, (180, 28, 870, 508), 75.5),
    ]:
        im = grab_crop(vp, ts, crop_b)
        eng.reset_stabilizer()
        res = eng.detect(im, conf_threshold=0.44, stabilize=False)
        ms = res["latency_sec"] * 1000.0
        latencies.append(ms)
        print(f"  {cap_txt:34s} -> {res['raw_answer']} ({ms:.1f}ms)", flush=True)

    open_files = sorted(f for f in os.listdir(REC3_CLEAN_DIR) if f.lower().endswith(".jpg"))
    fp_cnt = 0
    for fn in open_files:
        eng.reset_stabilizer()
        res = eng.detect(Image.open(os.path.join(REC3_CLEAN_DIR, fn)).convert("RGB"), conf_threshold=0.44, stabilize=False)
        if res["detections"]:
            fp_cnt += 1
    print(f"  Rec3 Open-Room False Positives: {fp_cnt}/{len(open_files)}", flush=True)
    print(f"\nSUMMARY {onnx_name}: median={np.median(latencies):.1f}ms, mean={np.mean(latencies):.1f}ms, max_rss={get_rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
