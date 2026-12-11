import time
import requests

BASE = "http://localhost:7860"
PHOTOS = "/mnt/c/Users/Administrator/Downloads/photos"

for _ in range(30):
    try:
        r = requests.get(f"{BASE}/api/meta", timeout=3)
        if r.status_code == 200:
            meta = r.json()
            print("Server online:", meta["gpu_name"], "seg_metrics:", meta["seg_metrics"])
            break
    except Exception:
        time.sleep(1)

# First call loads & warms YOLO11m-Seg in VRAM; second call measures live steady-state speed
for run_i in (1, 2):
    with open(f"{PHOTOS}/allen key in cover (3).jpeg", "rb") as f:
        r = requests.post(
            f"{BASE}/api/video_frame",
            files={"file": ("frame.jpg", f, "image/jpeg")},
            data={"model_variant": "yolo_seg", "conf_threshold": "0.42", "auto_log_pass": "false"},
            timeout=60,
        )
    d = r.json()
    found = [(x["label"], x.get("confidence"), len(x.get("norm_polygon", []))) for x in d["detections"]]
    print(f"Run {run_i}: latency={d['latency_sec']*1000:.1f}ms ({d['fps_equiv']} FPS) | detections(label, conf, poly_pts)={found}")
