import time
import requests

BASE = "http://localhost:7860"
PHOTOS = "/mnt/c/Users/Administrator/Downloads/photos"

# Wait for uvicorn server startup
for _ in range(30):
    try:
        r = requests.get(f"{BASE}/api/meta", timeout=3)
        if r.status_code == 200:
            print("Server online:", r.json()["gpu_name"])
            break
    except Exception:
        time.sleep(1)

# Frame 1: Incomplete object placed under camera (box top veiw without plate.jpeg)
with open(f"{PHOTOS}/box top veiw without plate.jpeg", "rb") as f:
    r1 = requests.post(
        f"{BASE}/api/video_frame",
        files={"file": ("frame1.jpg", f, "image/jpeg")},
        data={
            "source_name": "live_camera_sim_step1",
            "model_variant": "finetuned",
            "speed_preset": "turbo",
            "profile_key": "housing_plate_qc",
            "required_parts": "flow_detector_box,rating_plate",
            "auto_log_pass": "true",
        },
        timeout=180,
    )
d1 = r1.json()
print(
    f"Frame 1 (Missing plate): status={d1['qc']['status']} | missing={d1['qc']['missing_parts']} | "
    f"latency={d1['latency_sec']}s ({d1['fps_equiv']} Hz) | logged={d1['logged_pass']}"
)

# Frame 2: Complete object placed under camera (box with plate front view.jpeg)
with open(f"{PHOTOS}/box with plate front view.jpeg", "rb") as f:
    r2 = requests.post(
        f"{BASE}/api/video_frame",
        files={"file": ("frame2.jpg", f, "image/jpeg")},
        data={
            "source_name": "live_camera_sim_step2",
            "model_variant": "finetuned",
            "speed_preset": "turbo",
            "profile_key": "housing_plate_qc",
            "required_parts": "flow_detector_box,rating_plate",
            "auto_log_pass": "true",
        },
        timeout=180,
    )
d2 = r2.json()
print(
    f"Frame 2 (Complete kit) : status={d2['qc']['status']} | boxes={len(d2['detections'])} | "
    f"latency={d2['latency_sec']}s ({d2['fps_equiv']} Hz) | logged={d2['logged_pass']}"
)
