"""
verify_webapp_onnx_cpu.py - Verifies PyTorch-free web_app FastAPI endpoints, startup time, and RSS.
"""
import asyncio
import io
import json
import os
import resource
import sys
import time

# Force PyTorch-free CPU container simulation BEFORE importing web_app
sys.modules["torch"] = None
sys.modules["ultralytics"] = None

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from fastapi import UploadFile
import web_app


async def _run_endpoints():
    with open("/mnt/c/Users/Administrator/Downloads/photos/allen key in cover.jpeg", "rb") as f:
        uf1 = UploadFile(file=io.BytesIO(f.read()), filename="test.jpg")
    r1 = await web_app.api_inspect_photo(file=uf1, sample_name=None, conf_threshold=0.44)

    with open("/mnt/c/Users/Administrator/Downloads/photos/only cover (2).jpeg", "rb") as f:
        uf2 = UploadFile(file=io.BytesIO(f.read()), filename="frame.jpg")
    r2 = await web_app.api_segment_frame(
        file=uf2,
        conf_threshold=0.44,
        return_rendered="false",
        frame_seq=1,
        reset_stream="1",
    )
    return r1, r2


def main():
    t0 = time.perf_counter()
    eng = web_app.get_seg_engine()
    load_s = round(time.perf_counter() - t0, 3)

    health = web_app.api_health()
    meta = web_app.api_meta()
    r1, r2 = asyncio.run(_run_endpoints())

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    print(f"Weights: {eng.weights_path}")
    print(f"Load time: {load_s}s | Max RSS: {rss_mb} MB | OMP={os.environ.get('OMP_NUM_THREADS','default')}")
    print("Health:", {k: health[k] for k in ["status", "weights_version", "device", "device_mode", "gpu_name"]})
    print("Meta gpu:", meta.get("gpu_name"), "| num samples:", len(meta.get("samples", [])))
    r1_d = json.loads(r1.body.decode("utf-8")) if hasattr(r1, "body") else r1
    r2_d = json.loads(r2.body.decode("utf-8")) if hasattr(r2, "body") else r2
    print("inspect_photo:", r1_d.get("raw_answer"), "| ms:", round(r1_d.get("latency_sec", 0) * 1000, 1))
    print("segment_frame:", [f"{s['label']}({round(s['confidence']*100)}%)" for s in r2_d.get("detections", [])], "| ms:", round(r2_d.get("latency_sec", 0) * 1000, 1))


if __name__ == "__main__":
    main()
