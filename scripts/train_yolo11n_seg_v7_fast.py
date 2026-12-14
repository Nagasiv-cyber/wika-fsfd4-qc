"""
train_yolo11n_seg_v7_fast.py - Trains an ultra-fast YOLO11n-seg (2.87M params) model natively
at imgsz=416 on `/home/adminstrator/datasets/wika_seg_v7` specifically for 512 MB Render / CPU / Mobile
deployment, and exports a PyTorch-free FP32 ONNX (`~11 MB`) + head-safe INT8 ONNX to
`checkpoints/wika_yolo11n_seg_v7/`.
"""
import gc
import json
import os
import shutil
import time

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
DATA_YAML = "/home/adminstrator/datasets/wika_seg_v7/dataset.yaml"
RUNS_DIR = "/home/adminstrator/yolo_runs"
RUN_NAME = "wika_fsfd_seg_v7_nano_416"
RUN_BEST = os.path.join(RUNS_DIR, RUN_NAME, "weights", "best.pt")
PREV_NANO_BEST = os.path.join(RUNS_DIR, "wika_fsfd_seg_v7_nano", "weights", "best.pt")
EXPORT_DIR = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11n_seg_v7")
BASE_PT = os.path.join(RUNS_DIR, "yolo11n-seg.pt")

EPOCHS = int(os.environ.get("WIKA_V7_NANO_EPOCHS", "28"))


def main():
    os.makedirs(EXPORT_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    init_w = PREV_NANO_BEST if os.path.isfile(PREV_NANO_BEST) else (BASE_PT if os.path.isfile(BASE_PT) else "yolo11n-seg.pt")
    print(f"Training YOLO11n-seg v7-fast from {init_w} for {EPOCHS} epochs (imgsz=416, batch=16, cache=True)...", flush=True)
    t0 = time.time()
    model = YOLO(init_w)

    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        patience=14,
        imgsz=416,
        batch=16,
        device=0,
        workers=4,
        cache=True,
        project=RUNS_DIR,
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.0010,
        lrf=0.05,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=1.0,
        degrees=180.0,
        translate=0.12,
        scale=0.50,
        perspective=0.00015,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.38,
        hsv_v=0.35,
        mosaic=0.45,
        mixup=0.05,
        copy_paste=0.0,
        close_mosaic=6,
        overlap_mask=False,
        mask_ratio=2,
        plots=False,
        amp=True,
    )
    train_min = round((time.time() - t0) / 60.0, 2)
    peak_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0

    best_pt_dst = os.path.join(EXPORT_DIR, "best.pt")
    shutil.copy2(RUN_BEST, best_pt_dst)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    best_m = YOLO(best_pt_dst)
    metrics = best_m.val(data=DATA_YAML, imgsz=416, batch=8, device=0, split="val", retina_masks=True, plots=False)

    per_class = {}
    names = best_m.names
    seg_idx = list(metrics.seg.ap_class_index)
    for cid, cname in names.items():
        if cid in seg_idx:
            i = seg_idx.index(cid)
            per_class[cname] = {
                "box_map50": round(float(metrics.box.ap50[i]) * 100, 2),
                "mask_precision": round(float(metrics.seg.p[i]) * 100, 2),
                "mask_recall": round(float(metrics.seg.r[i]) * 100, 2),
                "mask_map50": round(float(metrics.seg.ap50[i]) * 100, 2),
                "mask_map50_95": round(float(metrics.seg.ap[i]) * 100, 2),
            }

    primary_classes = ["flow_detector", "allen_key_in_cover", "empty_cover_only", "loose_allen_key", "manual", "front_plate"]
    primary_map50 = round(sum(per_class[c]["mask_map50"] for c in primary_classes if c in per_class) / len(primary_classes), 2)

    # Export clean FP32 ONNX @ 416px (used on Render 512MB CPU with zero PyTorch dependency!)
    best_cpu = YOLO(best_pt_dst)
    onnx_exported = best_cpu.export(format="onnx", imgsz=416, simplify=False, opset=17)
    onnx_dst = os.path.join(EXPORT_DIR, "best.onnx")
    if os.path.abspath(onnx_exported) != os.path.abspath(onnx_dst):
        shutil.move(onnx_exported, onnx_dst)
    onnx_mb = round(os.path.getsize(onnx_dst) / 1e6, 2)

    # Also produce head-safe INT8 ONNX for optional ultra-low memory / CPU speed testing
    head_nodes = [n.name for n in onnx.load(onnx_dst).graph.node if "/model.23/" in n.name]
    onnx_int8 = os.path.join(EXPORT_DIR, "best_int8.onnx")
    quantize_dynamic(onnx_dst, onnx_int8, weight_type=QuantType.QUInt8, nodes_to_exclude=head_nodes)
    int8_mb = round(os.path.getsize(onnx_int8) / 1e6, 2)

    summary = {
        "model": "YOLO11n-Seg v7-fast ONNX (Render 512MB CPU optimized)",
        "version": "v7-nano",
        "imgsz_onnx": 416,
        "onnx_size_mb": onnx_mb,
        "int8_size_mb": int8_mb,
        "box_map50": round(float(metrics.box.map50) * 100, 2),
        "mask_map50": round(float(metrics.seg.map50) * 100, 2),
        "mask_precision": round(float(metrics.seg.mp) * 100, 2),
        "mask_recall": round(float(metrics.seg.mr) * 100, 2),
        "primary_6class_mask_map50": primary_map50,
        "per_class": per_class,
        "train_minutes": train_min,
        "peak_train_vram_reserved_gb": round(peak_gb, 2),
        "onnx_path": onnx_dst,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(EXPORT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("=== YOLO11n-Seg v7-fast Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()