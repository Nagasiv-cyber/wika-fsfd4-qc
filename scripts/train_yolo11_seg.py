"""
train_yolo11_seg.py - Trains YOLO11m-seg real-time instance segmentation model
on the SAM 2 pixel-segmented + overhead webcam WIKA FSFD dataset (RTX 3050 6GB).
"""
import json
import os
import shutil
from ultralytics import YOLO

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
DATA_YAML = "/home/adminstrator/datasets/wika_seg/dataset.yaml"
RUNS_DIR = "/home/adminstrator/yolo_runs"
EXPORT_DIR = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg")


def main():
    os.makedirs(EXPORT_DIR, exist_ok=True)
    model = YOLO("yolo11m-seg.pt")

    results = model.train(
        data=DATA_YAML,
        epochs=55,
        patience=20,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        project=RUNS_DIR,
        name="wika_fsfd_seg",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.05,
        cos_lr=True,
        degrees=180.0,
        translate=0.15,
        scale=0.55,
        perspective=0.0003,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        mosaic=0.85,
        mixup=0.15,
        copy_paste=0.25,
        close_mosaic=15,
        overlap_mask=False,
        mask_ratio=2,
        plots=True,
    )

    best_src = os.path.join(RUNS_DIR, "wika_fsfd_seg", "weights", "best.pt")
    best_dst = os.path.join(EXPORT_DIR, "best.pt")
    shutil.copy2(best_src, best_dst)

    # Run validation metrics on best checkpoint
    best_model = YOLO(best_dst)
    metrics = best_model.val(data=DATA_YAML, imgsz=640, device=0, split="val")

    summary = {
        "box_map50": round(float(metrics.box.map50) * 100, 2),
        "box_map50_95": round(float(metrics.box.map) * 100, 2),
        "box_precision": round(float(metrics.box.mp) * 100, 2),
        "box_recall": round(float(metrics.box.mr) * 100, 2),
        "mask_map50": round(float(metrics.seg.map50) * 100, 2),
        "mask_map50_95": round(float(metrics.seg.map) * 100, 2),
        "mask_precision": round(float(metrics.seg.mp) * 100, 2),
        "mask_recall": round(float(metrics.seg.mr) * 100, 2),
        "weights_path": best_dst,
    }
    with open(os.path.join(EXPORT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== YOLO11m-Seg Validation Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
