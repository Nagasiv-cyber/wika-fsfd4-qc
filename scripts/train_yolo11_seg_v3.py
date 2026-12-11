"""
train_yolo11_seg_v3.py - Fine-tunes YOLO11m-Seg v3 on /home/adminstrator/datasets/wika_seg_v3
for smooth, regular contours, >90% Mask Precision, and zero open-room/hand/desk false positives.

VRAM budget (< 4.5 GB on 6 GB RTX 3050 Laptop GPU):
  imgsz=640, batch=4, mask_ratio=2, overlap_mask=False, plots=False, amp=True (~3.5 GB peak).

Saves final `best.pt` & `metrics.json` to:
  - checkpoints/wika_yolo11m_seg_v3/
  - checkpoints/wika_yolo11m_seg_v2/ (mirrored so any v2 fallback path automatically gets v3!)
"""
import gc
import json
import os
import shutil
import time

import torch
from ultralytics import YOLO

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
DATA_YAML = "/home/adminstrator/datasets/wika_seg_v3/dataset.yaml"
RUNS_DIR = "/home/adminstrator/yolo_runs"
RUN_NAME = "wika_fsfd_seg_v3"
RUN_BEST = os.path.join(RUNS_DIR, RUN_NAME, "weights", "best.pt")

V2_BEST = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2", "best.pt")
V2_BACKUP = os.path.join(RUNS_DIR, "wika_v2_pre_v3_backup.pt")
EXPORT_V3_DIR = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v3")
EXPORT_V2_DIR = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2")

EPOCHS = int(os.environ.get("WIKA_V3_EPOCHS", "48"))
LR0 = float(os.environ.get("WIKA_V3_LR0", "0.00042"))


def pick_init_weights() -> str:
    env_init = os.environ.get("WIKA_INIT_WEIGHTS", "").strip()
    if env_init and os.path.isfile(env_init):
        return env_init
    if os.path.isfile(V2_BEST) and not os.path.isfile(V2_BACKUP):
        shutil.copy2(V2_BEST, V2_BACKUP)
    for cand in (V2_BACKUP, V2_BEST, os.path.join(RUNS_DIR, "wika_v2_e51_best.pt")):
        if os.path.isfile(cand):
            try:
                YOLO(cand)
                return cand
            except Exception as exc:
                print(f"[warn] Could not load {cand} ({exc}), trying next...", flush=True)
    return "yolo11m-seg.pt"


def main():
    os.makedirs(EXPORT_V3_DIR, exist_ok=True)
    os.makedirs(EXPORT_V2_DIR, exist_ok=True)

    init_weights = pick_init_weights()
    print(
        f"Training YOLO11m-Seg v3 from {init_weights} for {EPOCHS} epochs "
        f"(batch=4, mask_ratio=2, imgsz=640, plots=False)...",
        flush=True,
    )
    t_start = time.time()
    model = YOLO(init_weights)

    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        patience=22,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        project=RUNS_DIR,
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=LR0,
        lrf=0.04,
        weight_decay=0.0006,
        cos_lr=True,
        warmup_epochs=1.5,
        degrees=180.0,
        translate=0.12,
        scale=0.50,
        perspective=0.00015,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.38,
        hsv_v=0.35,
        mosaic=0.50,
        mixup=0.05,
        copy_paste=0.0,
        close_mosaic=12,
        overlap_mask=False,
        mask_ratio=2,
        plots=False,
        amp=True,
    )
    peak_train_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
    train_min = round((time.time() - t_start) / 60.0, 2)

    best_v3_dst = os.path.join(EXPORT_V3_DIR, "best.pt")
    shutil.copy2(RUN_BEST, best_v3_dst)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    best_model = YOLO(best_v3_dst)
    metrics = best_model.val(
        data=DATA_YAML,
        imgsz=640,
        batch=4,
        device=0,
        split="val",
        retina_masks=True,
        plots=False,
    )

    per_class = {}
    names = best_model.names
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
        else:
            per_class[cname] = {
                "box_map50": 0.0,
                "mask_precision": 0.0,
                "mask_recall": 0.0,
                "mask_map50": 0.0,
                "mask_map50_95": 0.0,
            }

    primary_classes = [
        "flow_detector",
        "allen_key_in_cover",
        "empty_cover_only",
        "loose_allen_key",
        "manual",
        "front_plate",
    ]
    primary_map50 = round(
        sum(per_class[c]["mask_map50"] for c in primary_classes if c in per_class) / len(primary_classes),
        2,
    )
    primary_prec = round(
        sum(per_class[c]["mask_precision"] for c in primary_classes if c in per_class) / len(primary_classes),
        2,
    )

    summary = {
        "model": "YOLO11m-Seg v3 (7-class smooth stabilized pure segmentation)",
        "version": "v3",
        "box_map50": round(float(metrics.box.map50) * 100, 2),
        "box_map50_95": round(float(metrics.box.map) * 100, 2),
        "mask_map50": round(float(metrics.seg.map50) * 100, 2),
        "mask_map50_95": round(float(metrics.seg.map) * 100, 2),
        "mask_precision": round(float(metrics.seg.mp) * 100, 2),
        "mask_recall": round(float(metrics.seg.mr) * 100, 2),
        "primary_6class_mask_map50": primary_map50,
        "primary_6class_mask_precision": primary_prec,
        "per_class": per_class,
        "train_config": {
            "dataset": DATA_YAML,
            "init_weights": init_weights,
            "epochs": EPOCHS,
            "lr0": LR0,
            "imgsz": 640,
            "batch": 4,
            "mask_ratio": 2,
            "retina_masks_val": True,
            "train_minutes": train_min,
            "peak_train_vram_reserved_gb": round(peak_train_gb, 2),
        },
        "weights_path": best_v3_dst,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    v3_metrics_path = os.path.join(EXPORT_V3_DIR, "metrics.json")
    with open(v3_metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Mirror best.pt and metrics.json to checkpoints/wika_yolo11m_seg_v2/ so any v2 default path loads v3!
    shutil.copy2(best_v3_dst, os.path.join(EXPORT_V2_DIR, "best.pt"))
    shutil.copy2(v3_metrics_path, os.path.join(EXPORT_V2_DIR, "metrics.json"))

    del best_model
    gc.collect()
    torch.cuda.empty_cache()

    print("=== YOLO11m-Seg v3 Validation Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
