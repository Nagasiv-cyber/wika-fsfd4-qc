"""
train_yolo11_seg_v2.py - Fine-tunes YOLO11m-Seg v2 on the 7-class WIKA FSFD pure segmentation
dataset for the 4-Stage 30s Guided Employee Flow (VRAM-safe for a 6 GB RTX 3050 Laptop GPU):
  0: flow_detector
  1: allen_key_in_cover
  2: empty_cover_only
  3: loose_allen_key
  4: manual
  5: front_plate
  6: cable_tie_tag

VRAM budget: batch=4 + mask_ratio=2 (instead of mask_ratio=1 which hit 8 GB and WDDM paging).
Resumes the high-accuracy schedule from the epoch-17 best.pt of the previous (cancelled) run,
so 17 + 34 = ~51 total epochs.
"""
import json
import os
import shutil
import time

import torch
from ultralytics import YOLO

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
DATA_YAML = "/home/adminstrator/datasets/wika_seg_v2/dataset.yaml"
RUNS_DIR = "/home/adminstrator/yolo_runs"
RUN_NAME = "wika_fsfd_seg_v2"
RUN_BEST = os.path.join(RUNS_DIR, RUN_NAME, "weights", "best.pt")
INIT_COPY = os.path.join(RUNS_DIR, "wika_v2_init_e17_best.pt")
EXPORT_DIR = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2")
EPOCHS = int(os.environ.get("WIKA_EPOCHS", "34"))
LR0 = float(os.environ.get("WIKA_LR0", "0.0005"))
PRIOR_EPOCHS = int(os.environ.get("WIKA_PRIOR_EPOCHS", "17"))


def pick_init_weights() -> str:
    env_init = os.environ.get("WIKA_INIT_WEIGHTS", "").strip()
    if env_init and os.path.isfile(env_init):
        return env_init
    # Preserve the epoch-17 best.pt from the cancelled run before the new run overwrites the dir
    if os.path.isfile(RUN_BEST) and not os.path.isfile(INIT_COPY):
        shutil.copy2(RUN_BEST, INIT_COPY)
    if os.path.isfile(INIT_COPY):
        try:
            YOLO(INIT_COPY)
            return INIT_COPY
        except Exception as exc:  # corrupted checkpoint
            print(f"Init checkpoint invalid ({exc}); falling back to yolo11m-seg.pt", flush=True)
    return "yolo11m-seg.pt"


def main():
    os.makedirs(EXPORT_DIR, exist_ok=True)
    init_weights = pick_init_weights()
    print(f"Initializing YOLO11m-Seg v2 from {init_weights} (batch=4, mask_ratio=2, {EPOCHS} epochs)...", flush=True)
    model = YOLO(init_weights)

    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        patience=20,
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
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=1.0,
        degrees=180.0,
        translate=0.12,
        scale=0.50,
        perspective=0.0002,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.40,
        hsv_v=0.35,
        mosaic=0.60,
        mixup=0.10,
        copy_paste=0.0,
        close_mosaic=10,
        overlap_mask=False,
        mask_ratio=2,
        plots=False,
        amp=True,
    )
    peak_train_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0

    best_dst = os.path.join(EXPORT_DIR, "best.pt")
    shutil.copy2(RUN_BEST, best_dst)

    del model
    torch.cuda.empty_cache()
    best_model = YOLO(best_dst)
    metrics = best_model.val(data=DATA_YAML, imgsz=640, batch=4, device=0, split="val", plots=False)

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
            per_class[cname] = {"box_map50": 0.0, "mask_precision": 0.0, "mask_recall": 0.0,
                                "mask_map50": 0.0, "mask_map50_95": 0.0}

    summary = {
        "model": "YOLO11m-Seg v2 (7-class pure segmentation)",
        "box_map50": round(float(metrics.box.map50) * 100, 2),
        "box_map50_95": round(float(metrics.box.map) * 100, 2),
        "mask_map50": round(float(metrics.seg.map50) * 100, 2),
        "mask_map50_95": round(float(metrics.seg.map) * 100, 2),
        "mask_precision": round(float(metrics.seg.mp) * 100, 2),
        "mask_recall": round(float(metrics.seg.mr) * 100, 2),
        "per_class": per_class,
        "train_config": {
            "init_weights": init_weights,
            "prior_epochs": PRIOR_EPOCHS,
            "epochs_this_run": EPOCHS,
            "imgsz": 640, "batch": 4, "mask_ratio": 2,
            "peak_train_vram_reserved_gb": round(peak_train_gb, 2),
        },
        "weights_path": best_dst,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(EXPORT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== YOLO11m-Seg v2 (7-Class Pure Segmentation) Validation Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
