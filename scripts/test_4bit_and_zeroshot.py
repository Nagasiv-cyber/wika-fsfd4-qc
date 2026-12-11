"""
test_4bit_and_zeroshot.py - Step 1 & Step 2:
1. Verify 4-bit GPU loading of nvidia/LocateAnything-3B on RTX 3050 6GB.
2. Run zero-shot detection across all 45 photos (both direct class names and descriptive aliases)
   and save raw predictions + annotated sample visualizations.
"""
import json
import os
import sys
import torch
from PIL import Image

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)

from la_runtime import LocateAnything4BitEngine, PART_CLASSES, render_detections

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
OUT_DIR = os.path.join(PROJECT_DIR, "outputs", "zeroshot")
os.makedirs(os.path.join(OUT_DIR, "annotated"), exist_ok=True)


def main():
    print("=== Loading nvidia/LocateAnything-3B in 4-bit NF4 on GPU ===", flush=True)
    engine = LocateAnything4BitEngine(
        model_path="/home/adminstrator/models/LocateAnything-3B",
        in_token_limit=2048,
    )
    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    res_gb = torch.cuda.memory_reserved() / (1024 ** 3)
    print(f"Loaded successfully! VRAM allocated: {alloc_gb:.2f} GB | reserved: {res_gb:.2f} GB", flush=True)

    files = sorted(
        f for f in os.listdir(PHOTOS_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    print(f"Running zero-shot evaluation across {len(files)} photos...", flush=True)

    results = []
    for idx, fname in enumerate(files, 1):
        fpath = os.path.join(PHOTOS_DIR, fname)
        img = Image.open(fpath).convert("RGB")

        # 1) Descriptive zero-shot aliases (best chance for pretrained open-vocab model)
        res_desc = engine.detect(
            img,
            categories=PART_CLASSES,
            use_zeroshot_aliases=True,
            generation_mode="hybrid",
            temperature=0.0,
        )
        # 2) Direct target class names (baseline before fine-tuning)
        res_direct = engine.detect(
            img,
            categories=PART_CLASSES,
            use_zeroshot_aliases=False,
            generation_mode="hybrid",
            temperature=0.0,
        )

        vis = render_detections(img, res_desc["detections"])
        vis.save(os.path.join(OUT_DIR, "annotated", fname), quality=90)

        det_summary = [f"{d['label']}:{d['norm_box']}" for d in res_desc["detections"]]
        direct_summary = [f"{d['label']}:{d['norm_box']}" for d in res_direct["detections"]]
        print(
            f"[{idx:02d}/{len(files)}] {fname} ({res_desc['latency_sec']}s)\n"
            f"   alias_zs : {det_summary}\n"
            f"   direct_zs: {direct_summary}",
            flush=True,
        )

        results.append(
            {
                "file": fname,
                "width": img.size[0],
                "height": img.size[1],
                "zeroshot_descriptive": res_desc,
                "zeroshot_direct": res_direct,
            }
        )

    report_path = os.path.join(OUT_DIR, "zeroshot_results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved zero-shot report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
