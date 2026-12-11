"""
build_v7_pouch_confusion_dataset.py - Extends `wika_seg_v6` into `/home/adminstrator/datasets/wika_seg_v7`
using clean overlay-free frames from Screen Recording 2026-12-11 130720.mp4 (`Rec6`) + `Downloads/photos`
so the model definitively separates:
  1. `empty_cover_only` (both white-back and yellow-CAUTION empty covers on the real wooden desk,
     empty yellow cover over red flow detector at `t=38.75s`, NEVER firing `manual` or `allen_key_in_cover`).
  2. `allen_key_in_cover` (hand-held packed unit inside clear polybag around `t=43.25/43.50/44.00s` &
     `t=61.00/61.50/62.50s` + matched `Downloads/photos` filled covers on the exact `Rec6` wooden desk).
Saves QA sheet to `data/seg_v7_pouch_gt_sheet.jpg`.
"""
import json
import os
import random
import shutil
import sys
from typing import Dict, List

import cv2
import numpy as np
import torch
from ultralytics import SAM

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_DIR, "scripts"))

from build_v3_stable_seg_dataset import (
    CLS_TO_ID,
    mask_to_smooth_yolo_polygon,
    regularize_gt_mask,
    render_qa_sheet,
)
from build_v6_allen_key_cover_dataset import (
    EMPTY_COVER_FILES,
    FILLED_COVER_FILES,
    extract_pouch_cutout,
    warp_and_composite_pouch,
)

V6_ROOT = "/home/adminstrator/datasets/wika_seg_v6"
V7_ROOT = "/home/adminstrator/datasets/wika_seg_v7"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
GT_JSON = os.path.join(PROJECT_DIR, "data", "verified_annotations.json")
REC6_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_6/Screen Recording 2026-12-11 130720.mp4"
SAM_WEIGHTS = "/home/adminstrator/yolo_runs/sam2_b.pt"
if not os.path.isfile(SAM_WEIGHTS):
    SAM_WEIGHTS = "sam2_b.pt"

VERIFY_V7_GT_JPG = os.path.join(PROJECT_DIR, "data", "seg_v7_pouch_gt_sheet.jpg")

# Inner webcam crop in Rec6 (1026x516): x=93..963, y=4..512 (870x508)
REC6_CROP = (93, 4, 963, 512)

REC6_SPECS = [
    # Empty white-back cover on wooden desk (spare detector at top-right: red housing + upper pouch ignored/masked carefully)
    {"ts": 5.50,  "split": "train", "boxes": [("empty_cover_only", [185, 415, 355, 675]), ("flow_detector", [485, 115, 735, 415])]},
    {"ts": 7.50,  "split": "train", "boxes": [("empty_cover_only", [185, 415, 355, 675]), ("flow_detector", [485, 115, 735, 415])]},
    {"ts": 8.25,  "split": "train", "boxes": [("empty_cover_only", [185, 415, 355, 675]), ("flow_detector", [485, 115, 735, 415])]},
    {"ts": 9.00,  "split": "train", "boxes": [("empty_cover_only", [185, 415, 355, 675]), ("flow_detector", [485, 115, 735, 415])]},
    {"ts": 12.50, "split": "val",   "boxes": [("empty_cover_only", [210, 465, 385, 735]), ("flow_detector", [485, 115, 735, 415])]},
    # Empty yellow CAUTION cover held over bare red flow detector (`t=38.75s`)
    {"ts": 38.75, "split": "train", "boxes": [("empty_cover_only", [205, 130, 385, 290]), ("flow_detector", [175, 130, 415, 550])]},
    # Clean empty wooden desk negative (`t=58.50s`)
    {"ts": 58.50, "split": "train", "boxes": []},
    # Real packed unit held up in clear polybag (`43.25/43.50` train, `44.00` strictly held VAL)
    {"ts": 43.25, "split": "train", "boxes": [("allen_key_in_cover", [205, 220, 455, 565]), ("cable_tie_tag", [345, 70, 405, 225]), ("flow_detector", [0, 615, 295, 965])]},
    {"ts": 43.50, "split": "train", "boxes": [("allen_key_in_cover", [205, 220, 455, 565]), ("cable_tie_tag", [345, 70, 405, 225]), ("flow_detector", [0, 615, 295, 965])]},
    {"ts": 44.00, "split": "val",   "boxes": [("allen_key_in_cover", [205, 220, 455, 565]), ("cable_tie_tag", [345, 70, 405, 225]), ("flow_detector", [0, 615, 295, 965])]},
    # Real close-up packed `allen_key_in_cover` capturing entire yellow pouch + steel L-hook (`61.00/61.50` train, `62.50` VAL)
    {"ts": 61.00, "split": "train", "boxes": [("allen_key_in_cover", [355, 215, 685, 675]), ("cable_tie_tag", [505, 5, 585, 135])]},
    {"ts": 61.50, "split": "train", "boxes": [("allen_key_in_cover", [355, 215, 685, 675]), ("cable_tie_tag", [505, 5, 585, 135])]},
    {"ts": 62.50, "split": "val",   "boxes": [("allen_key_in_cover", [355, 215, 685, 675]), ("cable_tie_tag", [505, 5, 585, 135])]},
]


def write_sample(img_bgr: np.ndarray, instances: List[Dict], split: str, stem: str) -> None:
    img_out = os.path.join(V7_ROOT, "images", split, f"{stem}.jpg")
    lbl_out = os.path.join(V7_ROOT, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_out, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    lines = []
    for inst in instances:
        poly = mask_to_smooth_yolo_polygon(inst["mask"], inst["label"])
        if len(poly) >= 6:
            cid = CLS_TO_ID[inst["label"]]
            lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in poly))
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def sam_extract(sam_model: SAM, bgr: np.ndarray, boxes: List[tuple]) -> List[Dict]:
    h, w = bgr.shape[:2]
    insts = []
    for lbl, nb in boxes:
        nx1, ny1, nx2, ny2 = nb
        bx1, by1 = max(0, int(round(nx1 / 1000.0 * w))), max(0, int(round(ny1 / 1000.0 * h)))
        bx2, by2 = min(w - 1, int(round(nx2 / 1000.0 * w))), min(h - 1, int(round(ny2 / 1000.0 * h)))
        res = sam_model.predict(bgr, bboxes=[[bx1, by1, bx2, by2]], verbose=False)[0]
        if res.masks is not None and len(res.masks.data) > 0:
            mn = res.masks.data[0].cpu().numpy()
            if mn.shape != (h, w):
                mn = cv2.resize(mn, (w, h), interpolation=cv2.INTER_LINEAR)
            raw_m = ((mn > 0.5).astype(np.uint8)) * 255
        else:
            raw_m = np.zeros((h, w), dtype=np.uint8)
        cm = regularize_gt_mask(raw_m, lbl=lbl, bbox=[bx1, by1, bx2, by2], is_occluded_manual=False)
        insts.append({"label": lbl, "mask": cm})
    # Subtract empty_cover_only mask from underlying flow_detector at t=38.75s cleanly
    emp_masks = [x["mask"] for x in insts if x["label"] == "empty_cover_only"]
    if emp_masks:
        union_e = np.zeros((h, w), dtype=np.uint8)
        for em in emp_masks:
            union_e = cv2.bitwise_or(union_e, em)
        for x in insts:
            if x["label"] == "flow_detector":
                x["mask"] = cv2.bitwise_and(x["mask"], cv2.bitwise_not(union_e))
    return insts


def main():
    rng = random.Random(2077)
    np.random.seed(2077)

    if os.path.exists(V7_ROOT):
        shutil.rmtree(V7_ROOT)
    print(f"Cloning wika_seg_v6 -> {V7_ROOT}...", flush=True)
    shutil.copytree(V6_ROOT, V7_ROOT)

    with open(GT_JSON, "r", encoding="utf-8") as f:
        by_fn = {item["file"]: item for item in json.load(f)}

    print(f"Loading SAM 2 ({SAM_WEIGHTS})...", flush=True)
    sam_model = SAM(SAM_WEIGHTS)

    cap = cv2.VideoCapture(REC6_VID)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    x1, y1, x2, y2 = REC6_CROP

    qa_previews = []
    rec6_empty_desk_bg = None
    rec6_packed_samples = []

    for idx, spec in enumerate(REC6_SPECS):
        fidx = min(tot - 1, max(0, int(round(spec["ts"] * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        crop = fr[y1:y2, x1:x2].copy()
        if not spec["boxes"]:
            rec6_empty_desk_bg = crop.copy()
            write_sample(crop, [], spec["split"], f"rec6_desk_clean_{idx:02d}")
            continue
        insts = sam_extract(sam_model, crop, spec["boxes"])
        write_sample(crop, insts, spec["split"], f"rec6_real_{idx:02d}")
        if spec["split"] == "train" and spec["ts"] >= 43.0:
            rec6_packed_samples.append((crop, insts))
        if spec["split"] == "val" or spec["ts"] in (5.50, 38.75, 43.25, 61.00):
            qa_previews.append((f"{spec['split']}:rec6 t={spec['ts']}s", crop, insts))
        print(f"  [rec6 frame] t={spec['ts']:5.2f}s ({spec['split']}) -> {[x['label'] for x in insts]}", flush=True)

    # Grab `t=31.0s` (desk + spare unit top-right) as additional real Rec6 desk background
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(31.0 * fps)))
    ok, fr31 = cap.read()
    rec6_corner_bg = fr31[y1:y2, x1:x2].copy() if ok and fr31 is not None else rec6_empty_desk_bg
    cap.release()

    # Extract Downloads/photos cutouts for exact Rec6-desk balanced empty vs filled pairs
    empty_bank = []
    for fn in EMPTY_COVER_FILES:
        bgr = cv2.imread(os.path.join(PHOTOS_DIR, fn))
        cb = [a["norm_box"] for a in by_fn[fn]["annotations"] if a["label"] == "cover_pouch"][0]
        empty_bank.append((fn, *extract_pouch_cutout(sam_model, bgr, cb, "empty_cover_only")))

    filled_bank = []
    for fn in FILLED_COVER_FILES:
        bgr = cv2.imread(os.path.join(PHOTOS_DIR, fn))
        cb = [a["norm_box"] for a in by_fn[fn]["annotations"] if a["label"] == "cover_pouch"][0]
        filled_bank.append((fn, *extract_pouch_cutout(sam_model, bgr, cb, "allen_key_in_cover")))

    del sam_model
    torch.cuda.empty_cache()

    # Light glare/brightness augmentations of real Rec6 packed frames (train only) so 43s/61s lock solidly
    for ai in range(18):
        base_bgr, base_insts = rec6_packed_samples[ai % len(rec6_packed_samples)]
        aug = base_bgr.copy()
        gain = rng.uniform(0.86, 1.16)
        aug = np.clip(aug.astype(np.float32) * gain + rng.uniform(-8, 8), 0, 255).astype(np.uint8)
        if ai % 3 == 0:
            aug = cv2.GaussianBlur(aug, (3, 3), 0.55)
        write_sample(aug, base_insts, "train", f"rec6_packed_aug_{ai:02d}")

    # Exact Rec6-desk balanced contrast pairs: equal counts empty_cover_only vs allen_key_in_cover
    # on `rec6_empty_desk_bg` (`58.5s`) and `rec6_corner_bg` (`31.0s` top-right unit + desk bottom-left)!
    rec6_empty_bgs = [rec6_empty_desk_bg, rec6_corner_bg]
    for split, count in [("train", 42), ("val", 8)]:
        for i in range(count):
            # Empty cover on Rec6 wooden desk (bottom/center region away from top-right unit)
            _, ep_bgr, ep_m = empty_bank[i % len(empty_bank)]
            bg_e = rec6_empty_bgs[i % len(rec6_empty_bgs)]
            wf = rng.uniform(0.14, 0.34)
            cx = rng.uniform(0.24, 0.52)
            cy = rng.uniform(0.45, 0.72)
            out_e, m_e = warp_and_composite_pouch(bg_e, ep_bgr, ep_m, "empty_cover_only", wf, rng, center_xy=(cx, cy), webcam_degrade=True)
            inst_e = [{"label": "empty_cover_only", "mask": m_e}]
            write_sample(out_e, inst_e, split, f"v7_rec6desk_empty_{split}_{i:02d}")
            if len(qa_previews) < 9 and split == "val" and i == 0:
                qa_previews.append(("val:rec6desk_empty", out_e, inst_e))

            # Filled cover on the EXACT same Rec6 wooden desk
            _, fp_bgr, fp_m = filled_bank[i % len(filled_bank)]
            bg_f = rec6_empty_bgs[(i + 1) % len(rec6_empty_bgs)]
            out_f, m_f = warp_and_composite_pouch(bg_f, fp_bgr, fp_m, "allen_key_in_cover", wf, rng, center_xy=(cx, cy), webcam_degrade=True)
            inst_f = [{"label": "allen_key_in_cover", "mask": m_f}]
            write_sample(out_f, inst_f, split, f"v7_rec6desk_filled_{split}_{i:02d}")
            if len(qa_previews) < 9 and split == "val" and i == 1:
                qa_previews.append(("val:rec6desk_filled", out_f, inst_f))

    render_qa_sheet(qa_previews[:9], VERIFY_V7_GT_JPG)
    print(f"QA sheet saved -> {VERIFY_V7_GT_JPG}", flush=True)


if __name__ == "__main__":
    main()