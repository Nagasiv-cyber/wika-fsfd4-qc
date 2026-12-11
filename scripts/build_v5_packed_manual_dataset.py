"""
build_v5_packed_manual_dataset.py - Extends `wika_seg_v4` into `/home/adminstrator/datasets/wika_seg_v5`
to recognize the WIKA Operating Manual when folded/tucked inside the packed outer polybag
behind the chrome U-bolt & white paddle, AND eliminate false `manual` detections on
office cubicle wall papers (`Nature of Expenses`) and grey desk partitions.
"""
import os
import random
import shutil
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance
from ultralytics import SAM

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_DIR, "scripts"))

from build_v3_stable_seg_dataset import (
    CLS_TO_ID,
    SEG_CLASSES,
    add_glare_streak,
    apply_directional_motion_blur,
    mask_to_smooth_yolo_polygon,
    regularize_gt_mask,
    render_qa_sheet,
)

V4_ROOT = "/home/adminstrator/datasets/wika_seg_v4"
V5_ROOT = "/home/adminstrator/datasets/wika_seg_v5"
UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
REC5_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_5/Screen Recording 2026-12-11 114322.mp4"
SAM_WEIGHTS = "/home/adminstrator/yolo_runs/sam2_b.pt"
if not os.path.isfile(SAM_WEIGHTS):
    SAM_WEIGHTS = "sam2_b.pt"

VERIFY_V5_GT_JPG = os.path.join(PROJECT_DIR, "data", "seg_v5_packed_manual_gt_sheet.jpg")

# 7 Newly Uploaded Packed-Manual Photos (normalized [x1,y1,x2,y2] 0..1000 from up7_v4_preds.jpg)
# Note: Background office wall papers (`Nature of Expenses`) are deliberately NOT labeled!
UPLOADED_V5_SPECS = [
    {
        "file": "media_1796969936570_2ee3ed14.jpg",
        "split": "train",
        "boxes": [
            ("manual", [235, 160, 735, 535]),
            ("allen_key_in_cover", [465, 395, 940, 625]),
            ("cable_tie_tag", [710, 275, 995, 415]),
            ("flow_detector", [205, 680, 780, 945]),
        ],
    },
    {
        "file": "media_1796969936571_05c98329.jpg",
        "split": "val",
        "boxes": [
            ("manual", [255, 275, 655, 645]),
            ("allen_key_in_cover", [605, 465, 895, 645]),
            ("flow_detector", [285, 690, 905, 980]),
        ],
    },
    {
        "file": "media_1796969936571_3e38ce92.jpg",
        "split": "train",
        "boxes": [
            ("manual", [155, 250, 485, 485]),
            ("flow_detector", [50, 640, 665, 975]),
        ],
    },
    {
        "file": "media_1796969936572_868159f2.jpg",
        "split": "train",
        "boxes": [
            ("manual", [245, 355, 570, 625]),
            ("allen_key_in_cover", [245, 535, 635, 785]),
            ("cable_tie_tag", [480, 480, 605, 575]),
            ("flow_detector", [35, 705, 595, 985]),
        ],
    },
    {
        "file": "media_1796969936572_d4320aab.jpg",
        "split": "train",
        "boxes": [
            ("manual", [385, 405, 760, 495]),
            ("flow_detector", [335, 675, 780, 905]),
        ],
    },
    {
        "file": "media_1796969936573_f01e45fc.jpg",
        "split": "val",
        "boxes": [
            ("manual", [375, 415, 740, 505]),
            ("flow_detector", [300, 665, 755, 920]),
        ],
    },
    {
        "file": "media_1796969936573_dd99ce96.jpg",
        "split": "train",
        "crop_top_frac": 0.89,  # crop off partial spare corner yellow bag at bottom right
        "boxes": [
            ("manual", [220, 120, 625, 290]),
            ("flow_detector", [105, 660, 710, 950]),
        ],
    },
]

# Inner webcam crop in Rec5 (1216x546): x=180..870, y=28..508 (690x480)
# Convert full-rec5-grid normalized x_g to 180..870: x_c = (x_g - 168) / 0.665
REC5_SPECS = [
    # Empty desk + right grey cubicle wall partition hard negatives
    {"ts": 7.5,   "split": "train", "boxes": []},
    {"ts": 24.5,  "split": "train", "boxes": []},
    {"ts": 45.0,  "split": "val",   "boxes": []},
    {"ts": 97.5,  "split": "train", "boxes": []},
    {"ts": 112.5, "split": "train", "boxes": []},
    {"ts": 142.6, "split": "val",   "boxes": []},
    # Packed manual + pouch inside polybag (`t=15.0s`, `37.5s`, `75.5s` strictly VAL)
    {"ts": 14.5, "split": "train", "boxes": [("manual", [115, 10, 560, 295]), ("allen_key_in_cover", [315, 395, 745, 910])]},
    {"ts": 15.0, "split": "val",   "boxes": [("manual", [120, 10, 570, 305]), ("allen_key_in_cover", [330, 390, 755, 915])]},
    {"ts": 16.0, "split": "train", "boxes": [("manual", [125, 10, 585, 315]), ("allen_key_in_cover", [325, 395, 740, 910])]},
    {"ts": 21.5, "split": "train", "boxes": [("manual", [130, 10, 595, 325]), ("allen_key_in_cover", [320, 415, 745, 920])]},
    {"ts": 22.5, "split": "train", "boxes": [("manual", [130, 10, 590, 325]), ("allen_key_in_cover", [335, 435, 755, 935])]},
    {"ts": 36.5, "split": "train", "boxes": [("manual", [380, 125, 740, 625]), ("allen_key_in_cover", [480, 650, 785, 995])]},
    {"ts": 37.5, "split": "val",   "boxes": [("manual", [395, 130, 765, 625]), ("allen_key_in_cover", [485, 665, 795, 995])]},
    {"ts": 72.5, "split": "train", "boxes": [("allen_key_in_cover", [355, 165, 815, 920])]},
    {"ts": 74.5, "split": "train", "boxes": [("manual", [195, 35, 835, 695])]},
    {"ts": 75.5, "split": "val",   "boxes": [("manual", [205, 35, 845, 710])]},
    {"ts": 77.5, "split": "train", "boxes": [("allen_key_in_cover", [245, 145, 695, 915])]},
]


def sam_extract(sam_model: SAM, bgr: np.ndarray, box_specs: List[Tuple[str, List[int]]]) -> List[Dict]:
    h, w = bgr.shape[:2]
    insts: List[Dict] = []
    for lbl, nb in box_specs:
        x1, y1, x2, y2 = [float(v) for v in nb]
        bbox = [x1 / 1000.0 * w, y1 / 1000.0 * h, x2 / 1000.0 * w, y2 / 1000.0 * h]
        res = sam_model.predict(bgr, bboxes=[bbox], verbose=False)[0]
        if res.masks is not None and len(res.masks.data) > 0:
            raw_m = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        else:
            raw_m = np.zeros((h, w), dtype=np.uint8)
        clean_m = regularize_gt_mask(raw_m, lbl=lbl, bbox=bbox, is_occluded_manual=(lbl == "manual"))
        if (clean_m > 0).sum() >= 35:
            insts.append({"label": lbl, "mask": clean_m})
    return insts


def write_v5_sample(bgr: np.ndarray, instances: List[Dict], split: str, stem: str):
    img_out = os.path.join(V5_ROOT, "images", split, f"{stem}.jpg")
    lbl_out = os.path.join(V5_ROOT, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_out, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lines = []
    for inst in instances:
        poly = mask_to_smooth_yolo_polygon(inst["mask"], inst["label"])
        if len(poly) >= 6:
            cid = CLS_TO_ID[inst["label"]]
            lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in poly))
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    rng = random.Random(2055)
    np.random.seed(2055)

    if os.path.exists(V5_ROOT):
        shutil.rmtree(V5_ROOT)
    print(f"Cloning clean v4 base dataset -> {V5_ROOT}...", flush=True)
    shutil.copytree(V4_ROOT, V5_ROOT)

    print(f"Loading SAM 2 ({SAM_WEIGHTS})...", flush=True)
    sam_model = SAM(SAM_WEIGHTS)

    gt_previews = []
    real_manual_train_bank = []
    wall_neg_crops = []

    # 1) Add 7 uploaded packed-manual photos + harvest top background office-wall negative strips
    for idx, spec in enumerate(UPLOADED_V5_SPECS):
        bgr = cv2.imread(os.path.join(UP_DIR, spec["file"]))
        assert bgr is not None, f"Missing {spec['file']}"
        oh, ow = bgr.shape[:2]
        sc = min(1.0, 1024.0 / max(oh, ow))
        bgr = cv2.resize(bgr, (int(round(ow * sc)), int(round(oh * sc))), interpolation=cv2.INTER_AREA)

        # Harvest pure top office wall / spreadsheet table hard negatives before cropping!
        if idx in (0, 1, 2, 3, 4, 5):
            top_h = int(bgr.shape[0] * (0.30 if idx in (1, 2, 4, 5) else 0.14))
            if top_h >= 90:
                wall_crop = cv2.resize(bgr[:top_h, :], (800, 500), interpolation=cv2.INTER_CUBIC)
                wall_neg_crops.append(wall_crop)

        if "crop_top_frac" in spec:
            bgr = bgr[: int(round(bgr.shape[0] * spec["crop_top_frac"])), :].copy()

        insts = sam_extract(sam_model, bgr, spec["boxes"])
        write_v5_sample(bgr, insts, spec["split"], f"packed_manual_photo_{idx:02d}")
        if spec["split"] == "train":
            real_manual_train_bank.append((bgr, insts))
        gt_previews.append((f"{spec['split']}:{spec['file'][-12:]}", bgr, insts))
        print(f"  [packed manual photo {idx+1}/7] {spec['file']} ({spec['split']}) -> {[x['label'] for x in insts]}", flush=True)

    # 2) Extract clean 690x480 webcam frames from Screen Recording 2026-12-11 114322.mp4
    cap = cv2.VideoCapture(REC5_VID)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for idx, spec in enumerate(REC5_SPECS):
        fidx = min(total - 1, max(0, int(round(spec["ts"] * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        crop = fr[28:508, 180:870].copy()
        if not spec["boxes"]:
            write_v5_sample(crop, [], spec["split"], f"rec5_desk_neg_{idx:02d}")
            wall_neg_crops.append(crop)
            print(f"  [rec5 desk/wall neg] t={spec['ts']}s ({spec['split']})", flush=True)
        else:
            insts = sam_extract(sam_model, crop, spec["boxes"])
            write_v5_sample(crop, insts, spec["split"], f"rec5_packed_manual_{idx:02d}")
            if spec["split"] == "train" and any(x["label"] == "manual" for x in insts):
                real_manual_train_bank.append((crop, insts))
            if len(gt_previews) < 9:
                gt_previews.append((f"{spec['split']}:rec5 t={spec['ts']}s", crop, insts))
            print(f"  [rec5 packed] t={spec['ts']}s ({spec['split']}) -> {[x['label'] for x in insts]}", flush=True)
    cap.release()

    del sam_model
    torch.cuda.empty_cache()

    render_qa_sheet(gt_previews, VERIFY_V5_GT_JPG)

    # 3) Write 18 hard-negative office-wall / table-poster / grey-partition frames (14 train + 4 val)
    for wi in range(18):
        base = wall_neg_crops[wi % len(wall_neg_crops)].copy()
        if rng.random() < 0.5:
            base = cv2.flip(base, 1)
        bh, bw = base.shape[:2]
        mx1, my1 = rng.randint(0, int(bw * 0.14)), rng.randint(0, int(bh * 0.14))
        mx2, my2 = bw - rng.randint(0, int(bw * 0.14)), bh - rng.randint(0, int(bh * 0.14))
        neg = cv2.resize(base[my1:my2, mx1:mx2], (800, 500), interpolation=cv2.INTER_LINEAR)
        neg = np.clip(neg.astype(np.float32) * rng.uniform(0.80, 1.20) + rng.randint(-12, 12), 0, 255).astype(np.uint8)
        sp = "val" if wi >= 14 else "train"
        write_v5_sample(neg, [], sp, f"wall_office_neg_{wi:02d}")

    # 4) Generate 72 real-source rotated/scaled/glare packed-manual augmentations in train
    for aug_i in range(72):
        src_bgr, src_insts = real_manual_train_bank[aug_i % len(real_manual_train_bank)]
        ah, aw = src_bgr.shape[:2]
        angle = rng.uniform(-35.0, 35.0) if aug_i % 3 != 2 else rng.choice([90.0, 180.0, 270.0]) + rng.uniform(-15.0, 15.0)
        scale = rng.uniform(0.84, 1.22)
        M = cv2.getRotationMatrix2D((aw / 2.0, ah / 2.0), angle, scale)
        M[0, 2] += rng.uniform(-0.07, 0.07) * aw
        M[1, 2] += rng.uniform(-0.07, 0.07) * ah
        w_bgr = cv2.warpAffine(src_bgr, M, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        pil_w = Image.fromarray(cv2.cvtColor(w_bgr, cv2.COLOR_BGR2RGB))
        pil_w = ImageEnhance.Brightness(pil_w).enhance(rng.uniform(0.75, 1.22))
        pil_w = ImageEnhance.Contrast(pil_w).enhance(rng.uniform(0.78, 1.18))
        w_bgr = cv2.cvtColor(np.array(pil_w), cv2.COLOR_RGB2BGR)
        if rng.random() < 0.45:
            w_bgr = add_glare_streak(w_bgr, rng, strength=rng.uniform(0.14, 0.30))
        if rng.random() < 0.25:
            w_bgr = apply_directional_motion_blur(w_bgr, rng.choice([3, 5]), rng.uniform(0, 180))
        w_insts = []
        for it in src_insts:
            wm = ((cv2.warpAffine(it["mask"], M, (aw, ah), flags=cv2.INTER_LINEAR, borderValue=0) > 127).astype(np.uint8)) * 255
            if (wm > 0).sum() >= 60:
                w_insts.append({"label": it["label"], "mask": wm})
        if w_insts:
            write_v5_sample(w_bgr, w_insts, "train", f"real_packed_manual_aug_{aug_i:03d}")

    yaml_str = (
        f"path: {V5_ROOT}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(SEG_CLASSES))
    )
    with open(os.path.join(V5_ROOT, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_str)

    n_tr = len(os.listdir(os.path.join(V5_ROOT, "images", "train")))
    n_va = len(os.listdir(os.path.join(V5_ROOT, "images", "val")))
    print(f"wika_seg_v5 ready! train={n_tr}, val={n_va}", flush=True)


if __name__ == "__main__":
    main()
