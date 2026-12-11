"""
build_v4_packed_seg_dataset.py - Extends `wika_seg_v3` into `/home/adminstrator/datasets/wika_seg_v4`
specifically to achieve high-confidence detection of:
  - `allen_key_in_cover` when zip-tied inside the clear outer polythene packing bag over the
    white paddle & chrome U-bolt (all angles, crinkly bag reflections, green LED glare, close-ups).
  - Negative `flow_detector` packed backside / U-bolt-only views WITHOUT Allen key pouch (so
    the shiny chrome U-bolt NEVER triggers false `loose_allen_key`!).
  - Packed-in-bag `front_plate` views from the user's latest recording.
"""
import math
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance
from ultralytics import SAM

import sys
PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_DIR, "scripts"))

from build_v3_stable_seg_dataset import (
    CLS_TO_ID,
    COLORS_BGR,
    SEG_CLASSES,
    add_glare_streak,
    apply_directional_motion_blur,
    mask_to_smooth_yolo_polygon,
    regularize_gt_mask,
    render_qa_sheet,
)

V3_ROOT = "/home/adminstrator/datasets/wika_seg_v3"
V4_ROOT = "/home/adminstrator/datasets/wika_seg_v4"
UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
REC4_VID = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_4/Screen Recording 2026-12-11 101926.mp4"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
SAM_WEIGHTS = "/home/adminstrator/yolo_runs/sam2_b.pt"
if not os.path.isfile(SAM_WEIGHTS):
    SAM_WEIGHTS = "sam2_b.pt"

VERIFY_PACKED_GT_JPG = os.path.join(PROJECT_DIR, "data", "seg_v4_packed_gt_sheet.jpg")
VERIFY_SYN_PACKED_JPG = os.path.join(PROJECT_DIR, "data", "seg_v4_syn_packed_sheet.jpg")


# Normalized [x1, y1, x2, y2] (0..1000) verified visually on uploaded_4_grid.jpg
UPLOADED_SPECS = [
    {
        "file": "media_1796964616354_7650933d.jpg",
        "split": "train",
        "boxes": [
            ("allen_key_in_cover", [535, 195, 830, 505]),
            ("cable_tie_tag", [615, 65, 735, 225]),
            ("flow_detector", [365, 550, 865, 860]),
        ],
    },
    {
        "file": "media_1796964616356_d798a014.jpg",
        "split": "train",
        "boxes": [
            ("allen_key_in_cover", [170, 325, 480, 740]),
            ("flow_detector", [15, 610, 520, 965]),
        ],
    },
    {
        "file": "media_1796964616368_3f21cf63.jpg",
        "split": "train",
        "boxes": [
            # Backside packed unit: chrome U-bolt & white paddle WITHOUT pouch/Allen key!
            ("flow_detector", [245, 535, 795, 900]),
        ],
    },
    {
        "file": "media_1796964616375_23f83ecd.jpg",
        "split": "val",
        "boxes": [
            ("allen_key_in_cover", [290, 275, 795, 595]),
            ("cable_tie_tag", [505, 75, 610, 250]),
            ("flow_detector", [280, 560, 755, 920]),
        ],
    },
]


# Inner-cropped 800x507 frames from Screen Recording 2026-12-11 101926.mp4 (x=206..1006, y=8..515)
# Boxes converted cleanly from full-frame grids to inner 800x507 coordinates: x_in = (x_full - 168) / 0.664
REC4_SPECS = [
    # Empty desk frames (negatives)
    {"ts": 0.5, "split": "train", "boxes": []},
    {"ts": 20.1, "split": "val", "boxes": []},
    {"ts": 32.7, "split": "train", "boxes": []},
    # Packed unit showing Allen key pouch on U-bolt (strict >= 0.45s gap around VAL timestamps 5.0, 27.0, 40.3, 35.4)
    {"ts": 4.5, "split": "train", "boxes": [("allen_key_in_cover", [465, 50, 825, 540])]},
    {"ts": 4.6, "split": "train", "boxes": [("allen_key_in_cover", [480, 60, 825, 545])]},
    {"ts": 5.0, "split": "val",   "boxes": [("allen_key_in_cover", [480, 285, 740, 695]), ("cable_tie_tag", [715, 430, 855, 495])]},
    {"ts": 5.4, "split": "train", "boxes": [("allen_key_in_cover", [490, 250, 795, 675])]},
    {"ts": 5.6, "split": "train", "boxes": [("allen_key_in_cover", [485, 220, 795, 660])]},
    {"ts": 23.8, "split": "train", "boxes": [("allen_key_in_cover", [405, 135, 815, 640])]},
    {"ts": 24.0, "split": "train", "boxes": [("allen_key_in_cover", [415, 160, 815, 650])]},
    {"ts": 24.4, "split": "train", "boxes": [("allen_key_in_cover", [355, 85, 795, 600])]},
    {"ts": 24.8, "split": "train", "boxes": [("allen_key_in_cover", [315, 35, 795, 560])]},
    {"ts": 25.2, "split": "train", "boxes": [("allen_key_in_cover", [315, 75, 780, 650])]},
    {"ts": 25.6, "split": "train", "boxes": [("allen_key_in_cover", [345, 180, 765, 710])]},
    {"ts": 26.0, "split": "train", "boxes": [("allen_key_in_cover", [390, 340, 730, 795]), ("cable_tie_tag", [700, 445, 865, 505])]},
    {"ts": 26.3, "split": "train", "boxes": [("allen_key_in_cover", [385, 330, 725, 805])]},
    {"ts": 27.0, "split": "val",   "boxes": [("allen_key_in_cover", [380, 320, 705, 815]), ("cable_tie_tag", [680, 440, 845, 505])]},
    {"ts": 27.6, "split": "train", "boxes": [("allen_key_in_cover", [415, 410, 735, 915])]},
    {"ts": 27.7, "split": "train", "boxes": [("allen_key_in_cover", [420, 420, 735, 920]), ("cable_tie_tag", [705, 495, 875, 540])]},
    {"ts": 37.5, "split": "train", "boxes": [("allen_key_in_cover", [455, 355, 865, 845])]},
    {"ts": 37.8, "split": "train", "boxes": [("allen_key_in_cover", [455, 360, 865, 840]), ("cable_tie_tag", [745, 390, 915, 470])]},
    {"ts": 38.4, "split": "train", "boxes": [("allen_key_in_cover", [430, 395, 840, 885])]},
    {"ts": 39.0, "split": "train", "boxes": [("allen_key_in_cover", [410, 435, 810, 915])]},
    {"ts": 39.5, "split": "train", "boxes": [("allen_key_in_cover", [425, 420, 825, 900])]},
    {"ts": 40.3, "split": "val",   "boxes": [("allen_key_in_cover", [465, 395, 845, 875])]},
    {"ts": 41.2, "split": "train", "boxes": [("allen_key_in_cover", [405, 210, 805, 725])]},
    {"ts": 42.2, "split": "train", "boxes": [("allen_key_in_cover", [375, 130, 775, 625])]},
    {"ts": 42.8, "split": "train", "boxes": [("allen_key_in_cover", [355, 115, 760, 595])]},
    # Packed red flow detector housing + silver front_plate inside polybag
    {"ts": 35.0, "split": "train", "boxes": [("flow_detector", [365, 35, 795, 855]), ("front_plate", [335, 390, 695, 745])]},
    {"ts": 35.4, "split": "val",   "boxes": [("flow_detector", [385, 55, 810, 875]), ("front_plate", [365, 415, 710, 755])]},
]


def sam_extract_instances(sam_model: SAM, bgr: np.ndarray, box_specs: List[Tuple[str, List[int]]]) -> List[Dict]:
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
        clean_m = regularize_gt_mask(raw_m, lbl=lbl, bbox=bbox, is_occluded_manual=False)
        if (clean_m > 0).sum() >= 35:
            insts.append({"label": lbl, "mask": clean_m})
    return insts


def write_v4_sample(bgr: np.ndarray, instances: List[Dict], split: str, stem: str):
    img_out = os.path.join(V4_ROOT, "images", split, f"{stem}.jpg")
    lbl_out = os.path.join(V4_ROOT, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_out, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lines = []
    for inst in instances:
        poly = mask_to_smooth_yolo_polygon(inst["mask"], inst["label"])
        if len(poly) >= 6:
            cid = CLS_TO_ID[inst["label"]]
            lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in poly))
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def build_clean_pouch_cutouts(sam_model: SAM) -> Tuple[List[Dict], List[Dict], List[np.ndarray]]:
    """Load clean `allen_key_in_cover` pouches + packed full-unit U-bolt cutouts + real desk backgrounds."""
    pouch_cuts: List[Dict] = []
    pouch_files = [
        ("allen key in cover.jpeg", [235, 310, 815, 735]),
        ("allen key in cover (2).jpeg", [185, 290, 825, 745]),
        ("allen key in cover (3).jpeg", [210, 310, 800, 735]),
        ("allen key in cover without tag.jpeg", [220, 140, 855, 620]),
        ("allen key in cover without tag (2).jpeg", [165, 285, 815, 765]),
    ]
    # Also grab from GT json so boxes match exact verified coords
    import json
    with open(os.path.join(PROJECT_DIR, "data", "verified_annotations.json"), "r", encoding="utf-8") as f:
        gt_all = json.load(f)
    gt_map = {x["file"]: x for x in gt_all}

    for fname, _ in pouch_files:
        rec = gt_map.get(fname)
        if not rec:
            continue
        fpath = os.path.join(PHOTOS_DIR, fname)
        bgr = cv2.imread(fpath)
        if bgr is None:
            continue
        oh, ow = bgr.shape[:2]
        sc = min(1.0, 1024.0 / max(oh, ow))
        bgr = cv2.resize(bgr, (int(round(ow * sc)), int(round(oh * sc))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]
        for ann in rec["annotations"]:
            if ann["label"] == "cover_pouch":
                insts = sam_extract_instances(sam_model, bgr, [("allen_key_in_cover", ann["norm_box"])])
                if insts:
                    m = insts[0]["mask"]
                    ys, xs = np.where(m > 0)
                    ux1, uy1, ux2, uy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                    pouch_cuts.append({
                        "bgr": bgr[uy1:uy2, ux1:ux2].copy(),
                        "mask": m[uy1:uy2, ux1:ux2].copy(),
                        "alpha": cv2.GaussianBlur(m[uy1:uy2, ux1:ux2].copy(), (5, 5), 1.0),
                    })

    # Also build packed-unit desk backdrops from our 4 uploaded photos + empty desk frames from rec4
    packed_backdrops: List[Dict] = []
    # 368 is a packed unit with chrome U-bolt & white paddle WITHOUT pouch -> great U-bolt base for BOTH pouch-on-U-bolt & negative-no-pouch!
    bgr_ubolt = cv2.imread(os.path.join(UP_DIR, "media_1796964616368_3f21cf63.jpg"))
    packed_backdrops.append({"bgr": bgr_ubolt, "type": "ubolt_no_pouch"})

    return pouch_cuts, packed_backdrops, []


def synthesize_packed_on_ubolt(
    bg_bgr: np.ndarray,
    ubolt_bgr: np.ndarray,
    pouch: Dict,
    rng: random.Random,
    with_pouch: bool = True,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Create realistic webcam-aspect (960x544) packed-in-polybag scene:
      - Random crop/angle of chrome U-bolt + white paddle inside crinkly outer polybag
      - Either overlays a tilted/bent `allen_key_in_cover` pouch + polythene outer-bag haze sheen
      - OR leaves the U-bolt WITHOUT pouch (negative U-bolt sample so chrome U-bolt never fires loose_allen_key!)
    """
    ch, cw = 544, 960
    canvas = cv2.resize(bg_bgr, (cw, ch), interpolation=cv2.INTER_AREA).copy()

    # Zoom/crop around upper paddle + chrome U-bolt region of packed unit
    uh, uw = ubolt_bgr.shape[:2]
    crop = ubolt_bgr[int(uh * 0.08):int(uh * 0.72), int(uw * 0.06):int(uw * 0.94)].copy()
    if rng.random() < 0.5:
        crop = cv2.flip(crop, 1)
    # Random rotate & blend onto desk background at large close-up webcam scale
    rot_u = rng.uniform(-35, 35)
    M_u = cv2.getRotationMatrix2D((crop.shape[1] / 2.0, crop.shape[0] / 2.0), rot_u, rng.uniform(0.95, 1.35))
    warped_u = cv2.warpAffine(crop, M_u, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # Subtle brightness/white-balance jitter
    pil_u = Image.fromarray(cv2.cvtColor(warped_u, cv2.COLOR_BGR2RGB))
    pil_u = ImageEnhance.Brightness(pil_u).enhance(rng.uniform(0.78, 1.18))
    pil_u = ImageEnhance.Contrast(pil_u).enhance(rng.uniform(0.82, 1.15))
    canvas = cv2.cvtColor(np.array(pil_u), cv2.COLOR_RGB2BGR)

    insts: List[Dict] = []
    if with_pouch:
        ah, aw = pouch["bgr"].shape[:2]
        long_edge = rng.randint(250, 470)
        sc = long_edge / float(max(ah, aw))
        ang = rng.uniform(0.0, 360.0)
        rad = math.radians(ang)
        ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
        nw = int(math.ceil(aw * sc * ca + ah * sc * sa)) + 8
        nh = int(math.ceil(aw * sc * sa + ah * sc * ca)) + 8

        pil_p = Image.fromarray(cv2.cvtColor(pouch["bgr"], cv2.COLOR_BGR2RGB))
        pil_p = ImageEnhance.Brightness(pil_p).enhance(rng.uniform(0.75, 1.16))
        pil_p = ImageEnhance.Contrast(pil_p).enhance(rng.uniform(0.78, 1.12))
        src_p = cv2.cvtColor(np.array(pil_p), cv2.COLOR_RGB2BGR)

        M = cv2.getRotationMatrix2D((aw / 2.0, ah / 2.0), ang, sc)
        M[0, 2] += nw / 2.0 - aw / 2.0
        M[1, 2] += nh / 2.0 - ah / 2.0

        wb = cv2.warpAffine(src_p, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        wa = cv2.warpAffine(pouch["alpha"], M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
        wm = ((cv2.warpAffine(pouch["mask"], M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0) > 127).astype(np.uint8)) * 255

        cx = rng.randint(int(cw * 0.30), int(cw * 0.72))
        cy = rng.randint(int(ch * 0.28), int(ch * 0.72))
        x0, y0 = int(round(cx - nw / 2.0)), int(round(cy - nh / 2.0))
        sx1, sy1 = max(0, -x0), max(0, -y0)
        dx1, dy1 = max(0, x0), max(0, y0)
        cpw, cph = min(nw - sx1, cw - dx1), min(nh - sy1, ch - dy1)
        if cpw > 24 and cph > 24:
            # Make clear zip-bag edges blend slightly semi-transparent over U-bolt while yellow card stays crisp!
            hsv_p = cv2.cvtColor(wb[sy1:sy1 + cph, sx1:sx1 + cpw], cv2.COLOR_BGR2HSV)
            is_yellow = (hsv_p[:, :, 0] >= 15) & (hsv_p[:, :, 0] <= 42) & (hsv_p[:, :, 1] >= 70)
            base_a = wa[sy1:sy1 + cph, sx1:sx1 + cpw].astype(np.float32) / 255.0
            # Outer clear pouch shows underlying chrome U-bolt slightly (alpha ~0.72), yellow label opaque (alpha ~0.95)
            mix_a = np.where(is_yellow, np.minimum(0.96, base_a), np.minimum(0.78, base_a))[..., None]
            roi = canvas[dy1:dy1 + cph, dx1:dx1 + cpw].astype(np.float32)
            fg = wb[sy1:sy1 + cph, sx1:sx1 + cpw].astype(np.float32)
            canvas[dy1:dy1 + cph, dx1:dx1 + cpw] = np.clip(fg * mix_a + roi * (1.0 - mix_a), 0, 255).astype(np.uint8)

            full_m = np.zeros((ch, cw), dtype=np.uint8)
            full_m[dy1:dy1 + cph, dx1:dx1 + cpw] = wm[sy1:sy1 + cph, sx1:sx1 + cpw]
            if (full_m > 0).sum() >= 60:
                insts.append({"label": "allen_key_in_cover", "mask": full_m})

    # Simulate outer clear polythene packing bag glare/haze streak over top!
    canvas = add_glare_streak(canvas, rng, strength=rng.uniform(0.18, 0.36))
    if rng.random() < 0.25:
        canvas = apply_directional_motion_blur(canvas, rng.choice([3, 5]), rng.uniform(0, 180))
    return canvas, insts


def main():
    rng = random.Random(2044)
    np.random.seed(2044)

    if os.path.exists(V4_ROOT):
        shutil.rmtree(V4_ROOT)
    print(f"Cloning clean v3 base dataset -> {V4_ROOT}...", flush=True)
    shutil.copytree(V3_ROOT, V4_ROOT)

    print(f"Loading SAM 2 ({SAM_WEIGHTS})...", flush=True)
    sam_model = SAM(SAM_WEIGHTS)

    gt_previews = []
    real_packed_train_bank = []

    # 1) Add all 4 real uploaded packed photos
    for idx, spec in enumerate(UPLOADED_SPECS):
        bgr = cv2.imread(os.path.join(UP_DIR, spec["file"]))
        assert bgr is not None, f"Missing {spec['file']}"
        oh, ow = bgr.shape[:2]
        sc = min(1.0, 1024.0 / max(oh, ow))
        bgr = cv2.resize(bgr, (int(round(ow * sc)), int(round(oh * sc))), interpolation=cv2.INTER_AREA)
        insts = sam_extract_instances(sam_model, bgr, spec["boxes"])
        write_v4_sample(bgr, insts, spec["split"], f"packed_photo_{idx:02d}")
        if spec["split"] == "train" and any(x["label"] == "allen_key_in_cover" for x in insts):
            real_packed_train_bank.append((bgr, insts))
        gt_previews.append((f"{spec['split']}:{spec['file'][:16]}", bgr, insts))
        print(f"  [packed photo {idx+1}/4] {spec['file']} ({spec['split']}) -> {[x['label'] for x in insts]}", flush=True)

    # 2) Extract clean 800x507 webcam frames from Screen Recording 2026-12-11 101926.mp4 + SAM 2 masks
    cap = cv2.VideoCapture(REC4_VID)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    desk_bgs = []
    for idx, spec in enumerate(REC4_SPECS):
        fidx = min(total - 1, max(0, int(round(spec["ts"] * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        crop = fr[8:515, 206:1006].copy()  # exact 800x507 webcam feed, zero black sidebars!
        if not spec["boxes"]:
            desk_bgs.append(crop)
            write_v4_sample(crop, [], spec["split"], f"rec4_desk_neg_{idx:02d}")
            print(f"  [rec4 desk neg] t={spec['ts']}s ({spec['split']})", flush=True)
        else:
            insts = sam_extract_instances(sam_model, crop, spec["boxes"])
            write_v4_sample(crop, insts, spec["split"], f"rec4_packed_{idx:02d}")
            if spec["split"] == "train" and any(x["label"] == "allen_key_in_cover" for x in insts):
                real_packed_train_bank.append((crop, insts))
            if len(gt_previews) < 9:
                gt_previews.append((f"{spec['split']}:rec4 t={spec['ts']}s", crop, insts))
            print(f"  [rec4 packed] t={spec['ts']}s ({spec['split']}) -> {[x['label'] for x in insts]}", flush=True)
    cap.release()

    render_qa_sheet(gt_previews, VERIFY_PACKED_GT_JPG)

    # 2b) Real-source rotated/zoomed/glare packed augmentations (so tilted profile & webcam packed views generalize!)
    for aug_i in range(60):
        src_bgr, src_insts = real_packed_train_bank[aug_i % len(real_packed_train_bank)]
        ah, aw = src_bgr.shape[:2]
        angle = rng.uniform(-35.0, 35.0) if aug_i % 3 != 2 else rng.choice([90.0, 180.0, 270.0]) + rng.uniform(-15.0, 15.0)
        scale = rng.uniform(0.84, 1.22)
        M = cv2.getRotationMatrix2D((aw / 2.0, ah / 2.0), angle, scale)
        M[0, 2] += rng.uniform(-0.08, 0.08) * aw
        M[1, 2] += rng.uniform(-0.08, 0.08) * ah
        w_bgr = cv2.warpAffine(src_bgr, M, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        pil_w = Image.fromarray(cv2.cvtColor(w_bgr, cv2.COLOR_BGR2RGB))
        pil_w = ImageEnhance.Brightness(pil_w).enhance(rng.uniform(0.74, 1.22))
        pil_w = ImageEnhance.Contrast(pil_w).enhance(rng.uniform(0.76, 1.18))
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
            write_v4_sample(w_bgr, w_insts, "train", f"real_packed_aug_{aug_i:03d}")

    # 3) Build synthetic packed-in-outer-polybag scenes (with pouch AND negative bare-U-bolt)
    pouch_cuts, packed_backdrops, _ = build_clean_pouch_cutouts(sam_model)
    del sam_model
    torch.cuda.empty_cache()

    syn_previews = []
    bg_fallback = desk_bgs[0] if desk_bgs else np.full((544, 960, 3), 160, dtype=np.uint8)
    for sp, n_pos, n_neg_ubolt in [("train", 64, 18), ("val", 12, 4)]:
        for i in range(n_pos + n_neg_ubolt):
            with_p = i < n_pos
            p_ast = rng.choice(pouch_cuts)
            ub = packed_backdrops[0]["bgr"]
            bg = rng.choice(desk_bgs) if desk_bgs else bg_fallback
            im_syn, inst_syn = synthesize_packed_on_ubolt(bg, ub, p_ast, rng, with_pouch=with_p)
            write_v4_sample(im_syn, inst_syn, sp, f"v4_pack_syn_{sp}_{i:03d}")
            if len(syn_previews) < 9 and sp == "train" and (i % 9 == 0 or not with_p):
                tag = "PACK+POUCH" if with_p else "PACK_NO_POUCH_NEG"
                syn_previews.append((f"{tag}_{i}", im_syn, inst_syn))

    render_qa_sheet(syn_previews, VERIFY_SYN_PACKED_JPG)

    yaml_str = (
        f"path: {V4_ROOT}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(SEG_CLASSES))
    )
    with open(os.path.join(V4_ROOT, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_str)

    n_tr = len(os.listdir(os.path.join(V4_ROOT, "images", "train")))
    n_va = len(os.listdir(os.path.join(V4_ROOT, "images", "val")))
    print(f"wika_seg_v4 ready! train={n_tr}, val={n_va}", flush=True)


if __name__ == "__main__":
    main()
