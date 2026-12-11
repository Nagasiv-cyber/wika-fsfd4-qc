"""
build_v6_allen_key_cover_dataset.py - Extends `wika_seg_v5` into `/home/adminstrator/datasets/wika_seg_v6`
specifically to eliminate `empty_cover_only` ("only cover") false approvals on `allen_key_in_cover`:
  1. Uses SAM 2 cutouts from `Downloads/photos` (`only cover.jpeg`, `only cover (2).jpeg` vs
     all 6 `allen key in cover*.jpeg` photos) using exact boxes from `data/verified_annotations.json`.
  2. Generates balanced webcam-distance, perspective-tilted, rotated, glare/blur-degraded
     `empty_cover_only` vs `allen_key_in_cover` desk scenes (`wf=0.11..0.44`) on real desk/cubicle backgrounds.
  3. Generates packed-bag `empty_cover_only` scenes by naturally compositing `only cover (2)`/`only cover`
     over packed `flow_detector` & `manual` units (WITHOUT any Allen key!), so the model NEVER blindly
     approves any yellow CAUTION pouch near a flow detector when no Allen key is inside.
Saves QA sheet to `data/seg_v6_allen_key_gt_sheet.jpg`.
"""
import json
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

V5_ROOT = "/home/adminstrator/datasets/wika_seg_v5"
V6_ROOT = "/home/adminstrator/datasets/wika_seg_v6"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
GT_JSON = os.path.join(PROJECT_DIR, "data", "verified_annotations.json")
REC3_CLEAN_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_3/clean_open_negatives"
UP_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded"
SAM_WEIGHTS = "/home/adminstrator/yolo_runs/sam2_b.pt"
if not os.path.isfile(SAM_WEIGHTS):
    SAM_WEIGHTS = "sam2_b.pt"

VERIFY_V6_GT_JPG = os.path.join(PROJECT_DIR, "data", "seg_v6_allen_key_gt_sheet.jpg")

EMPTY_COVER_FILES = [
    "only cover.jpeg",
    "only cover (2).jpeg",
]
FILLED_COVER_FILES = [
    "allen key in cover.jpeg",
    "allen key in cover (2).jpeg",
    "allen key in cover (3).jpeg",
    "allen key in cover (4).jpeg",
    "allen key in cover without tag.jpeg",
    "allen key in cover without tag (2).jpeg",
]


def write_sample(img_bgr: np.ndarray, instances: List[Dict], split: str, stem: str) -> None:
    img_out = os.path.join(V6_ROOT, "images", split, f"{stem}.jpg")
    lbl_out = os.path.join(V6_ROOT, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_out, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    lines = []
    for inst in instances:
        poly = mask_to_smooth_yolo_polygon(inst["mask"], inst["label"])
        if len(poly) >= 6:
            cid = CLS_TO_ID[inst["label"]]
            lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in poly))
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def extract_pouch_cutout(sam_model: SAM, bgr: np.ndarray, norm_box: List[float], lbl: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return tightly cropped (bgr_crop, alpha_u8) for a pouch via SAM 2."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = norm_box
    px1 = max(2, min(w - 2, int(round(x1 / 1000.0 * w))))
    py1 = max(2, min(h - 2, int(round(y1 / 1000.0 * h))))
    px2 = max(px1 + 8, min(w - 1, int(round(x2 / 1000.0 * w))))
    py2 = max(py1 + 8, min(h - 1, int(round(y2 / 1000.0 * h))))
    res = sam_model.predict(bgr, bboxes=[[px1, py1, px2, py2]], verbose=False)[0]
    m_u8 = np.zeros((h, w), dtype=np.uint8)
    if res.masks is not None and len(res.masks.data) > 0:
        m_np = res.masks.data[0].cpu().numpy()
        if m_np.shape != (h, w):
            m_np = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_LINEAR)
        m_u8 = ((m_np > 0.5).astype(np.uint8)) * 255
    # Ensure entire pouch box (including transparent ziplock skirt & key) is tightly captured
    reg = regularize_gt_mask(m_u8, lbl, [px1, py1, px2, py2], False)
    if (reg > 0).sum() < 400:
        reg[py1:py2, px1:px2] = 255
    # Gently dilate by 3px and feather edge for seamless background blending
    ys, xs = np.where(reg > 0)
    cx1, cy1, cx2, cy2 = max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6), min(w, int(xs.max()) + 6), min(h, int(ys.max()) + 6)
    crop_bgr = bgr[cy1:cy2, cx1:cx2].copy()
    crop_mask = reg[cy1:cy2, cx1:cx2].copy()
    return crop_bgr, crop_mask


def load_desk_backgrounds(rng: random.Random) -> List[np.ndarray]:
    bgs: List[np.ndarray] = []
    # Clean open/desk backgrounds from Rec3 clean negatives + V5 desk negatives
    if os.path.isdir(REC3_CLEAN_DIR):
        for fn in sorted(os.listdir(REC3_CLEAN_DIR)):
            if fn.lower().endswith(".jpg"):
                im = cv2.imread(os.path.join(REC3_CLEAN_DIR, fn))
                if im is not None:
                    bgs.append(cv2.resize(im, (640, 480)))
    for sp in ("train", "val"):
        lbl_dir = os.path.join(V5_ROOT, "labels", sp)
        img_dir = os.path.join(V5_ROOT, "images", sp)
        for fn in sorted(os.listdir(lbl_dir)):
            if fn.startswith("rec5_desk_neg_") or fn.startswith("rec4_real_"):
                lp = os.path.join(lbl_dir, fn)
                if os.path.getsize(lp) == 0:
                    im = cv2.imread(os.path.join(img_dir, fn.replace(".txt", ".jpg")))
                    if im is not None:
                        bgs.append(cv2.resize(im, (640, 480)))
    # Synthetic beige wood-desk crops from corner strips of only cover photos (tiled smoothly)
    base_im = cv2.imread(os.path.join(PHOTOS_DIR, "only cover.jpeg"))
    if base_im is not None:
        strip = base_im[int(base_im.shape[0] * 0.68):, :].copy()
        desk = cv2.resize(strip, (640, 480), interpolation=cv2.INTER_LINEAR)
        for _ in range(10):
            aug = desk.copy()
            if rng.random() < 0.5:
                aug = cv2.flip(aug, 1)
            gain = rng.uniform(0.84, 1.12)
            aug = np.clip(aug.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            bgs.append(aug)
    assert len(bgs) >= 5, "Expected background images"
    return bgs


def warp_and_composite_pouch(
    bg_bgr: np.ndarray,
    patch_bgr: np.ndarray,
    patch_mask: np.ndarray,
    lbl: str,
    wf: float,
    rng: random.Random,
    center_xy: Tuple[float, float] = None,
    webcam_degrade: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Perspective-warp a pouch cutout, cast subtle ambient shadow, blend seamlessly, and return (out_bgr, mask_u8)."""
    H, W = bg_bgr.shape[:2]
    out = bg_bgr.copy()
    ph0, pw0 = patch_bgr.shape[:2]

    angle = rng.choice([0, 90, 180, 270]) + rng.uniform(-24.0, 24.0)
    # Apply rotation around center with expanded canvas
    rad = np.deg2rad(angle)
    cos_a, sin_a = abs(np.cos(rad)), abs(np.sin(rad))
    rw = int(round(pw0 * cos_a + ph0 * sin_a)) + 8
    rh = int(round(pw0 * sin_a + ph0 * cos_a)) + 8
    M = cv2.getRotationMatrix2D((pw0 / 2.0, ph0 / 2.0), angle, 1.0)
    M[0, 2] += (rw - pw0) / 2.0
    M[1, 2] += (rh - ph0) / 2.0
    rot_bgr = cv2.warpAffine(patch_bgr, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rot_m = cv2.warpAffine(patch_mask, M, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=0)

    # Slight perspective foreshortening simulating tabletop webcam angle
    y_squash = rng.uniform(0.66, 0.96)
    tw = max(24, int(round(W * wf)))
    th = max(24, int(round(tw * (rh / max(1, rw)) * y_squash)))
    tw = min(tw, W - 20)
    th = min(th, H - 20)

    sbgr = cv2.resize(rot_bgr, (tw, th), interpolation=cv2.INTER_AREA if tw < rw else cv2.INTER_LINEAR)
    smask = cv2.resize(rot_m, (tw, th), interpolation=cv2.INTER_NEAREST)

    if rng.random() < 0.70:
        sx = rng.uniform(-0.10, 0.10) * tw
        src_pts = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        dst_pts = np.float32([[max(0, sx), 0], [min(tw, tw - sx), 0], [tw, th], [0, th]])
        Mp = cv2.getPerspectiveTransform(src_pts, dst_pts)
        sbgr = cv2.warpPerspective(sbgr, Mp, (tw, th), borderMode=cv2.BORDER_REPLICATE)
        smask = cv2.warpPerspective(smask, Mp, (tw, th), flags=cv2.INTER_NEAREST, borderValue=0)

    # Color/exposure shift matching webcam room lighting
    pil_p = Image.fromarray(cv2.cvtColor(sbgr, cv2.COLOR_BGR2RGB))
    pil_p = ImageEnhance.Brightness(pil_p).enhance(rng.uniform(0.84, 1.15))
    pil_p = ImageEnhance.Contrast(pil_p).enhance(rng.uniform(0.82, 1.14))
    sbgr = cv2.cvtColor(np.asarray(pil_p), cv2.COLOR_RGB2BGR)

    if webcam_degrade and rng.random() < 0.75:
        sbgr = cv2.GaussianBlur(sbgr, (3, 3), rng.uniform(0.45, 0.85))
        if rng.random() < 0.40:
            sbgr = add_glare_streak(sbgr, rng)

    if center_xy is None:
        cx = int(rng.uniform(0.24, 0.76) * W)
        cy = int(rng.uniform(0.26, 0.78) * H)
    else:
        cx = int(center_xy[0] * W)
        cy = int(center_xy[1] * H)
    x0 = max(6, min(W - tw - 6, cx - tw // 2))
    y0 = max(6, min(H - th - 6, cy - th // 2))

    # Subtle ambient drop shadow under pouch + feathered alpha mask (semi-transparent plastic edges!)
    alpha = cv2.GaussianBlur((smask > 127).astype(np.float32), (7, 7), 1.6)
    alpha_3 = alpha[:, :, None]
    sh_x = min(W - tw, x0 + rng.randint(2, 5))
    sh_y = min(H - th, y0 + rng.randint(3, 6))
    sh_region = out[sh_y:sh_y + th, sh_x:sh_x + tw].astype(np.float32)
    out[sh_y:sh_y + th, sh_x:sh_x + tw] = np.clip(sh_region * (1.0 - 0.14 * alpha_3), 0, 255).astype(np.uint8)

    roi = out[y0:y0 + th, x0:x0 + tw].astype(np.float32)
    blended = sbgr.astype(np.float32) * alpha_3 + roi * (1.0 - alpha_3)
    out[y0:y0 + th, x0:x0 + tw] = np.clip(blended, 0, 255).astype(np.uint8)

    full_mask = np.zeros((H, W), dtype=np.uint8)
    full_mask[y0:y0 + th, x0:x0 + tw] = ((alpha > 0.45).astype(np.uint8)) * 255
    if webcam_degrade and rng.random() < 0.25:
        out = apply_directional_motion_blur(out, rng.choice([3, 5]), rng.uniform(0.0, 180.0))
    return out, full_mask


def main():
    rng = random.Random(2066)
    np.random.seed(2066)

    if os.path.exists(V6_ROOT):
        shutil.rmtree(V6_ROOT)
    print(f"Cloning wika_seg_v5 -> {V6_ROOT}...", flush=True)
    shutil.copytree(V5_ROOT, V6_ROOT)

    with open(GT_JSON, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    by_fn = {item["file"]: item for item in gt_data}

    print(f"Loading SAM 2 ({SAM_WEIGHTS})...", flush=True)
    sam_model = SAM(SAM_WEIGHTS)

    empty_bank = []
    filled_bank = []
    for fn in EMPTY_COVER_FILES:
        bgr = cv2.imread(os.path.join(PHOTOS_DIR, fn))
        anns = by_fn[fn]["annotations"]
        cb = [a["norm_box"] for a in anns if a["label"] == "cover_pouch"][0]
        crop_bgr, crop_m = extract_pouch_cutout(sam_model, bgr, cb, "empty_cover_only")
        empty_bank.append((fn, crop_bgr, crop_m))
        print(f"  [empty cutout] {fn} -> shape {crop_bgr.shape}", flush=True)

    for fn in FILLED_COVER_FILES:
        bgr = cv2.imread(os.path.join(PHOTOS_DIR, fn))
        anns = by_fn[fn]["annotations"]
        cb = [a["norm_box"] for a in anns if a["label"] == "cover_pouch"][0]
        crop_bgr, crop_m = extract_pouch_cutout(sam_model, bgr, cb, "allen_key_in_cover")
        filled_bank.append((fn, crop_bgr, crop_m))
        print(f"  [filled cutout] {fn} -> shape {crop_bgr.shape}", flush=True)

    # Also build packed flow_detector base scenes (WITHOUT any Allen key pouch!)
    packed_bases = []
    for fn, split_pref in [
        (os.path.join(PHOTOS_DIR, "Backside full product view.jpeg"), "both"),
        (os.path.join(PHOTOS_DIR, "box top veiw without plate.jpeg"), "both"),
        (os.path.join(UP_DIR, "media_1796964616368_3f21cf63.jpg"), "both"),
    ]:
        bgr = cv2.imread(fn)
        if bgr is None:
            continue
        oh, ow = bgr.shape[:2]
        sc = min(1.0, 800.0 / max(oh, ow))
        bgr = cv2.resize(bgr, (int(round(ow * sc)), int(round(oh * sc))), interpolation=cv2.INTER_AREA)
        # Check if verified_annotations has flow_detector_box or estimate U-bolt/unit mask via SAM
        bname = os.path.basename(fn)
        fd_insts = []
        if bname in by_fn:
            for a in by_fn[bname]["annotations"]:
                if a["label"] == "flow_detector_box":
                    # get full-frame mask
                    nb = a["norm_box"]
                    H0, W0 = bgr.shape[:2]
                    px1, py1 = int(nb[0]/1000*W0), int(nb[1]/1000*H0)
                    px2, py2 = int(nb[2]/1000*W0), int(nb[3]/1000*H0)
                    r_sam = sam_model.predict(bgr, bboxes=[[px1, py1, px2, py2]], verbose=False)[0]
                    if r_sam.masks is not None and len(r_sam.masks.data) > 0:
                        mn = r_sam.masks.data[0].cpu().numpy()
                        if mn.shape != (H0, W0): mn = cv2.resize(mn, (W0, H0))
                        fm = regularize_gt_mask(((mn > 0.5).astype(np.uint8))*255, "flow_detector", [px1, py1, px2, py2], False)
                        fd_insts.append({"label": "flow_detector", "mask": fm})
        elif bname == "media_1796964616368_3f21cf63.jpg":
            H0, W0 = bgr.shape[:2]
            px1, py1, px2, py2 = int(0.245*W0), int(0.535*H0), int(0.795*W0), int(0.900*H0)
            r_sam = sam_model.predict(bgr, bboxes=[[px1, py1, px2, py2]], verbose=False)[0]
            if r_sam.masks is not None and len(r_sam.masks.data) > 0:
                mn = r_sam.masks.data[0].cpu().numpy()
                if mn.shape != (H0, W0): mn = cv2.resize(mn, (W0, H0))
                fm = regularize_gt_mask(((mn > 0.5).astype(np.uint8))*255, "flow_detector", [px1, py1, px2, py2], False)
                fd_insts.append({"label": "flow_detector", "mask": fm})
        packed_bases.append((bname, bgr, fd_insts))

    del sam_model
    torch.cuda.empty_cache()

    bgs = load_desk_backgrounds(rng)
    qa_previews = []

    # 1) Generate 84 small/medium/oblique webcam desk EMPTY COVERS (70 train + 14 val)
    for split, count in [("train", 70), ("val", 14)]:
        for i in range(count):
            fn, p_bgr, p_m = empty_bank[i % len(empty_bank)]
            bg = bgs[(i * 7 + (0 if split == "train" else 3)) % len(bgs)]
            wf = rng.uniform(0.11, 0.42)
            out_bgr, mask_u8 = warp_and_composite_pouch(bg, p_bgr, p_m, "empty_cover_only", wf, rng, webcam_degrade=True)
            insts = [{"label": "empty_cover_only", "mask": mask_u8}]
            write_sample(out_bgr, insts, split, f"v6_emp_desk_{split}_{i:03d}")
            if len(qa_previews) < 4:
                qa_previews.append((f"{split}:emp_desk wf={wf:.2f}", out_bgr, insts))

    # 2) Generate 48 EMPTY COVERS over PACKED FLOW DETECTOR (38 train + 10 val)
    for split, count in [("train", 38), ("val", 10)]:
        for i in range(count):
            bname, base_bgr, base_insts = packed_bases[i % len(packed_bases)]
            _, p_bgr, p_m = empty_bank[(i + 1) % len(empty_bank)]
            wf = rng.uniform(0.24, 0.46)
            cx = rng.uniform(0.36, 0.64)
            cy = rng.uniform(0.28, 0.56)
            out_bgr, emp_m = warp_and_composite_pouch(
                base_bgr, p_bgr, p_m, "empty_cover_only", wf, rng, center_xy=(cx, cy), webcam_degrade=True
            )
            insts = [{"label": "empty_cover_only", "mask": emp_m}]
            for bi in base_insts:
                clean_fd = cv2.bitwise_and(bi["mask"], cv2.bitwise_not(emp_m))
                if (clean_fd > 0).sum() > 200:
                    insts.append({"label": bi["label"], "mask": clean_fd})
            write_sample(out_bgr, insts, split, f"v6_emp_packed_{split}_{i:03d}")
            if len(qa_previews) < 6 and split == "val":
                qa_previews.append((f"{split}:emp_packed wf={wf:.2f}", out_bgr, insts))

    # 3) Generate 66 matched webcam-scale desk FILLED COVERS (`allen_key_in_cover`: 54 train + 12 val)
    for split, count in [("train", 54), ("val", 12)]:
        for i in range(count):
            fn, p_bgr, p_m = filled_bank[i % len(filled_bank)]
            bg = bgs[(i * 5 + (1 if split == "train" else 4)) % len(bgs)]
            wf = rng.uniform(0.11, 0.42)
            out_bgr, mask_u8 = warp_and_composite_pouch(bg, p_bgr, p_m, "allen_key_in_cover", wf, rng, webcam_degrade=True)
            insts = [{"label": "allen_key_in_cover", "mask": mask_u8}]
            write_sample(out_bgr, insts, split, f"v6_fill_desk_{split}_{i:03d}")
            if len(qa_previews) < 9 and split == "val":
                qa_previews.append((f"{split}:fill_desk wf={wf:.2f}", out_bgr, insts))

    render_qa_sheet(qa_previews, VERIFY_V6_GT_JPG)
    print(f"QA sheet saved -> {VERIFY_V6_GT_JPG}", flush=True)


if __name__ == "__main__":
    main()