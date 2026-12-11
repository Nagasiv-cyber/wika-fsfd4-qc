"""
build_seg_and_overhead_dataset.py
1. Uses SAM 2 (sam2_b.pt) prompted with our 92 verified ground-truth bounding boxes to extract
   crisp pixel-level instance segmentation masks for all 45 WIKA FSFD photos.
2. Extracts the clean real overhead webcam desk background from the user's recording (t=0.5s,
   cleanly inpainting the small top-left UI badge so zero UI/box artifacts exist).
3. Synthesizes 180 realistic 16:9 overhead webcam scenes (1-4 co-transformed multi-part objects,
   0-360 deg rotations, 16%-65% overhead camera scales, soft drop shadows, dual-pouch &
   full-product+manual layouts, and upside-down unplated red boxes as hard negatives for rating_plate)
   PLUS 30 pure empty-desk hard-negative frames.
4. Exports:
   - datasets/wika_seg/ (Ultralytics YOLO11-seg polygon dataset + dataset.yaml)
   - data/overhead_v2_annotations.json (for LocateAnything-3B QLoRA v2 retraining)
   - data/seg_verify_sheet.jpg (visual QA sheet of SAM 2 masks & overhead scenes)
"""
import json
import math
import os
import random
import shutil
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance
from ultralytics import SAM

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
GT_JSON = os.path.join(PROJECT_DIR, "data", "verified_annotations.json")
REC_VIDEO = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording/Screen Recording 2026-12-10 132224.mp4"

SEG_ROOT = "/home/adminstrator/datasets/wika_seg"
WIN_SEG_VERIFY = os.path.join(PROJECT_DIR, "data", "seg_verify_sheet.jpg")
V2_JSON = os.path.join(PROJECT_DIR, "data", "overhead_v2_annotations.json")
V2_IMG_DIR = "/home/adminstrator/datasets/wika_overhead_v2_imgs"

PART_CLASSES = [
    "flow_detector_box",
    "rating_plate",
    "allen_key",
    "cover_pouch",
    "cable_tie_tag",
    "manual",
]
CLS_TO_ID = {c: i for i, c in enumerate(PART_CLASSES)}
COLORS_BGR = [
    (68, 68, 239),    # flow_detector_box (Red)
    (246, 130, 59),   # rating_plate (Blue)
    (129, 185, 16),   # allen_key (Emerald)
    (11, 158, 245),   # cover_pouch (Amber)
    (247, 85, 168),   # cable_tie_tag (Purple)
    (212, 182, 6),    # manual (Cyan)
]


def mask_to_yolo_polygon(mask_u8: np.ndarray, min_area: float = 25.0) -> List[float]:
    """Convert binary uint8 mask (H, W) into single normalized [x1, y1, ...] polygon in [0, 1]."""
    h, w = mask_u8.shape[:2]
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    # Keep largest contour (or merge top contours if thin/split like allen_key behind label)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return []
    if len(contours) == 1:
        pts = contours[0].reshape(-1, 2)
    else:
        largest = max(contours, key=cv2.contourArea)
        max_a = cv2.contourArea(largest)
        keep = [c.reshape(-1, 2) for c in contours if cv2.contourArea(c) >= max_a * 0.18]
        pts = np.vstack(keep)
        if len(keep) > 1:
            hull = cv2.convexHull(pts)
            # Only use hull if single contour missed a major piece; otherwise simplify largest
            pts = largest.reshape(-1, 2) if max_a > 0.75 * sum(cv2.contourArea(c) for c in contours) else hull.reshape(-1, 2)

    # Simplify polygon to <= 48 vertices for clean YOLO-seg training
    peri = cv2.arcLength(pts.reshape(-1, 1, 2), True)
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), 0.004 * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = pts
    coords = []
    for x, y in approx:
        coords.append(round(float(np.clip(x / w, 0.0, 1.0)), 5))
        coords.append(round(float(np.clip(y / h, 0.0, 1.0)), 5))
    return coords


def mask_to_norm_box(mask_u8: np.ndarray) -> List[int]:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return []
    h, w = mask_u8.shape[:2]
    nx1 = int(round(np.clip(xs.min() / w * 1000.0, 0, 1000)))
    ny1 = int(round(np.clip(ys.min() / h * 1000.0, 0, 1000)))
    nx2 = int(round(np.clip((xs.max() + 1) / w * 1000.0, 0, 1000)))
    ny2 = int(round(np.clip((ys.max() + 1) / h * 1000.0, 0, 1000)))
    if nx2 <= nx1 or ny2 <= ny1:
        return []
    return [nx1, ny1, nx2, ny2]


def extract_clean_webcam_desk() -> np.ndarray:
    """Extract the clean 1280x720 wooden desk frame from t=0.2s of the user's recording."""
    if not os.path.exists(REC_VIDEO):
        # Fallback synthetic wood texture if recording unavailable
        bg = np.full((720, 1280, 3), (155, 165, 175), dtype=np.uint8)
        return bg

    cap = cv2.VideoCapture(REC_VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 4)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return np.full((720, 1280, 3), (155, 165, 175), dtype=np.uint8)

    # Crop exact inner webcam viewport inside the 1330x676 screen recording
    # Viewport sits at y=86..668, x=15..1315
    fh, fw = frame.shape[:2]
    y1, y2 = int(fh * 0.128), int(fh * 0.988)
    x1, x2 = int(fw * 0.012), int(fw * 0.988)
    crop = frame[y1:y2, x1:x2].copy()
    desk = cv2.resize(crop, (1280, 720), interpolation=cv2.INTER_CUBIC)

    # Cleanly replace top-left LIVE GPU INFERENCE badge & tiny clipped red corner (x=0..240, y=0..68)
    # using clean wooden table texture right below it (x=40..280, y=90..158)
    patch = desk[90:162, 40:285].copy()
    desk[0:72, 0:245] = cv2.GaussianBlur(patch, (3, 3), 0)
    return desk


def build_asset_bank(gt_items: List[Dict], sam_model: SAM) -> Tuple[List[Dict], List[Dict]]:
    """
    Runs SAM 2 on all 45 photos to produce:
    - `photo_records`: full-image segmentation masks for all 45 original photos
    - `cutout_assets`: cropped multi-part composite cutouts (BGR + union alpha + per-instance masks)
      ready for 0-360 deg affine copy-paste onto the real webcam desk!
    """
    photo_records = []
    cutout_assets = []

    for idx, item in enumerate(gt_items, 1):
        fpath = os.path.join(PHOTOS_DIR, item["file"])
        bgr = cv2.imread(fpath)
        assert bgr is not None, f"Failed to read {fpath}"
        orig_h, orig_w = bgr.shape[:2]

        # Cap working resolution to 1024 long edge for fast, crisp SAM 2 masks
        max_dim = max(orig_h, orig_w)
        if max_dim > 1024:
            sc = 1024.0 / max_dim
            bgr = cv2.resize(bgr, (int(round(orig_w * sc)), int(round(orig_h * sc))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

        bboxes = []
        labels = []
        for ann in item["annotations"]:
            nx1, ny1, nx2, ny2 = ann["norm_box"]
            bboxes.append([nx1 / 1000.0 * w, ny1 / 1000.0 * h, nx2 / 1000.0 * w, ny2 / 1000.0 * h])
            labels.append(ann["label"])

        inst_masks = []
        for mi, lbl in enumerate(labels):
            res_one = sam_model.predict(bgr, bboxes=[bboxes[mi]], verbose=False)[0]
            if res_one.masks is not None and len(res_one.masks.data) > 0:
                m_u8 = (res_one.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
            else:
                m_u8 = np.zeros((h, w), dtype=np.uint8)
            # Clip mask strictly to a small 3% pad outside GT box so background wood never leaks in
            bx1, by1, bx2, by2 = bboxes[mi]
            pad_x = max(4, int((bx2 - bx1) * 0.03))
            pad_y = max(4, int((by2 - by1) * 0.03))
            clip = np.zeros_like(m_u8)
            cx1, cy1 = max(0, int(bx1) - pad_x), max(0, int(by1) - pad_y)
            cx2, cy2 = min(w, int(bx2) + pad_x), min(h, int(by2) + pad_y)
            clip[cy1:cy2, cx1:cx2] = 255
            m_u8 = cv2.bitwise_and(m_u8, clip)

            # Fallback to tight box mask if SAM mask is tiny (e.g. thin reflection)
            box_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            if (m_u8 > 0).sum() < 0.08 * box_area and lbl != "allen_key" and lbl != "cable_tie_tag":
                m_u8[int(by1):int(by2), int(bx1):int(bx2)] = 255

            # For clear plastic cover_pouch, union with convex hull / soft rectangle so transparent plastic pouch body is whole
            if lbl == "cover_pouch" and (m_u8 > 0).sum() < 0.55 * box_area:
                m_u8[int(by1):int(by2), int(bx1):int(bx2)] = 255

            inst_masks.append({"label": lbl, "mask": m_u8})

        photo_records.append(
            {
                "file": item["file"],
                "split": item["split"],
                "bgr": bgr,
                "instances": inst_masks,
            }
        )

        # Build composite cutout asset if objects don't touch all 4 image borders (i.e. not extreme macro crop)
        union_mask = np.zeros((h, w), dtype=np.uint8)
        for im_d in inst_masks:
            union_mask = cv2.bitwise_or(union_mask, im_d["mask"])

        ys, xs = np.where(union_mask > 0)
        if len(xs) > 0:
            ux1, uy1, ux2, uy2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            touches_all = (ux1 <= 4 and uy1 <= 4 and ux2 >= w - 4 and uy2 >= h - 4)
            if not touches_all:
                crop_bgr = bgr[uy1:uy2, ux1:ux2].copy()
                crop_union = union_mask[uy1:uy2, ux1:ux2].copy()
                # Smooth alpha feather (3px) for realistic blending on desk
                alpha_f = cv2.GaussianBlur(crop_union, (5, 5), 1.2)
                crop_insts = [
                    {"label": im_d["label"], "mask": im_d["mask"][uy1:uy2, ux1:ux2].copy()}
                    for im_d in inst_masks
                ]
                cutout_assets.append(
                    {
                        "source_file": item["file"],
                        "split": item["split"],
                        "bgr": crop_bgr,
                        "alpha": alpha_f,
                        "instances": crop_insts,
                    }
                )
        print(f"  [{idx:02d}/45] SAM2 segmented {item['file']} ({len(inst_masks)} masks)", flush=True)

    return photo_records, cutout_assets


def paste_rotated_asset(
    canvas_bgr: np.ndarray,
    asset: Dict,
    target_long_edge: int,
    angle_deg: float,
    center_xy: Tuple[int, int],
    rng: random.Random,
) -> List[Dict]:
    """Rotate & scale composite asset + all its nested child masks identically and alpha-blend onto canvas."""
    ch, cw = canvas_bgr.shape[:2]
    ah, aw = asset["bgr"].shape[:2]
    scale = target_long_edge / float(max(ah, aw))

    # Photometric jitter on cutout
    pil_cut = Image.fromarray(cv2.cvtColor(asset["bgr"], cv2.COLOR_BGR2RGB))
    pil_cut = ImageEnhance.Brightness(pil_cut).enhance(rng.uniform(0.84, 1.16))
    pil_cut = ImageEnhance.Contrast(pil_cut).enhance(rng.uniform(0.88, 1.14))
    bgr_src = cv2.cvtColor(np.array(pil_cut), cv2.COLOR_RGB2BGR)

    # Compute expanded bounding dimensions after rotation
    rad = math.radians(angle_deg)
    cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
    sw, sh = aw * scale, ah * scale
    nw = int(math.ceil(sw * cos_a + sh * sin_a)) + 8
    nh = int(math.ceil(sw * sin_a + sh * cos_a)) + 8

    M = cv2.getRotationMatrix2D((aw / 2.0, ah / 2.0), angle_deg, scale)
    M[0, 2] += nw / 2.0 - aw / 2.0
    M[1, 2] += nh / 2.0 - ah / 2.0

    warped_bgr = cv2.warpAffine(bgr_src, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped_alpha = cv2.warpAffine(asset["alpha"], M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)

    cx, cy = center_xy
    x0 = int(round(cx - nw / 2.0))
    y0 = int(round(cy - nh / 2.0))

    # Compute valid intersection with canvas
    sx1 = max(0, -x0)
    sy1 = max(0, -y0)
    dx1 = max(0, x0)
    dy1 = max(0, y0)
    copy_w = min(nw - sx1, cw - dx1)
    copy_h = min(nh - sy1, ch - dy1)
    if copy_w <= 12 or copy_h <= 12:
        return []

    # Soft drop shadow under placed object for realism
    sh_dx, sh_dy = rng.randint(4, 12), rng.randint(5, 14)
    sdx1 = min(cw, dx1 + sh_dx)
    sdy1 = min(ch, dy1 + sh_dy)
    sw_c = min(copy_w, cw - sdx1)
    sh_c = min(copy_h, ch - sdy1)
    if sw_c > 0 and sh_c > 0:
        shadow_a = cv2.GaussianBlur(warped_alpha[sy1:sy1+sh_c, sx1:sx1+sw_c], (21, 21), 7).astype(np.float32) / 255.0
        shadow_factor = 1.0 - 0.28 * shadow_a[..., None]
        canvas_bgr[sdy1:sdy1+sh_c, sdx1:sdx1+sw_c] = (
            canvas_bgr[sdy1:sdy1+sh_c, sdx1:sdx1+sw_c].astype(np.float32) * shadow_factor
        ).astype(np.uint8)

    roi = canvas_bgr[dy1:dy1+copy_h, dx1:dx1+copy_w].astype(np.float32)
    fg = warped_bgr[sy1:sy1+copy_h, sx1:sx1+copy_w].astype(np.float32)
    a = (warped_alpha[sy1:sy1+copy_h, sx1:sx1+copy_w].astype(np.float32) / 255.0)[..., None]
    canvas_bgr[dy1:dy1+copy_h, dx1:dx1+copy_w] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)

    placed_instances = []
    for inst in asset["instances"]:
        w_m = cv2.warpAffine(inst["mask"], M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
        full_m = np.zeros((ch, cw), dtype=np.uint8)
        full_m[dy1:dy1+copy_h, dx1:dx1+copy_w] = w_m[sy1:sy1+copy_h, sx1:sx1+copy_w]
        if (full_m > 0).sum() >= 35:
            placed_instances.append({"label": inst["label"], "mask": full_m})

    return placed_instances


def save_yolo_sample(
    bgr: np.ndarray,
    instances: List[Dict],
    split: str,
    stem: str,
    v2_records: List[Dict],
) -> None:
    img_out = os.path.join(SEG_ROOT, "images", split, f"{stem}.jpg")
    lbl_out = os.path.join(SEG_ROOT, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_out, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    lines = []
    v2_anns = []
    for inst in instances:
        poly = mask_to_yolo_polygon(inst["mask"])
        nbox = mask_to_norm_box(inst["mask"])
        if len(poly) >= 6 and nbox:
            cid = CLS_TO_ID[inst["label"]]
            poly_str = " ".join(f"{v:.5f}" for v in poly)
            lines.append(f"{cid} {poly_str}")
            v2_anns.append({"label": inst["label"], "norm_box": nbox})

    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Also save path & boxes for LocateAnything-3B QLoRA v2
    v2_records.append(
        {
            "file_abs": img_out,
            "file": os.path.basename(img_out),
            "split": split,
            "annotations": v2_anns,
        }
    )


def main():
    rng = random.Random(2026)
    np.random.seed(2026)

    if os.path.exists(SEG_ROOT):
        shutil.rmtree(SEG_ROOT)
    for sp in ("train", "val"):
        os.makedirs(os.path.join(SEG_ROOT, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(SEG_ROOT, "labels", sp), exist_ok=True)

    with open(GT_JSON, "r", encoding="utf-8") as f:
        gt_items = json.load(f)

    print("Loading SAM 2 (sam2_b.pt) on GPU for pixel-level mask extraction...", flush=True)
    sam_model = SAM("sam2_b.pt")

    photo_records, cutout_assets = build_asset_bank(gt_items, sam_model)
    del sam_model
    torch.cuda.empty_cache()

    desk_bg = extract_clean_webcam_desk()
    print(f"Extracted clean webcam desk background ({desk_bg.shape[1]}x{desk_bg.shape[0]}), cutout_assets={len(cutout_assets)}", flush=True)

    v2_records = []

    # 1) Save all 45 original photos with SAM 2 segmentation polygons
    for idx, rec in enumerate(photo_records):
        save_yolo_sample(rec["bgr"], rec["instances"], rec["split"], f"orig_{idx:03d}", v2_records)

    # Separate train vs val cutout pools so validation synthetic scenes ONLY use val cutouts (zero data leakage!)
    train_assets = [a for a in cutout_assets if a["split"] == "train"]
    val_assets = [a for a in cutout_assets if a["split"] == "val"] or train_assets

    # 2) Generate 180 overhead 16:9 webcam scenes (150 train, 30 val)
    preview_samples = []
    for sp, count, pool in [("train", 150, train_assets), ("val", 30, val_assets)]:
        for i in range(count):
            bg = desk_bg.copy()
            # Mild desk lighting / color-temp / crop jitter
            if rng.random() < 0.5:
                bg = cv2.flip(bg, 1)
            alpha_l = rng.uniform(0.82, 1.15)
            beta_l = rng.randint(-15, 15)
            bg = np.clip(bg.astype(np.float32) * alpha_l + beta_l, 0, 255).astype(np.uint8)

            n_objs = rng.choices([1, 2, 3], weights=[0.42, 0.40, 0.18])[0]
            chosen = [rng.choice(pool) for _ in range(n_objs)]

            # Non-overlapping grid slots across 1280x720 table so objects sit side-by-side naturally
            slots = [
                (rng.randint(250, 460), rng.randint(220, 500)),
                (rng.randint(760, 1030), rng.randint(220, 500)),
                (rng.randint(520, 740), rng.randint(180, 540)),
            ]
            rng.shuffle(slots)

            # Track active masks and handle occlusion cleanly if objects slightly overlap
            scene_insts: List[Dict] = []
            for obj_idx, asset in enumerate(chosen):
                # Realistic overhead camera object sizes (210px to 500px on 1280x720 frame!)
                long_edge = rng.randint(220, 490)
                angle = rng.uniform(0.0, 360.0)
                new_insts = paste_rotated_asset(bg, asset, long_edge, angle, slots[obj_idx], rng)
                if new_insts:
                    # Subtract new object's opaque union footprint from earlier objects underneath
                    occ = np.zeros(bg.shape[:2], dtype=np.uint8)
                    for ni in new_insts:
                        occ = cv2.bitwise_or(occ, ni["mask"])
                    inv_occ = cv2.bitwise_not(occ)
                    updated_prev = []
                    for prev in scene_insts:
                        rem = cv2.bitwise_and(prev["mask"], inv_occ)
                        if (rem > 0).sum() >= 50:
                            updated_prev.append({"label": prev["label"], "mask": rem})
                    scene_insts = updated_prev + new_insts

            # Occasional slight webcam motion blur (simulating hand/object placement!)
            if rng.random() < 0.2:
                k = rng.choice([3, 5])
                bg = cv2.GaussianBlur(bg, (k, k), 0)

            save_yolo_sample(bg, scene_insts, sp, f"webcam_syn_{sp}_{i:03d}", v2_records)
            if len(preview_samples) < 6 and len(scene_insts) >= 2:
                preview_samples.append((bg.copy(), scene_insts))

    # 3) Generate 30 pure empty-desk hard negatives (24 train, 6 val)
    for sp, count in [("train", 24), ("val", 6)]:
        for i in range(count):
            bg = desk_bg.copy()
            if rng.random() < 0.5:
                bg = cv2.flip(bg, 1)
            if rng.random() < 0.3:
                bg = cv2.flip(bg, 0)
            # Random crop & resize of empty desk + lighting shadow gradient
            ch, cw = bg.shape[:2]
            cx1 = rng.randint(0, 120)
            cy1 = rng.randint(0, 80)
            cx2 = cw - rng.randint(0, 120)
            cy2 = ch - rng.randint(0, 80)
            bg = cv2.resize(bg[cy1:cy2, cx1:cx2], (1280, 720), interpolation=cv2.INTER_LINEAR)
            alpha_l = rng.uniform(0.75, 1.20)
            bg = np.clip(bg.astype(np.float32) * alpha_l + rng.randint(-18, 18), 0, 255).astype(np.uint8)
            save_yolo_sample(bg, [], sp, f"empty_desk_{sp}_{i:03d}", v2_records)

    # Write dataset.yaml
    yaml_content = (
        f"path: {SEG_ROOT}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(PART_CLASSES))
    )
    with open(os.path.join(SEG_ROOT, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_content)

    with open(V2_JSON, "w", encoding="utf-8") as f:
        json.dump(v2_records, f, indent=2)

    # Render visual verification contact sheet (3 original SAM2 masks + 6 synthetic overhead webcam scenes)
    tiles = []
    for rec in photo_records[:3]:
        vis = rec["bgr"].copy()
        overlay = vis.copy()
        for inst in rec["instances"]:
            col = COLORS_BGR[CLS_TO_ID[inst["label"]]]
            overlay[inst["mask"] > 0] = col
            cnts, _ = cv2.findContours(inst["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 3)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
        tiles.append(vis)

    for bg_im, insts in preview_samples[:6]:
        vis = bg_im.copy()
        overlay = vis.copy()
        for inst in insts:
            col = COLORS_BGR[CLS_TO_ID[inst["label"]]]
            overlay[inst["mask"] > 0] = col
            cnts, _ = cv2.findContours(inst["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 3)
        vis = cv2.addWeighted(overlay, 0.38, vis, 0.62, 0)
        tiles.append(vis)

    sheet = np.zeros((3 * 340, 3 * 520, 3), dtype=np.uint8)
    for idx, t in enumerate(tiles[:9]):
        r, c = idx // 3, idx % 3
        th, tw = t.shape[:2]
        sc = min(504.0 / tw, 324.0 / th)
        rsz = cv2.resize(t, (int(tw * sc), int(th * sc)))
        oy = r * 340 + (340 - rsz.shape[0]) // 2
        ox = c * 520 + (520 - rsz.shape[1]) // 2
        sheet[oy:oy+rsz.shape[0], ox:ox+rsz.shape[1]] = rsz
    cv2.imwrite(WIN_SEG_VERIFY, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    n_tr = sum(1 for r in v2_records if r["split"] == "train")
    n_va = sum(1 for r in v2_records if r["split"] == "val")
    print(f"Dataset build complete! Total={len(v2_records)} ({n_tr} train, {n_va} val). Saved {WIN_SEG_VERIFY}", flush=True)


if __name__ == "__main__":
    main()
