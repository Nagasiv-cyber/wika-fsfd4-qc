"""
build_v2_guided_seg_dataset.py - Builds the 7-class Pure Instance Segmentation dataset
from the 45 WIKA FSFD photos + clean overhead webcam backgrounds for the 4-stage 30s QC flow:

Classes:
  0: flow_detector       (WIKA flow detector red housing / unit)
  1: allen_key_in_cover  (Allen key properly sealed inside cover pouch -> Stage 2 PASS)
  2: empty_cover_only    (Cover pouch WITHOUT allen key -> Stage 2 REJECT)
  3: loose_allen_key     (Loose allen key NOT inside cover -> Stage 2 REJECT)
  4: manual              (WIKA operating instructions manual -> Stage 3 PASS)
  5: front_plate         (Silver metallic WIKA FSFD 4 front rating plate -> Stage 4 PASS)
  6: cable_tie_tag       (Black cable tie tag)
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
from PIL import Image, ImageEnhance
from ultralytics import SAM

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
GT_JSON = os.path.join(PROJECT_DIR, "data", "verified_annotations.json")
REC2_VIDEO = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_2/Screen Recording 2026-12-10 151721.mp4"

SEG_ROOT = "/home/adminstrator/datasets/wika_seg_v2"
VERIFY_JPG = os.path.join(PROJECT_DIR, "data", "seg_v2_verify_sheet.jpg")

SEG_CLASSES = [
    "flow_detector",
    "allen_key_in_cover",
    "empty_cover_only",
    "loose_allen_key",
    "manual",
    "front_plate",
    "cable_tie_tag",
]
CLS_TO_ID = {c: i for i, c in enumerate(SEG_CLASSES)}
COLORS_BGR = [
    (68, 68, 239),    # 0: flow_detector (Red)
    (129, 185, 16),   # 1: allen_key_in_cover (Emerald Green)
    (40, 90, 250),    # 2: empty_cover_only (Warning Orange-Red)
    (0, 190, 255),    # 3: loose_allen_key (Amber)
    (212, 182, 6),    # 4: manual (Cyan)
    (246, 130, 59),   # 5: front_plate (Royal Blue)
    (247, 85, 168),   # 6: cable_tie_tag (Purple)
]


def remap_photo_annotations(fname: str, raw_anns: List[Dict]) -> List[Dict]:
    """
    Map each of the 45 verified photo annotations into our 7 high-precision segmentation classes
    so Stage 2 explicitly distinguishes `allen_key_in_cover` vs `empty_cover_only` vs `loose_allen_key`.
    """
    low = fname.lower()
    has_cover = any(a["label"] == "cover_pouch" for a in raw_anns)
    has_key = any(a["label"] == "allen_key" for a in raw_anns)
    is_only_cover = "only cover" in low
    is_only_key = "only allen key" in low
    is_pouch_with_key = ("allen key in cover" in low) or ("full product" in low and has_cover)

    mapped = []
    for a in raw_anns:
        lbl = a["label"]
        nb = a["norm_box"]
        if lbl == "flow_detector_box":
            mapped.append({"label": "flow_detector", "norm_box": nb})
        elif lbl == "rating_plate":
            mapped.append({"label": "front_plate", "norm_box": nb})
        elif lbl == "manual":
            mapped.append({"label": "manual", "norm_box": nb})
        elif lbl == "cable_tie_tag":
            mapped.append({"label": "cable_tie_tag", "norm_box": nb})
        elif lbl == "cover_pouch":
            if is_only_cover:
                mapped.append({"label": "empty_cover_only", "norm_box": nb})
            elif is_pouch_with_key or has_key:
                mapped.append({"label": "allen_key_in_cover", "norm_box": nb})
            else:
                mapped.append({"label": "empty_cover_only", "norm_box": nb})
        elif lbl == "allen_key":
            if is_only_key and not has_cover:
                mapped.append({"label": "loose_allen_key", "norm_box": nb})
            # When allen_key is inside cover_pouch, the whole pouch+key assembly is segmented cleanly
            # as `allen_key_in_cover` (avoiding tiny overlapping duplicate inner-wire confusion!)
    return mapped


def mask_to_yolo_polygon(mask_u8: np.ndarray, min_area: float = 30.0) -> List[float]:
    h, w = mask_u8.shape[:2]
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    max_a = cv2.contourArea(largest)
    if len(contours) > 1:
        keep = [c.reshape(-1, 2) for c in contours if cv2.contourArea(c) >= max_a * 0.20]
        if len(keep) > 1 and max_a < 0.72 * sum(cv2.contourArea(c) for c in contours):
            pts = cv2.convexHull(np.vstack(keep)).reshape(-1, 2)
        else:
            pts = largest.reshape(-1, 2)
    else:
        pts = largest.reshape(-1, 2)

    peri = cv2.arcLength(pts.reshape(-1, 1, 2), True)
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), 0.0035 * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = pts
    coords = []
    for x, y in approx:
        coords.append(round(float(np.clip(x / w, 0.0, 1.0)), 5))
        coords.append(round(float(np.clip(y / h, 0.0, 1.0)), 5))
    return coords


def extract_clean_desk_backgrounds() -> List[np.ndarray]:
    """Extract multiple real clean empty-desk frames from Screen Recording 2 (0.0s, 25.0s, 43.7s, 106.0s)."""
    bgs = []
    if os.path.exists(REC2_VIDEO):
        cap = cv2.VideoCapture(REC2_VIDEO)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for ts in (0.1, 25.0, 43.7, 105.8):
            fidx = min(total - 1, int(round(ts * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok:
                continue
            fh, fw = frame.shape[:2]
            # Inner clean webcam area in Recording 2
            crop = frame[int(fh * 0.115):int(fh * 0.985), int(fw * 0.008):int(fw * 0.905)].copy()
            desk = cv2.resize(crop, (1280, 720), interpolation=cv2.INTER_CUBIC)
            # Clean top-left LIVE GPU SEGMENTATION badge
            desk[0:66, 0:255] = cv2.GaussianBlur(desk[80:146, 40:295], (3, 3), 0)
            bgs.append(desk)
        cap.release()

    if not bgs:
        bgs.append(np.full((720, 1280, 3), (155, 165, 175), dtype=np.uint8))
    return bgs


def build_assets(gt_items: List[Dict], sam_model: SAM):
    photo_records = []
    by_category: Dict[str, List[Dict]] = {c: [] for c in SEG_CLASSES}

    for idx, item in enumerate(gt_items, 1):
        fname = item["file"]
        fpath = os.path.join(PHOTOS_DIR, fname)
        bgr = cv2.imread(fpath)
        orig_h, orig_w = bgr.shape[:2]
        if max(orig_h, orig_w) > 1024:
            sc = 1024.0 / max(orig_h, orig_w)
            bgr = cv2.resize(bgr, (int(round(orig_w * sc)), int(round(orig_h * sc))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

        mapped_anns = remap_photo_annotations(fname, item["annotations"])
        inst_masks = []
        for ann in mapped_anns:
            lbl = ann["label"]
            nx1, ny1, nx2, ny2 = ann["norm_box"]
            bbox = [nx1 / 1000.0 * w, ny1 / 1000.0 * h, nx2 / 1000.0 * w, ny2 / 1000.0 * h]

            res_one = sam_model.predict(bgr, bboxes=[bbox], verbose=False)[0]
            if res_one.masks is not None and len(res_one.masks.data) > 0:
                m_u8 = (res_one.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
            else:
                m_u8 = np.zeros((h, w), dtype=np.uint8)

            bx1, by1, bx2, by2 = bbox
            pad_x = max(4, int((bx2 - bx1) * 0.03))
            pad_y = max(4, int((by2 - by1) * 0.03))
            clip = np.zeros_like(m_u8)
            clip[max(0, int(by1)-pad_y):min(h, int(by2)+pad_y), max(0, int(bx1)-pad_x):min(w, int(bx2)+pad_x)] = 255
            m_u8 = cv2.bitwise_and(m_u8, clip)

            box_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            # For transparent plastic pouches (`allen_key_in_cover` and `empty_cover_only`), ensure full pouch rectangle/polygon is solid
            if lbl in ("allen_key_in_cover", "empty_cover_only") and (m_u8 > 0).sum() < 0.65 * box_area:
                m_u8[int(by1):int(by2), int(bx1):int(bx2)] = 255
            elif (m_u8 > 0).sum() < 0.08 * box_area and lbl not in ("loose_allen_key", "cable_tie_tag"):
                m_u8[int(by1):int(by2), int(bx1):int(bx2)] = 255

            inst_masks.append({"label": lbl, "mask": m_u8})

        photo_records.append({"file": fname, "split": item["split"], "bgr": bgr, "instances": inst_masks})

        union_mask = np.zeros((h, w), dtype=np.uint8)
        for im_d in inst_masks:
            union_mask = cv2.bitwise_or(union_mask, im_d["mask"])
        ys, xs = np.where(union_mask > 0)
        if len(xs) > 0:
            ux1, uy1, ux2, uy2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            touches_all = (ux1 <= 3 and uy1 <= 3 and ux2 >= w - 3 and uy2 >= h - 3)
            if not touches_all:
                asset = {
                    "source_file": fname,
                    "split": item["split"],
                    "bgr": bgr[uy1:uy2, ux1:ux2].copy(),
                    "alpha": cv2.GaussianBlur(union_mask[uy1:uy2, ux1:ux2].copy(), (5, 5), 1.1),
                    "instances": [
                        {"label": x["label"], "mask": x["mask"][uy1:uy2, ux1:ux2].copy()}
                        for x in inst_masks
                    ],
                }
                for x in inst_masks:
                    by_category[x["label"]].append(asset)
        print(f"  [{idx:02d}/45] Segmented {fname} -> {[x['label'] for x in inst_masks]}", flush=True)

    return photo_records, by_category


def paste_asset(
    canvas_bgr: np.ndarray,
    asset: Dict,
    target_long_edge: int,
    angle_deg: float,
    center_xy: Tuple[int, int],
    rng: random.Random,
) -> List[Dict]:
    ch, cw = canvas_bgr.shape[:2]
    ah, aw = asset["bgr"].shape[:2]
    scale = target_long_edge / float(max(ah, aw))

    pil_cut = Image.fromarray(cv2.cvtColor(asset["bgr"], cv2.COLOR_BGR2RGB))
    pil_cut = ImageEnhance.Brightness(pil_cut).enhance(rng.uniform(0.84, 1.16))
    pil_cut = ImageEnhance.Contrast(pil_cut).enhance(rng.uniform(0.86, 1.16))
    bgr_src = cv2.cvtColor(np.array(pil_cut), cv2.COLOR_RGB2BGR)

    rad = math.radians(angle_deg)
    cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
    nw = int(math.ceil(aw * scale * cos_a + ah * scale * sin_a)) + 8
    nh = int(math.ceil(aw * scale * sin_a + ah * scale * cos_a)) + 8

    M = cv2.getRotationMatrix2D((aw / 2.0, ah / 2.0), angle_deg, scale)
    M[0, 2] += nw / 2.0 - aw / 2.0
    M[1, 2] += nh / 2.0 - ah / 2.0

    warped_bgr = cv2.warpAffine(bgr_src, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped_alpha = cv2.warpAffine(asset["alpha"], M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)

    x0 = int(round(center_xy[0] - nw / 2.0))
    y0 = int(round(center_xy[1] - nh / 2.0))
    sx1, sy1 = max(0, -x0), max(0, -y0)
    dx1, dy1 = max(0, x0), max(0, y0)
    copy_w = min(nw - sx1, cw - dx1)
    copy_h = min(nh - sy1, ch - dy1)
    if copy_w <= 14 or copy_h <= 14:
        return []

    sh_dx, sh_dy = rng.randint(4, 11), rng.randint(5, 13)
    sdx1, sdy1 = min(cw, dx1 + sh_dx), min(ch, dy1 + sh_dy)
    sw_c, sh_c = min(copy_w, cw - sdx1), min(copy_h, ch - sdy1)
    if sw_c > 0 and sh_c > 0:
        sh_a = cv2.GaussianBlur(warped_alpha[sy1:sy1+sh_c, sx1:sx1+sw_c], (19, 19), 6).astype(np.float32) / 255.0
        canvas_bgr[sdy1:sdy1+sh_c, sdx1:sdx1+sw_c] = (
            canvas_bgr[sdy1:sdy1+sh_c, sdx1:sdx1+sw_c].astype(np.float32) * (1.0 - 0.25 * sh_a[..., None])
        ).astype(np.uint8)

    roi = canvas_bgr[dy1:dy1+copy_h, dx1:dx1+copy_w].astype(np.float32)
    fg = warped_bgr[sy1:sy1+copy_h, sx1:sx1+copy_w].astype(np.float32)
    a = (warped_alpha[sy1:sy1+copy_h, sx1:sx1+copy_w].astype(np.float32) / 255.0)[..., None]
    canvas_bgr[dy1:dy1+copy_h, dx1:dx1+copy_w] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)

    out_insts = []
    for inst in asset["instances"]:
        w_m = cv2.warpAffine(inst["mask"], M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
        full_m = np.zeros((ch, cw), dtype=np.uint8)
        full_m[dy1:dy1+copy_h, dx1:dx1+copy_w] = w_m[sy1:sy1+copy_h, sx1:sx1+copy_w]
        if (full_m > 0).sum() >= 35:
            out_insts.append({"label": inst["label"], "mask": full_m})
    return out_insts


def write_sample(bgr: np.ndarray, instances: List[Dict], split: str, stem: str):
    img_out = os.path.join(SEG_ROOT, "images", split, f"{stem}.jpg")
    lbl_out = os.path.join(SEG_ROOT, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_out, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lines = []
    for inst in instances:
        poly = mask_to_yolo_polygon(inst["mask"])
        if len(poly) >= 6:
            cid = CLS_TO_ID[inst["label"]]
            lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in poly))
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    rng = random.Random(2027)
    np.random.seed(2027)

    if os.path.exists(SEG_ROOT):
        shutil.rmtree(SEG_ROOT)
    for sp in ("train", "val"):
        os.makedirs(os.path.join(SEG_ROOT, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(SEG_ROOT, "labels", sp), exist_ok=True)

    with open(GT_JSON, "r", encoding="utf-8") as f:
        gt_items = json.load(f)

    sam_model = SAM("sam2_b.pt")
    photo_records, by_cat = build_assets(gt_items, sam_model)
    del sam_model
    torch.cuda.empty_cache()

    desk_bgs = extract_clean_desk_backgrounds()
    print(f"Extracted {len(desk_bgs)} clean real webcam desk backgrounds.", flush=True)

    # 1) Save all 45 original photos
    for idx, rec in enumerate(photo_records):
        write_sample(rec["bgr"], rec["instances"], rec["split"], f"orig_{idx:03d}")

    # 2) Balanced single-stage & multi-object overhead/handheld scenes (210 train, 42 val)
    # Ensures high accuracy for EVERY stage shown one-by-one (including close-up handheld & desk scale)
    # AND sharp discrimination between `allen_key_in_cover` vs `empty_cover_only` vs `loose_allen_key`!
    previews = []
    for sp, total_syn in [("train", 210), ("val", 42)]:
        # Build per-class pool (prefer split-matched cutouts when available; for 2-image classes like only_cover,
        # use heavy rotation/scale/photometric domain randomization)
        cat_pools = {}
        for c in SEG_CLASSES:
            matched = [a for a in by_cat[c] if a["split"] == sp]
            cat_pools[c] = matched if matched else by_cat[c]

        for i in range(total_syn):
            bg = rng.choice(desk_bgs).copy()
            if rng.random() < 0.5:
                bg = cv2.flip(bg, 1)
            bg = np.clip(bg.astype(np.float32) * rng.uniform(0.82, 1.15) + rng.randint(-14, 14), 0, 255).astype(np.uint8)

            # 70% single-object guided stage presentation (matching employee showing 1 item at a time!),
            # 30% 2-object desk presentation
            target_cat = SEG_CLASSES[i % len(SEG_CLASSES)]
            chosen = [rng.choice(cat_pools[target_cat])]
            if rng.random() < 0.30:
                c2 = rng.choice(SEG_CLASSES)
                chosen.append(rng.choice(cat_pools[c2]))

            slots = [
                (rng.randint(360, 880), rng.randint(210, 510)),
                (rng.randint(240, 1020), rng.randint(200, 520)),
            ]
            scene_insts: List[Dict] = []
            # Include overhead webcam scale (150-240px), desk scale (240-440px), AND close-up handheld scale (450-670px)
            for oi, asset in enumerate(chosen):
                long_edge = rng.randint(155, 660) if len(chosen) == 1 else rng.randint(175, 430)
                angle = rng.uniform(0.0, 360.0)
                new_insts = paste_asset(bg, asset, long_edge, angle, slots[oi], rng)
                if new_insts:
                    occ = np.zeros(bg.shape[:2], dtype=np.uint8)
                    for ni in new_insts:
                        occ = cv2.bitwise_or(occ, ni["mask"])
                    inv_occ = cv2.bitwise_not(occ)
                    kept = []
                    for prev in scene_insts:
                        rem = cv2.bitwise_and(prev["mask"], inv_occ)
                        if (rem > 0).sum() >= 50:
                            kept.append({"label": prev["label"], "mask": rem})
                    scene_insts = kept + new_insts

            if rng.random() < 0.18:
                bg = cv2.GaussianBlur(bg, (3, 3), 0)

            write_sample(bg, scene_insts, sp, f"stage_syn_{sp}_{i:03d}")
            if len(previews) < 9 and sp == "train" and i % 15 == 0:
                previews.append((bg.copy(), scene_insts))

    # 3) 34 Empty-desk hard negatives (28 train, 6 val)
    for sp, cnt in [("train", 28), ("val", 6)]:
        for i in range(cnt):
            bg = rng.choice(desk_bgs).copy()
            if rng.random() < 0.5:
                bg = cv2.flip(bg, 1)
            ch, cw = bg.shape[:2]
            cx1, cy1 = rng.randint(0, 100), rng.randint(0, 70)
            cx2, cy2 = cw - rng.randint(0, 100), ch - rng.randint(0, 70)
            bg = cv2.resize(bg[cy1:cy2, cx1:cx2], (1280, 720))
            bg = np.clip(bg.astype(np.float32) * rng.uniform(0.76, 1.18) + rng.randint(-16, 16), 0, 255).astype(np.uint8)
            write_sample(bg, [], sp, f"empty_desk_{sp}_{i:03d}")

    yaml_str = (
        f"path: {SEG_ROOT}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(SEG_CLASSES))
    )
    with open(os.path.join(SEG_ROOT, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_str)

    # Render pure-mask (NO BOXES!) verification sheet
    sheet = np.zeros((3 * 340, 3 * 520, 3), dtype=np.uint8)
    for idx, (im, insts) in enumerate(previews[:9]):
        vis = im.copy()
        ov = vis.copy()
        for inst in insts:
            col = COLORS_BGR[CLS_TO_ID[inst["label"]]]
            ov[inst["mask"] > 0] = col
            cnts, _ = cv2.findContours(inst["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 3)
        vis = cv2.addWeighted(ov, 0.38, vis, 0.62, 0)
        for inst in insts:
            ys, xs = np.where(inst["mask"] > 0)
            if len(xs) > 0:
                cx, cy = int(xs.mean()), int(ys.mean())
                cv2.putText(vis, inst["label"], (max(10, cx - 60), cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        r, c = idx // 3, idx % 3
        rsz = cv2.resize(vis, (504, 284))
        sheet[r*340+28:r*340+312, c*520+8:c*520+512] = rsz
    cv2.imwrite(VERIFY_JPG, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print("7-Class Pure Segmentation Dataset Ready! Saved:", VERIFY_JPG, flush=True)


if __name__ == "__main__":
    main()
