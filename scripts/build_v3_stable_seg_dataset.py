"""
build_v3_stable_seg_dataset.py - Builds the Enhanced Smooth & Anti-Open-Noise 7-Class
Instance Segmentation Dataset (/home/adminstrator/datasets/wika_seg_v3) for YOLO11m-Seg v3.

Key v3 Upgrades over v2:
  1. Regularized, Hole-Free, Smooth Ground-Truth Masks from all 45 reference photos:
     - Fills internal specular/plastic-wrap glare holes.
     - Repairs narrow glare concavities on planar/geometric parts (`front_plate`, `manual`,
       `allen_key_in_cover`, `empty_cover_only`, `flow_detector`) while keeping `flow_detector`
       unbroken underneath `front_plate`.
     - Exports smooth Chaikin-regularized equidistant polygons (zero jagged staircase teeth!).
  2. Real Hard-Negative "Open" Frames (100+ overlay-free open room, wall, AC, curtain, operator
     face/shirt/hands, empty desk, and blank/lockscreen phone bezels) mined from clean regions
     of `media_1796910946609_72897e36.mp4` (`screen_recording_3`) + `screen_recording_2` + `rec1`.
  3. High-Realism Multi-Domain Composites (300 train, 48 val) using ONLY clean unoccluded cutouts:
     - Direct physical handheld & desk presentations (12%-85% scale, 0-360 deg rotation, glare,
       motion blur, edge finger grips) over real open-room and desk backgrounds.
     - Smartphone-display presentations with dark bezel + glass reflection glare over open-room
       backgrounds (matching real webcam testing without false-triggering on blank phones).
"""
import json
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

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
GT_JSON = os.path.join(PROJECT_DIR, "data", "verified_annotations.json")

REC1_VIDEO = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording/Screen Recording 2026-12-10 132224.mp4"
REC2_VIDEO = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_2/Screen Recording 2026-12-10 151721.mp4"
REC3_VIDEO = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/.user_uploaded/media_1796910946609_72897e36.mp4"
REC3_CLEAN_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/brain/97965ef7-da83-4251-99a9-34eadfc99900/scratch/screen_recording_3/clean_open_negatives"

SAM_WEIGHTS = "/home/adminstrator/yolo_runs/sam2_b.pt"
if not os.path.isfile(SAM_WEIGHTS):
    SAM_WEIGHTS = "sam2_b.pt"

SEG_ROOT = "/home/adminstrator/datasets/wika_seg_v3"
VERIFY_GT_JPG = os.path.join(PROJECT_DIR, "data", "seg_v3_clean_gt_sheet.jpg")
VERIFY_SYN_JPG = os.path.join(PROJECT_DIR, "data", "seg_v3_syn_neg_sheet.jpg")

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
    (40, 90, 250),    # 2: empty_cover_only (Warning Orange)
    (0, 190, 255),    # 3: loose_allen_key (Amber)
    (212, 182, 6),    # 4: manual (Cyan)
    (246, 130, 59),   # 5: front_plate (Royal Blue)
    (247, 85, 168),   # 6: cable_tie_tag (Purple)
]


def remap_photo_annotations(fname: str, raw_anns: List[Dict]) -> List[Dict]:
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
    return mapped


def resample_closed_contour(pts: np.ndarray, n_pts: int = 64) -> np.ndarray:
    """Resample a closed 2D polygon to `n_pts` equidistant vertices along arc length."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return pts
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(seg_lens.sum())
    if total_len < 1e-3:
        return pts
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total_len, n_pts, endpoint=False)
    out = np.zeros((n_pts, 2), dtype=np.float32)
    out[:, 0] = np.interp(targets, cum, closed[:, 0])
    out[:, 1] = np.interp(targets, cum, closed[:, 1])
    return out


def chaikin_closed(pts: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Closed-loop Chaikin corner-cutting for smooth organic contours without spikes."""
    curr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(curr) < 4:
        return curr
    for _ in range(iterations):
        nxt = np.roll(curr, -1, axis=0)
        q = 0.75 * curr + 0.25 * nxt
        r = 0.25 * curr + 0.75 * nxt
        out = np.empty((len(curr) * 2, 2), dtype=np.float32)
        out[0::2] = q
        out[1::2] = r
        curr = out
    return curr


def regularize_gt_mask(
    m_u8: np.ndarray,
    lbl: str,
    bbox: List[float],
    is_occluded_manual: bool = False,
) -> np.ndarray:
    """
    Clean SAM 2 mask:
      - Clip tightly near verified GT bbox.
      - Fill all internal specular glare holes.
      - Repair narrow glare/plastic-wrap bites on planar/housing objects.
      - Smooth staircase edges via morphological closing/opening + Gaussian re-thresholding.
    """
    h, w = m_u8.shape[:2]
    bx1, by1, bx2, by2 = bbox
    bw = max(4.0, bx2 - bx1)
    bh = max(4.0, by2 - by1)
    box_area = bw * bh

    pad_x = max(3, int(round(bw * 0.025)))
    pad_y = max(3, int(round(bh * 0.025)))
    cx1, cy1 = max(0, int(round(bx1)) - pad_x), max(0, int(round(by1)) - pad_y)
    cx2, cy2 = min(w, int(round(bx2)) + pad_x), min(h, int(round(by2)) + pad_y)

    clip = np.zeros((h, w), dtype=np.uint8)
    clip[cy1:cy2, cx1:cx2] = 255
    mask = cv2.bitwise_and(m_u8, clip)

    inner_clip = np.zeros((h, w), dtype=np.uint8)
    ix1, iy1 = max(0, int(round(bx1))), max(0, int(round(by1)))
    ix2, iy2 = min(w, int(round(bx2))), min(h, int(round(by2)))
    inner_clip[iy1:iy2, ix1:ix2] = 255

    # Thin metallic loose Allen key or cable tie tag: bridge glare breaks without fattening into a blob
    if lbl in ("loose_allen_key", "cable_tie_tag"):
        k_close = max(5, int(round(min(bw, bh) * 0.08)) | 1)
        k_close = min(k_close, 15)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = [c for c in cnts if cv2.contourArea(c) >= 18.0]
        clean = np.zeros((h, w), dtype=np.uint8)
        if cnts:
            max_a = max(cv2.contourArea(c) for c in cnts)
            for c in cnts:
                if cv2.contourArea(c) >= max_a * 0.15:
                    cv2.drawContours(clean, [c], -1, 255, thickness=cv2.FILLED)
            # Re-bridge if 2 pieces remain
            cnts2, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if len(cnts2) > 1:
                kern2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
                clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kern2)
        clean = cv2.GaussianBlur(clean, (5, 5), 1.0)
        return ((clean > 115).astype(np.uint8) * 255)

    # Planar / housing items: fill exterior contours first (eliminates all internal holes!)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= 25.0]
    solid = np.zeros((h, w), dtype=np.uint8)
    if cnts:
        max_a = max(cv2.contourArea(c) for c in cnts)
        keep = [c for c in cnts if cv2.contourArea(c) >= max_a * 0.18]
        for c in keep:
            cv2.drawContours(solid, [c], -1, 255, thickness=cv2.FILLED)
        if len(keep) > 1:
            hull_pts = cv2.convexHull(np.vstack([c.reshape(-1, 2) for c in keep]))
            cv2.fillConvexPoly(solid, hull_pts, 255)
            solid = cv2.bitwise_and(solid, clip)

    fg_area = float((solid > 0).sum())
    fill_ratio = fg_area / max(1.0, box_area)

    # Transparent pouches & silver front plates under plastic glare
    if lbl in ("allen_key_in_cover", "empty_cover_only"):
        if fill_ratio < 0.66:
            solid = inner_clip.copy()
        else:
            cnts_s, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_s:
                hull = cv2.convexHull(max(cnts_s, key=cv2.contourArea))
                cv2.fillConvexPoly(solid, hull, 255)
                solid = cv2.bitwise_and(solid, clip)
    elif lbl == "front_plate":
        if fill_ratio < 0.55:
            solid = inner_clip.copy()
        else:
            # Repair missing specular glare corners on rectangular/trapezoidal silver front plate
            cnts_s, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_s:
                biggest = max(cnts_s, key=cv2.contourArea)
                hull = cv2.convexHull(biggest)
                hull_a = max(1.0, float(cv2.contourArea(hull)))
                solidity = float(cv2.contourArea(biggest)) / hull_a
                if solidity < 0.96 or fill_ratio < 0.78:
                    cv2.fillConvexPoly(solid, hull, 255)
                # If plastic wrap reflection chopped off an entire corner of bbox (`fill_ratio < 0.78`),
                # union with inset rounded rectangle of GT box so the plate has all 4 clean corners
                if float((solid > 0).sum()) / max(1.0, box_area) < 0.78:
                    mx = int(round(bw * 0.035))
                    my = int(round(bh * 0.035))
                    core = np.zeros((h, w), dtype=np.uint8)
                    core[max(0, iy1 + my):min(h, iy2 - my), max(0, ix1 + mx):min(w, ix2 - mx)] = 255
                    solid = cv2.bitwise_or(solid, core)
                    cnts_u, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts_u:
                        cv2.fillConvexPoly(solid, cv2.convexHull(np.vstack([c.reshape(-1, 2) for c in cnts_u])), 255)
                solid = cv2.bitwise_and(solid, clip)
    elif lbl == "manual" and not is_occluded_manual:
        if fill_ratio < 0.55:
            solid = inner_clip.copy()
        else:
            cnts_s, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_s:
                biggest = max(cnts_s, key=cv2.contourArea)
                hull = cv2.convexHull(biggest)
                if float(cv2.contourArea(biggest)) / max(1.0, float(cv2.contourArea(hull))) < 0.95:
                    cv2.fillConvexPoly(solid, hull, 255)
                    solid = cv2.bitwise_and(solid, clip)
    elif lbl == "flow_detector":
        if fill_ratio < 0.30:
            solid = inner_clip.copy()
        else:
            cnts_s, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_s:
                biggest = max(cnts_s, key=cv2.contourArea)
                hull = cv2.convexHull(biggest)
                solidity = float(cv2.contourArea(biggest)) / max(1.0, float(cv2.contourArea(hull)))
                # Repair severe plastic-bag glare bites (`solidity < 0.87`)
                if solidity < 0.87:
                    cv2.fillConvexPoly(solid, hull, 255)
                    solid = cv2.bitwise_and(solid, clip)

    # Morphological ellipse close + open + Gaussian blur threshold for ultra-clean smooth boundaries
    k_c = max(7, min(25, int(round(min(bw, bh) * 0.055)) | 1))
    k_o = max(5, min(13, int(round(min(bw, bh) * 0.025)) | 1))
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c)))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_o, k_o)))
    k_b = max(7, min(15, (k_o + 4) | 1))
    blurred = cv2.GaussianBlur(solid, (k_b, k_b), 0)
    out = ((blurred > 127).astype(np.uint8)) * 255

    # Re-fill any tiny internal hole if created
    cnts_f, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts_f = [c for c in cnts_f if cv2.contourArea(c) >= 25.0]
    final_m = np.zeros((h, w), dtype=np.uint8)
    if cnts_f:
        cv2.drawContours(final_m, [max(cnts_f, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return final_m


def mask_to_smooth_yolo_polygon(mask_u8: np.ndarray, lbl: str, min_area: float = 28.0) -> List[float]:
    """Export smooth, spike-free normalized YOLO polygon (48 equidistant Chaikin-smoothed vertices)."""
    h, w = mask_u8.shape[:2]
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)

    if lbl in ("loose_allen_key", "cable_tie_tag"):
        pts = resample_closed_contour(largest, n_pts=64)
        pts = chaikin_closed(pts, iterations=1)
        pts = resample_closed_contour(pts, n_pts=40)
    else:
        pts = resample_closed_contour(largest, n_pts=72)
        pts = chaikin_closed(pts, iterations=2)
        # Gentle circular 3-tap low-pass filter removes high-frequency pixel ripple
        pts = 0.20 * np.roll(pts, 1, axis=0) + 0.60 * pts + 0.20 * np.roll(pts, -1, axis=0)
        pts = resample_closed_contour(pts, n_pts=48)

    coords: List[float] = []
    for x, y in pts:
        coords.append(round(float(np.clip(x / w, 0.0, 1.0)), 5))
        coords.append(round(float(np.clip(y / h, 0.0, 1.0)), 5))
    return coords


def is_clean_overlay_free(bgr: np.ndarray) -> bool:
    """Reject any frame containing UI segmentation pill badges/contours or red modal wash."""
    b, g, r = cv2.split(bgr)
    # Reject dark-red SET REJECTED modal frames
    if float(r.mean()) - float(g.mean()) > 36.0 and float(r.mean()) > float(b.mean()) + 36.0:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Bright saturated UI cyan/emerald/purple/blue/red overlays have high S (>175) & high V (>165)
    ui_sat = ((hsv[:, :, 1] > 175) & (hsv[:, :, 2] > 165)).sum()
    return float(ui_sat) / float(bgr.shape[0] * bgr.shape[1]) < 0.0012


def mine_real_open_backgrounds_and_negatives() -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Extract 100% clean, overlay-free real backgrounds & hard negatives from:
      - `media_1796910946609_72897e36.mp4` (`screen_recording_3`: open room, wall, AC, curtain,
        ceiling LED, cabinets, operator face/glasses/shirt/hand!)
      - `screen_recording_2` & `screen_recording_1` (empty wooden desk, hand reaching over desk,
        chair/wire border, dark lockscreen smartphone on desk!)
    Saves extracted clean open frames into `scratch/screen_recording_3/clean_open_negatives/`.
    """
    os.makedirs(REC3_CLEAN_DIR, exist_ok=True)
    room_bgs: List[np.ndarray] = []
    desk_bgs: List[np.ndarray] = []
    extra_negs: List[np.ndarray] = []

    # 1) Screen Recording 3: verified clean overlay-free & product-free time intervals
    if os.path.isfile(REC3_VIDEO):
        cap = cv2.VideoCapture(REC3_VIDEO)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        clean_timestamps: List[float] = []
        # 0.0s .. 4.4s (hand on chin, posture change, open room)
        t = 0.0
        while t <= 4.40:
            clean_timestamps.append(round(t, 2))
            t += 0.24
        # 38.4s .. 47.2s (pure open room + wall + AC + curtain + person)
        t = 38.40
        while t <= 47.20:
            clean_timestamps.append(round(t, 2))
            t += 0.28
        # 59.45s .. 59.82s (post-modal clean room)
        for t_end in (59.48, 59.62, 59.78):
            clean_timestamps.append(t_end)

        for idx, ts in enumerate(clean_timestamps):
            fidx = min(total - 1, max(0, int(round(ts * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if not is_clean_overlay_free(frame):
                continue
            rsz = cv2.resize(frame, (960, 544), interpolation=cv2.INTER_AREA)
            room_bgs.append(rsz)
            if idx < 36:
                cv2.imwrite(
                    os.path.join(REC3_CLEAN_DIR, f"open_room_{idx:02d}_t{ts:05.2f}s.jpg"),
                    rsz,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 91],
                )

        # Also extract clean wall/AC/curtain/person sub-crops from overlay-free frames (e.g. t=16..21s right side)
        for ts in (1.0, 3.2, 16.5, 19.0, 40.5, 43.0, 45.8):
            fidx = min(total - 1, int(round(ts * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None or not is_clean_overlay_free(frame):
                continue
            fh, fw = frame.shape[:2]
            # Right half (person + marble cabinets + ceiling LED)
            c_right = cv2.resize(frame[:, int(fw * 0.44):], (960, 544), interpolation=cv2.INTER_CUBIC)
            extra_negs.append(c_right)
            if ts < 5.0 or ts > 38.0:
                # Top-left wall + AC + dark curtain (exact region that caused 49% false positive at t=23.4s!)
                c_wall = cv2.resize(frame[:int(fh * 0.85), :int(fw * 0.68)], (960, 544), interpolation=cv2.INTER_CUBIC)
                extra_negs.append(c_wall)
        cap.release()

    # 2) Screen Recording 2: empty desk, hand reaching over desk (t=43.7s), dark phone on desk (t=50.0s left crop)
    if os.path.isfile(REC2_VIDEO):
        cap = cv2.VideoCapture(REC2_VIDEO)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for ts in (0.1, 0.8, 24.6, 25.2, 43.5, 43.9, 105.5, 106.0):
            fidx = min(total - 1, int(round(ts * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            crop = frame[int(fh * 0.115):int(fh * 0.985), int(fw * 0.008):int(fw * 0.905)].copy()
            desk = cv2.resize(crop, (960, 544), interpolation=cv2.INTER_AREA)
            desk[0:52, 0:210] = cv2.GaussianBlur(desk[65:117, 30:240], (3, 3), 0)
            if is_clean_overlay_free(desk):
                desk_bgs.append(desk)
        # Dark lockscreen phone sitting on left desk at t=50.0s (x=0.01..0.31 has phone only, manual is at x>0.34)
        for ts in (49.5, 50.0, 50.6):
            fidx = min(total - 1, int(round(ts * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            phone_crop = frame[int(fh * 0.22):int(fh * 0.96), int(fw * 0.01):int(fw * 0.31)].copy()
            if is_clean_overlay_free(phone_crop):
                extra_negs.append(cv2.resize(phone_crop, (960, 544), interpolation=cv2.INTER_CUBIC))
        cap.release()

    # 3) Screen Recording 1: raw webcam empty desk & hand transitions
    if os.path.isfile(REC1_VIDEO):
        cap = cv2.VideoCapture(REC1_VIDEO)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for ts in (0.2, 1.0, 14.0, 29.0):
            fidx = min(total - 1, int(round(ts * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            crop = frame[int(fh * 0.128):int(fh * 0.988), int(fw * 0.012):int(fw * 0.988)].copy()
            desk = cv2.resize(crop, (960, 544), interpolation=cv2.INTER_AREA)
            desk[0:56, 0:200] = desk[70:126, 30:230]
            if is_clean_overlay_free(desk):
                desk_bgs.append(desk)
        cap.release()

    if not room_bgs:
        room_bgs.append(np.full((544, 960, 3), (170, 175, 180), dtype=np.uint8))
    if not desk_bgs:
        desk_bgs.append(np.full((544, 960, 3), (150, 160, 170), dtype=np.uint8))

    print(
        f"Mined clean real backgrounds: {len(room_bgs)} open-room, {len(desk_bgs)} desk/hand, "
        f"{len(extra_negs)} targeted wall/AC/phone crops.",
        flush=True,
    )
    return room_bgs, desk_bgs, extra_negs


def apply_directional_motion_blur(img: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    if ksize <= 1:
        return img
    k = np.zeros((ksize, ksize), dtype=np.float32)
    k[ksize // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (ksize, ksize))
    s = k.sum()
    if s > 1e-5:
        k /= s
    return cv2.filter2D(img, -1, k)


def build_assets(gt_items: List[Dict], sam_model: SAM) -> Tuple[List[Dict], Dict[str, List[Dict]]]:
    photo_records: List[Dict] = []
    by_category: Dict[str, List[Dict]] = {c: [] for c in SEG_CLASSES}

    for idx, item in enumerate(gt_items, 1):
        fname = item["file"]
        low = fname.lower()
        fpath = os.path.join(PHOTOS_DIR, fname)
        bgr = cv2.imread(fpath)
        assert bgr is not None, f"Could not read {fpath}"
        orig_h, orig_w = bgr.shape[:2]
        if max(orig_h, orig_w) > 1024:
            sc = 1024.0 / max(orig_h, orig_w)
            bgr = cv2.resize(bgr, (int(round(orig_w * sc)), int(round(orig_h * sc))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

        mapped_anns = remap_photo_annotations(fname, item["annotations"])
        labels_in_photo = {a["label"] for a in mapped_anns}
        is_full_product_stack = ("full product" in low) and (
            ("allen_key_in_cover" in labels_in_photo or "empty_cover_only" in labels_in_photo)
            and "manual" in labels_in_photo
        )

        inst_masks: List[Dict] = []
        for ann in mapped_anns:
            lbl = ann["label"]
            nx1, ny1, nx2, ny2 = ann["norm_box"]
            bbox = [nx1 / 1000.0 * w, ny1 / 1000.0 * h, nx2 / 1000.0 * w, ny2 / 1000.0 * h]

            res_one = sam_model.predict(bgr, bboxes=[bbox], verbose=False)[0]
            if res_one.masks is not None and len(res_one.masks.data) > 0:
                raw_m = (res_one.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
            else:
                raw_m = np.zeros((h, w), dtype=np.uint8)

            clean_m = regularize_gt_mask(
                raw_m,
                lbl=lbl,
                bbox=bbox,
                is_occluded_manual=(lbl == "manual" and is_full_product_stack),
            )
            inst_masks.append({"label": lbl, "mask": clean_m, "bbox": bbox})

        # Ensure `flow_detector` housing mask is completely unbroken underneath `front_plate`
        plate_masks = [x["mask"] for x in inst_masks if x["label"] == "front_plate"]
        if plate_masks:
            p_union = np.zeros((h, w), dtype=np.uint8)
            for pm in plate_masks:
                p_union = cv2.bitwise_or(p_union, pm)
            for x in inst_masks:
                if x["label"] == "flow_detector":
                    merged_fd = cv2.bitwise_or(x["mask"], p_union)
                    x["mask"] = regularize_gt_mask(merged_fd, "flow_detector", x["bbox"])

        # In `full product` stacked photos, subtract pouch mask from `manual` underneath it
        if is_full_product_stack:
            pouch_m = np.zeros((h, w), dtype=np.uint8)
            for x in inst_masks:
                if x["label"] in ("allen_key_in_cover", "empty_cover_only"):
                    pouch_m = cv2.bitwise_or(pouch_m, x["mask"])
            inv_pouch = cv2.bitwise_not(pouch_m)
            for x in inst_masks:
                if x["label"] == "manual":
                    x["mask"] = cv2.bitwise_and(x["mask"], inv_pouch)

        photo_records.append(
            {
                "file": fname,
                "split": item["split"],
                "bgr": bgr,
                "instances": [{"label": x["label"], "mask": x["mask"]} for x in inst_masks],
            }
        )

        # Only add clean, unoccluded, non-truncated assets to the composite paste bank!
        # Skip `full product` multi-item stacks so half-occluded manuals/plastic bags are never pasted.
        if is_full_product_stack:
            print(f"  [{idx:02d}/45] Cleaned GT {fname} (kept in orig, skipped stack cutout)", flush=True)
            continue

        union_mask = np.zeros((h, w), dtype=np.uint8)
        for im_d in inst_masks:
            union_mask = cv2.bitwise_or(union_mask, im_d["mask"])
        ys, xs = np.where(union_mask > 0)
        if len(xs) > 0:
            ux1, uy1, ux2, uy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            # Count how many image borders the object touches (avoid severely truncated close-ups as floating cutouts)
            border_touches = int(ux1 <= 3) + int(uy1 <= 3) + int(ux2 >= w - 3) + int(uy2 >= h - 3)
            if border_touches <= 1:
                asset = {
                    "source_file": fname,
                    "split": item["split"],
                    "bgr": bgr[uy1:uy2, ux1:ux2].copy(),
                    "alpha": cv2.GaussianBlur(union_mask[uy1:uy2, ux1:ux2].copy(), (5, 5), 1.1),
                    "full_photo_bgr": bgr,
                    "full_photo_instances": [{"label": x["label"], "mask": x["mask"]} for x in inst_masks],
                    "instances": [
                        {"label": x["label"], "mask": x["mask"][uy1:uy2, ux1:ux2].copy()}
                        for x in inst_masks
                    ],
                }
                for x in inst_masks:
                    by_category[x["label"]].append(asset)

        print(f"  [{idx:02d}/45] Cleaned & regularized {fname} -> {[x['label'] for x in inst_masks]}", flush=True)

    return photo_records, by_category


def add_glare_streak(bgr_roi: np.ndarray, rng: random.Random, strength: float = 0.28) -> np.ndarray:
    """Simulate overhead ceiling LED / glossy plastic or phone-screen specular reflection."""
    rh, rw = bgr_roi.shape[:2]
    if rh < 16 or rw < 16:
        return bgr_roi
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    ang = math.radians(rng.uniform(-55.0, 55.0))
    proj = (xx - rw * rng.uniform(0.25, 0.75)) * math.cos(ang) + (yy - rh * rng.uniform(0.25, 0.75)) * math.sin(ang)
    band_w = max(8.0, min(rw, rh) * rng.uniform(0.10, 0.24))
    streak = np.exp(-0.5 * (proj / band_w) ** 2)
    out = bgr_roi.astype(np.float32) + (255.0 - bgr_roi.astype(np.float32)) * (strength * streak[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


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
    pil_cut = ImageEnhance.Brightness(pil_cut).enhance(rng.uniform(0.80, 1.18))
    pil_cut = ImageEnhance.Contrast(pil_cut).enhance(rng.uniform(0.84, 1.18))
    pil_cut = ImageEnhance.Color(pil_cut).enhance(rng.uniform(0.85, 1.14))
    bgr_src = cv2.cvtColor(np.array(pil_cut), cv2.COLOR_RGB2BGR)
    if rng.random() < 0.30:
        bgr_src = add_glare_streak(bgr_src, rng, strength=rng.uniform(0.14, 0.30))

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
    if copy_w <= 16 or copy_h <= 16:
        return []

    sh_dx, sh_dy = rng.randint(3, 10), rng.randint(4, 11)
    sdx1, sdy1 = min(cw, dx1 + sh_dx), min(ch, dy1 + sh_dy)
    sw_c, sh_c = min(copy_w, cw - sdx1), min(copy_h, ch - sdy1)
    if sw_c > 0 and sh_c > 0:
        sh_a = cv2.GaussianBlur(warped_alpha[sy1:sy1 + sh_c, sx1:sx1 + sw_c], (17, 17), 5).astype(np.float32) / 255.0
        canvas_bgr[sdy1:sdy1 + sh_c, sdx1:sdx1 + sw_c] = (
            canvas_bgr[sdy1:sdy1 + sh_c, sdx1:sdx1 + sw_c].astype(np.float32) * (1.0 - 0.24 * sh_a[..., None])
        ).astype(np.uint8)

    roi = canvas_bgr[dy1:dy1 + copy_h, dx1:dx1 + copy_w].astype(np.float32)
    fg = warped_bgr[sy1:sy1 + copy_h, sx1:sx1 + copy_w].astype(np.float32)
    a = (warped_alpha[sy1:sy1 + copy_h, sx1:sx1 + copy_w].astype(np.float32) / 255.0)[..., None]
    canvas_bgr[dy1:dy1 + copy_h, dx1:dx1 + copy_w] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)

    out_insts: List[Dict] = []
    for inst in asset["instances"]:
        w_m = cv2.warpAffine(inst["mask"], M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
        w_m = ((w_m > 127).astype(np.uint8)) * 255
        full_m = np.zeros((ch, cw), dtype=np.uint8)
        full_m[dy1:dy1 + copy_h, dx1:dx1 + copy_w] = w_m[sy1:sy1 + copy_h, sx1:sx1 + copy_w]
        if (full_m > 0).sum() >= 40:
            out_insts.append({"label": inst["label"], "mask": full_m})
    return out_insts


def paste_smartphone_presentation(
    canvas_bgr: np.ndarray,
    screen_bgr: np.ndarray,
    screen_insts: List[Dict],
    room_reflection: np.ndarray,
    rng: random.Random,
) -> List[Dict]:
    """
    Simulate holding a dark-bezel smartphone screen up to the webcam in front of an open room
    (with screen reflection glare, status bar, and finger/thumb gripping the bezel edge).
    If `screen_insts` is empty, creates a blank/non-WIKA phone hard negative!
    """
    ch, cw = canvas_bgr.shape[:2]
    # Phone dimensions (portrait phone held at 42%-78% of webcam height)
    ph = rng.randint(int(ch * 0.46), int(ch * 0.80))
    pw = int(round(ph * rng.uniform(0.49, 0.58)))
    pad_side = max(8, int(round(pw * 0.045)))
    pad_top = max(18, int(round(ph * 0.085)))
    pad_bot = max(14, int(round(ph * 0.065)))
    sw = max(32, pw - 2 * pad_side)
    sh = max(32, ph - pad_top - pad_bot)

    phone_img = np.full((ph, pw, 3), rng.randint(14, 30), dtype=np.uint8)
    phone_alpha = np.zeros((ph, pw), dtype=np.uint8)
    # Rounded phone chassis mask
    rad_c = max(12, int(round(pw * 0.09)))
    cv2.rectangle(phone_alpha, (rad_c, 0), (pw - rad_c, ph), 255, -1)
    cv2.rectangle(phone_alpha, (0, rad_c), (pw, ph - rad_c), 255, -1)
    for cx_c, cy_c in ((rad_c, rad_c), (pw - rad_c, rad_c), (rad_c, ph - rad_c), (pw - rad_c, ph - rad_c)):
        cv2.circle(phone_alpha, (cx_c, cy_c), rad_c, 255, -1)

    scr = cv2.resize(screen_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    # Blend faint room reflection + diagonal glass glare across the smartphone glass
    refl = cv2.resize(room_reflection, (sw, sh), interpolation=cv2.INTER_AREA)
    refl_w = rng.uniform(0.10, 0.24)
    scr = cv2.addWeighted(scr, 1.0 - refl_w, refl, refl_w, rng.uniform(-6, 10))
    scr = add_glare_streak(scr, rng, strength=rng.uniform(0.12, 0.28))
    phone_img[pad_top:pad_top + sh, pad_side:pad_side + sw] = scr

    # Tiny status-bar icons at top of phone screen
    for ix in range(pad_side + 12, min(pw - pad_side - 10, pad_side + 70), 14):
        cv2.circle(phone_img, (ix, pad_top // 2 + 3), 2, (165, 175, 185), -1)

    # Warp/tilt phone (-22..+22 deg) onto left/center/right of webcam frame
    angle = rng.uniform(-22.0, 22.0)
    ang_r = math.radians(angle)
    ca, sa = abs(math.cos(ang_r)), abs(math.sin(ang_r))
    nw = int(math.ceil(pw * ca + ph * sa)) + 8
    nh = int(math.ceil(pw * sa + ph * ca)) + 8
    M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
    M[0, 2] += nw / 2.0 - pw / 2.0
    M[1, 2] += nh / 2.0 - ph / 2.0

    w_phone = cv2.warpAffine(phone_img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(18, 18, 20))
    w_alpha = cv2.warpAffine(phone_alpha, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)

    cx = rng.randint(int(cw * 0.20), int(cw * 0.72))
    cy = rng.randint(int(ch * 0.36), int(ch * 0.66))
    x0, y0 = int(round(cx - nw / 2.0)), int(round(cy - nh / 2.0))
    sx1, sy1 = max(0, -x0), max(0, -y0)
    dx1, dy1 = max(0, x0), max(0, y0)
    copy_w, copy_h = min(nw - sx1, cw - dx1), min(nh - sy1, ch - dy1)
    if copy_w <= 20 or copy_h <= 20:
        return []

    roi = canvas_bgr[dy1:dy1 + copy_h, dx1:dx1 + copy_w].astype(np.float32)
    fg = w_phone[sy1:sy1 + copy_h, sx1:sx1 + copy_w].astype(np.float32)
    a = (cv2.GaussianBlur(w_alpha[sy1:sy1 + copy_h, sx1:sx1 + copy_w], (5, 5), 1.0).astype(np.float32) / 255.0)[..., None]
    canvas_bgr[dy1:dy1 + copy_h, dx1:dx1 + copy_w] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)

    # Optional realistic skin-toned finger/thumb gripping phone bezel edge
    finger_mask = np.zeros((ch, cw), dtype=np.uint8)
    if rng.random() < 0.65:
        skin_col = (rng.randint(75, 130), rng.randint(105, 162), rng.randint(145, 208))
        fx = dx1 + copy_w - rng.randint(4, 22) if rng.random() < 0.6 else dx1 + rng.randint(4, 22)
        fy = dy1 + int(copy_h * rng.uniform(0.35, 0.75))
        ax1, ax2 = rng.randint(16, 28), rng.randint(24, 42)
        cv2.ellipse(canvas_bgr, (fx, fy), (ax1, ax2), rng.uniform(-25, 25), 0, 360, skin_col, -1, cv2.LINE_AA)
        cv2.ellipse(finger_mask, (fx, fy), (ax1, ax2), 0, 0, 360, 255, -1)

    out_insts: List[Dict] = []
    inv_finger = cv2.bitwise_not(finger_mask)
    for inst in screen_insts:
        m_scr = cv2.resize(inst["mask"], (sw, sh), interpolation=cv2.INTER_NEAREST)
        m_ph = np.zeros((ph, pw), dtype=np.uint8)
        m_ph[pad_top:pad_top + sh, pad_side:pad_side + sw] = m_scr
        w_m = cv2.warpAffine(m_ph, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
        w_m = ((w_m > 127).astype(np.uint8)) * 255
        full_m = np.zeros((ch, cw), dtype=np.uint8)
        full_m[dy1:dy1 + copy_h, dx1:dx1 + copy_w] = w_m[sy1:sy1 + copy_h, sx1:sx1 + copy_w]
        full_m = cv2.bitwise_and(full_m, inv_finger)
        if (full_m > 0).sum() >= 50:
            out_insts.append({"label": inst["label"], "mask": full_m})
    return out_insts


def write_sample(bgr: np.ndarray, instances: List[Dict], split: str, stem: str):
    img_out = os.path.join(SEG_ROOT, "images", split, f"{stem}.jpg")
    lbl_out = os.path.join(SEG_ROOT, "labels", split, f"{stem}.txt")
    cv2.imwrite(img_out, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lines = []
    for inst in instances:
        poly = mask_to_smooth_yolo_polygon(inst["mask"], inst["label"])
        if len(poly) >= 6:
            cid = CLS_TO_ID[inst["label"]]
            lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in poly))
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def render_qa_sheet(samples: List[Tuple[str, np.ndarray, List[Dict]]], out_path: str):
    cols = 3
    rows = max(1, math.ceil(len(samples) / cols))
    cw, ch = 520, 330
    sheet = np.full((rows * ch, cols * cw, 3), 16, dtype=np.uint8)
    for idx, (caption, im, insts) in enumerate(samples[: rows * cols]):
        vis = im.copy()
        ov = vis.copy()
        for inst in insts:
            col = COLORS_BGR[CLS_TO_ID[inst["label"]]]
            ov[inst["mask"] > 0] = col
        vis = cv2.addWeighted(ov, 0.40, vis, 0.60, 0)
        for inst in insts:
            col = COLORS_BGR[CLS_TO_ID[inst["label"]]]
            poly = mask_to_smooth_yolo_polygon(inst["mask"], inst["label"])
            if len(poly) >= 6:
                vh, vw = vis.shape[:2]
                pts = np.array(
                    [[int(round(poly[k] * vw)), int(round(poly[k + 1] * vh))] for k in range(0, len(poly), 2)],
                    dtype=np.int32,
                )
                cv2.polylines(vis, [pts], True, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.polylines(vis, [pts], True, col, 2, cv2.LINE_AA)
        r, c = idx // cols, idx % cols
        rsz = cv2.resize(vis, (cw - 16, ch - 38), interpolation=cv2.INTER_AREA)
        sheet[r * ch + 30 : r * ch + 30 + rsz.shape[0], c * cw + 8 : c * cw + 8 + rsz.shape[1]] = rsz
        cv2.putText(
            sheet,
            caption[:46],
            (c * cw + 10, r * ch + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 230, 110),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main():
    rng = random.Random(2033)
    np.random.seed(2033)

    if os.path.exists(SEG_ROOT):
        shutil.rmtree(SEG_ROOT)
    for sp in ("train", "val"):
        os.makedirs(os.path.join(SEG_ROOT, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(SEG_ROOT, "labels", sp), exist_ok=True)

    with open(GT_JSON, "r", encoding="utf-8") as f:
        gt_items = json.load(f)

    print(f"Loading SAM 2 ({SAM_WEIGHTS})...", flush=True)
    sam_model = SAM(SAM_WEIGHTS)
    photo_records, by_cat = build_assets(gt_items, sam_model)
    del sam_model
    torch.cuda.empty_cache()

    room_bgs, desk_bgs, extra_negs = mine_real_open_backgrounds_and_negatives()

    # Split open-room & desk backgrounds cleanly between train and val (no exact-frame leakage)
    n_room_val = max(4, len(room_bgs) // 6)
    room_val, room_train = room_bgs[:n_room_val], room_bgs[n_room_val:] or room_bgs
    n_desk_val = max(2, len(desk_bgs) // 5)
    desk_val, desk_train = desk_bgs[:n_desk_val], desk_bgs[n_desk_val:] or desk_bgs

    # 1) Save all 45 original reference photos with regularized, hole-free smooth GT polygons
    gt_previews = []
    for idx, rec in enumerate(photo_records):
        write_sample(rec["bgr"], rec["instances"], rec["split"], f"orig_{idx:03d}")
        if len(gt_previews) < 9 and idx % 5 == 0:
            gt_previews.append((f"{rec['split']}:{rec['file']}", rec["bgr"], rec["instances"]))
    render_qa_sheet(gt_previews, VERIFY_GT_JPG)

    # 2) Synthesize 300 train + 48 val multi-domain composites (Open-Room + Desk + Smartphone-Screen)
    syn_previews = []
    for sp, total_syn in [("train", 300), ("val", 48)]:
        sp_rooms = room_train if sp == "train" else room_val
        sp_desks = desk_train if sp == "train" else desk_val
        cat_pools = {}
        for c in SEG_CLASSES:
            matched = [a for a in by_cat[c] if a["split"] == sp]
            cat_pools[c] = matched if matched else by_cat[c]

        for i in range(total_syn):
            use_room = rng.random() < 0.56
            base_pool = sp_rooms if use_room else sp_desks
            bg = rng.choice(base_pool).copy()
            if rng.random() < 0.5:
                bg = cv2.flip(bg, 1)
            bg = np.clip(
                bg.astype(np.float32) * rng.uniform(0.80, 1.16) + rng.randint(-14, 14),
                0,
                255,
            ).astype(np.uint8)
            ch, cw = bg.shape[:2]

            target_cat = SEG_CLASSES[i % len(SEG_CLASSES)]
            asset = rng.choice(cat_pools[target_cat])

            # 34% smartphone-screen presentation in front of open room, 66% direct physical part
            if use_room and rng.random() < 0.36:
                refl_src = rng.choice(sp_rooms)
                scene_insts = paste_smartphone_presentation(
                    bg,
                    asset["full_photo_bgr"],
                    asset["full_photo_instances"],
                    refl_src,
                    rng,
                )
            else:
                chosen = [asset]
                if rng.random() < 0.25:
                    c2 = rng.choice(SEG_CLASSES)
                    chosen.append(rng.choice(cat_pools[c2]))
                slots = [
                    (rng.randint(int(cw * 0.24), int(cw * 0.76)), rng.randint(int(ch * 0.26), int(ch * 0.74))),
                    (rng.randint(int(cw * 0.18), int(cw * 0.82)), rng.randint(int(ch * 0.24), int(ch * 0.76))),
                ]
                scene_insts = []
                # Scale spans 12% to 84% of frame long edge (115px distant up to 800px close-up)
                for oi, ast in enumerate(chosen):
                    long_edge = rng.randint(115, 790) if len(chosen) == 1 else rng.randint(140, 420)
                    angle = rng.uniform(0.0, 360.0)
                    new_insts = paste_asset(bg, ast, long_edge, angle, slots[oi], rng)
                    if new_insts:
                        occ = np.zeros((ch, cw), dtype=np.uint8)
                        for ni in new_insts:
                            occ = cv2.bitwise_or(occ, ni["mask"])
                        inv_occ = cv2.bitwise_not(occ)
                        kept = []
                        for prev in scene_insts:
                            rem = cv2.bitwise_and(prev["mask"], inv_occ)
                            if (rem > 0).sum() >= 55:
                                kept.append({"label": prev["label"], "mask": rem})
                        scene_insts = kept + new_insts

            if rng.random() < 0.22:
                bg = apply_directional_motion_blur(bg, rng.choice([3, 5, 7]), rng.uniform(0, 180))

            write_sample(bg, scene_insts, sp, f"v3_syn_{sp}_{i:03d}")
            if len(syn_previews) < 6 and sp == "train" and i % 41 == 0:
                syn_previews.append((f"syn:{target_cat}", bg.copy(), scene_insts))

    # 3) 108 Real Hard-Negative "Open" Images (88 train + 20 val) with EMPTY label files!
    #    Covers open room, wall/AC/curtain, operator face/shirt/hands, empty desk, motion blur,
    #    and blank/non-WIKA smartphone screens held up to the webcam.
    neg_sources_train = room_train + desk_train + extra_negs
    neg_sources_val = room_val + desk_val
    for sp, cnt, pool, room_pool in [
        ("train", 88, neg_sources_train, room_train),
        ("val", 20, neg_sources_val, room_val),
    ]:
        for i in range(cnt):
            src = pool[i % len(pool)].copy()
            if rng.random() < 0.5:
                src = cv2.flip(src, 1)
            sh_h, sw_w = src.shape[:2]
            # Random pan/zoom crop (0%-18% margin) to diversify wall/curtain/person/desk framing
            mx1 = rng.randint(0, int(sw_w * 0.16))
            my1 = rng.randint(0, int(sh_h * 0.16))
            mx2 = sw_w - rng.randint(0, int(sw_w * 0.16))
            my2 = sh_h - rng.randint(0, int(sh_h * 0.16))
            neg = cv2.resize(src[my1:my2, mx1:mx2], (960, 544), interpolation=cv2.INTER_LINEAR)
            neg = np.clip(
                neg.astype(np.float32) * rng.uniform(0.76, 1.20) + rng.randint(-18, 18),
                0,
                255,
            ).astype(np.uint8)

            # 18% of hard negatives: holding a blank / lockscreen / room-reflection smartphone with NO WIKA item!
            if i % 5 == 4:
                fake_scr = cv2.GaussianBlur(rng.choice(room_pool), (15, 15), 0)
                fake_scr = (fake_scr.astype(np.float32) * rng.uniform(0.25, 0.75)).astype(np.uint8)
                paste_smartphone_presentation(neg, fake_scr, [], rng.choice(room_pool), rng)

            if rng.random() < 0.25:
                neg = apply_directional_motion_blur(neg, rng.choice([5, 7, 9]), rng.uniform(0, 180))

            write_sample(neg, [], sp, f"open_hardneg_{sp}_{i:03d}")
            if len(syn_previews) < 9 and sp == "train" and i < 3:
                syn_previews.append((f"HARD_NEG_OPEN_{i}", neg.copy(), []))

    render_qa_sheet(syn_previews, VERIFY_SYN_JPG)

    yaml_str = (
        f"path: {SEG_ROOT}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(SEG_CLASSES))
    )
    with open(os.path.join(SEG_ROOT, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_str)

    n_tr = len(os.listdir(os.path.join(SEG_ROOT, "images", "train")))
    n_va = len(os.listdir(os.path.join(SEG_ROOT, "images", "val")))
    print(f"wika_seg_v3 dataset ready! train={n_tr} images, val={n_va} images.", flush=True)
    print(f"QA sheets saved: {VERIFY_GT_JPG} and {VERIFY_SYN_JPG}", flush=True)


if __name__ == "__main__":
    main()
