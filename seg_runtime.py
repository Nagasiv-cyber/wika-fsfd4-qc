"""
seg_runtime.py - Pure Pixel-Mask Instance Segmentation Runtime (YOLO11m-Seg v3/v2)
for the 4-Stage 30-Second WIKA FSFD Employee Inspection Flow (NO rectangular bounding boxes!).

v3 Upgrades:
  - High-resolution native mask decoding (`retina_masks=True`) for crisp boundaries.
  - Morphological closing/opening + Gaussian smoothing + circular Chaikin/3-tap regularization
    yielding smooth 48-vertex closed polygons (zero jagged pixel teeth, zero rectangular boxes).
  - Anti-"random open" false-positive gates (per-class confidence, area bounds, mask solidity).
  - `TemporalMaskStabilizer`: contour phase alignment + EMA + stationary deadband + hysteresis
    (rock-steady masks on still objects, responsive on motion, zero ghost hangover when removed).

7 Segmentation Classes:
  0: flow_detector       -> Stage 1 PASS
  1: allen_key_in_cover  -> Stage 2 PASS (Allen key verified inside cover pouch)
  2: empty_cover_only    -> Stage 2 REJECT (Empty cover without allen key!)
  3: loose_allen_key     -> Stage 2 REJECT (Bare allen key outside cover!)
  4: manual              -> Stage 3 PASS (WIKA Operating Manual)
  5: front_plate         -> Stage 4 PASS (Silver WIKA FSFD 4 Front Rating Plate)
  6: cable_tie_tag       -> Auxiliary cable tie tag
"""
import ast
import math
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import torch
except ImportError:
    torch = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class _OnnxArrayShim:
    """Minimal NumPy shim matching Ultralytics `.cpu().numpy()` & indexing API."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __len__(self) -> int:
        return len(self._arr)

    def __getitem__(self, idx: int) -> "_OnnxArrayShim":
        return _OnnxArrayShim(self._arr[idx])

    def cpu(self) -> "_OnnxArrayShim":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _OnnxBoxesShim:
    def __init__(self, conf: _OnnxArrayShim, cls: _OnnxArrayShim) -> None:
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

SEG_CLASSES = [
    "flow_detector",
    "allen_key_in_cover",
    "empty_cover_only",
    "loose_allen_key",
    "manual",
    "front_plate",
    "cable_tie_tag",
]

SEG_COLORS: Dict[str, tuple] = {
    "flow_detector": (239, 68, 68),        # Red
    "allen_key_in_cover": (16, 185, 129),  # Emerald Green
    "empty_cover_only": (249, 115, 22),    # Warning Orange
    "loose_allen_key": (245, 158, 11),     # Amber
    "manual": (6, 182, 212),               # Cyan
    "front_plate": (59, 130, 246),         # Royal Blue
    "cable_tie_tag": (168, 85, 247),       # Purple
    # Legacy aliases for backwards compatibility
    "flow_detector_box": (239, 68, 68),
    "rating_plate": (59, 130, 246),
    "allen_key": (245, 158, 11),
    "cover_pouch": (16, 185, 129),
}

FRIENDLY_NAMES: Dict[str, str] = {
    "flow_detector": "Flow Detector",
    "allen_key_in_cover": "Allen Key (In Cover)",
    "empty_cover_only": "Empty Cover (NO Allen Key!)",
    "loose_allen_key": "Loose Allen Key (Not in Cover!)",
    "manual": "WIKA Manual",
    "front_plate": "Front Plate",
    "cable_tie_tag": "Cable Tie Tag",
}

# Minimum shape solidity (mask_area / convex_hull_area) to filter wispy room/hand/curtain noise
MIN_CLASS_SOLIDITY: Dict[str, float] = {
    "flow_detector": 0.56,
    "allen_key_in_cover": 0.68,
    "empty_cover_only": 0.70,
    "manual": 0.62,
    "front_plate": 0.66,
    "loose_allen_key": 0.14,  # L-shape genuinely has low convex-hull fill
    "cable_tie_tag": 0.14,
}


def _resample_closed_ring(pts: np.ndarray, n_pts: int = 48) -> np.ndarray:
    """Resample a closed 2D polygon to `n_pts` equidistant vertices along perimeter arc length."""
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


def _chaikin_smooth_closed(pts: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Closed-loop Chaikin corner-cutting to remove jagged pixel staircases."""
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


def _ensure_cw_winding(pts: np.ndarray) -> np.ndarray:
    """Force consistent clockwise winding in screen coordinates (y-down) so phase alignment never twists."""
    if len(pts) < 3:
        return pts
    x = pts[:, 0]
    y = pts[:, 1]
    signed2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return pts[::-1].copy() if signed2 < 0.0 else pts


def _smooth_mask_to_polygon(mask_u8: np.ndarray, lbl: str) -> Tuple[Optional[np.ndarray], float, float]:
    """
    Morphologically clean a binary mask (`0`/`255`), check shape solidity, and extract a
    smooth regular closed polygon in pixel coordinates. Returns (pts_Nx2_or_None, area_px, solidity).
    """
    h, w = mask_u8.shape[:2]
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= 24.0]
    if not cnts:
        return None, 0.0, 0.0

    # Fill external contour holes cleanly before morphological smoothing
    work = np.zeros((h, w), dtype=np.uint8)
    main_cnt = max(cnts, key=cv2.contourArea)
    cv2.drawContours(work, [main_cnt], -1, 255, thickness=cv2.FILLED)

    _, _, bw, bh = cv2.boundingRect(main_cnt)
    min_dim = max(6, min(bw, bh))

    if lbl in ("loose_allen_key", "cable_tie_tag"):
        k_sz = max(3, min(7, int(round(min_dim * 0.14)) | 1))
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kern)
        blurred = cv2.GaussianBlur(work, (5, 5), 0.9)
        work = ((blurred > 110).astype(np.uint8)) * 255
    else:
        k_close = max(5, min(15, int(round(min_dim * 0.045)) | 1))
        k_open = max(3, min(9, int(round(min_dim * 0.025)) | 1))
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
        work = cv2.morphologyEx(work, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
        k_blur = max(5, min(11, (k_open + 2) | 1))
        blurred = cv2.GaussianBlur(work, (k_blur, k_blur), 0)
        work = ((blurred > 127).astype(np.uint8)) * 255

    cnts2, _ = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts2 = [c for c in cnts2 if cv2.contourArea(c) >= 24.0]
    if not cnts2:
        return None, 0.0, 0.0

    biggest = max(cnts2, key=cv2.contourArea)
    area_px = float(cv2.contourArea(biggest))
    hull = cv2.convexHull(biggest)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    solidity = area_px / hull_area

    pts_raw = biggest.reshape(-1, 2).astype(np.float32)
    if lbl in ("loose_allen_key", "cable_tie_tag"):
        pts = _resample_closed_ring(pts_raw, n_pts=56)
        pts = _chaikin_smooth_closed(pts, iterations=1)
        pts = 0.15 * np.roll(pts, 1, axis=0) + 0.70 * pts + 0.15 * np.roll(pts, -1, axis=0)
        pts = _resample_closed_ring(pts, n_pts=40)
    else:
        pts = _resample_closed_ring(pts_raw, n_pts=72)
        pts = _chaikin_smooth_closed(pts, iterations=2)
        pts = 0.22 * np.roll(pts, 1, axis=0) + 0.56 * pts + 0.22 * np.roll(pts, -1, axis=0)
        pts = _resample_closed_ring(pts, n_pts=48)

    pts = _ensure_cw_winding(pts)
    return pts, area_px, solidity


def _align_polygon_phase(ref_pts: np.ndarray, cand_pts: np.ndarray) -> np.ndarray:
    """Circularly rotate `cand_pts` indices to best align vertex-to-vertex with `ref_pts`."""
    if len(ref_pts) != len(cand_pts) or len(ref_pts) < 3:
        return cand_pts
    # Vectorized cyclic shift evaluation (for N<=48 this takes <0.05ms in NumPy)
    n = len(cand_pts)
    best_s = 0
    best_cost = float("inf")
    for s in range(n):
        shifted = np.roll(cand_pts, -s, axis=0)
        diff = ref_pts - shifted
        cost = float(np.sum(diff * diff))
        if cost < best_cost:
            best_cost = cost
            best_s = s
    return cand_pts if best_s == 0 else np.roll(cand_pts, -best_s, axis=0)


class TemporalMaskStabilizer:
    """
    Smooth temporal track stabilizer for live camera & video segmentation:
      1. Persistence Gate: weak/borderline detections (<0.62 conf) require >= 2 consecutive
         frames before appearing (kills 1-frame open-room noise flashes); strong detections
         (>=0.62 conf) appear immediately on frame 1.
      2. Stationary Deadband + Contour EMA: aligns vertices and damps jitter heavily when an
         object sits still (`centroid_shift < 8.5` & `rms_shift < 13.0`), while tracking fast
         hand sweeps crisply.
      3. Prompt Clear: drops unmatched tracks immediately when an object leaves the frame so
         contours never linger in mid-air over an empty room or desk.
    """

    def __init__(self) -> None:
        self._tracks: List[Dict[str, Any]] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()

    def is_track_active_for_label(self, label: str, centroid_norm: Sequence[float]) -> bool:
        cx, cy = float(centroid_norm[0]), float(centroid_norm[1])
        for tr in self._tracks:
            if tr["label"] == label and math.hypot(cx - tr["centroid"][0], cy - tr["centroid"][1]) < 240.0:
                return True
        return False

    def update(self, detections: List[Dict[str, Any]], instant_conf: float = 0.62) -> List[Dict[str, Any]]:
        if not detections:
            self._tracks.clear()
            return []

        used_ids = set()
        next_tracks: List[Dict[str, Any]] = []
        emitted: List[Dict[str, Any]] = []

        # Strongest first
        ordered = sorted(detections, key=lambda d: -float(d.get("confidence", 0.0)))
        for det in ordered:
            lbl = det["label"]
            pts = np.asarray(det["norm_polygon"], dtype=np.float32).reshape(-1, 2)
            cent = np.asarray(det["norm_centroid"], dtype=np.float32).reshape(2)
            conf = float(det["confidence"])

            best_tr = None
            best_dist = 240.0
            for tr in self._tracks:
                if tr["id"] in used_ids or tr["label"] != lbl:
                    continue
                dist = float(np.hypot(cent[0] - tr["centroid"][0], cent[1] - tr["centroid"][1]))
                if dist < best_dist:
                    best_dist = dist
                    best_tr = tr

            if best_tr is not None:
                used_ids.add(best_tr["id"])
                prev_pts = best_tr["pts"]
                if len(prev_pts) != len(pts):
                    pts = _resample_closed_ring(pts, len(prev_pts))
                pts = _ensure_cw_winding(pts)
                aligned = _align_polygon_phase(prev_pts, pts)

                c_shift = float(np.hypot(cent[0] - best_tr["centroid"][0], cent[1] - best_tr["centroid"][1]))
                rms_shift = float(np.sqrt(np.mean(np.sum((aligned - prev_pts) ** 2, axis=1))))

                # Stationary deadband vs fluid motion tracking
                if c_shift < 3.5 and rms_shift < 5.5:
                    # Rock-solid freeze inside micro-noise deadband
                    sm_pts = prev_pts.copy()
                    sm_cent = best_tr["centroid"].copy()
                elif c_shift < 8.5 and rms_shift < 13.0:
                    alpha = 0.16
                    sm_pts = (1.0 - alpha) * prev_pts + alpha * aligned
                    sm_cent = (1.0 - alpha) * best_tr["centroid"] + alpha * cent
                elif c_shift > 140.0 or rms_shift > 140.0:
                    alpha = 0.80
                    sm_pts = (1.0 - alpha) * prev_pts + alpha * aligned
                    sm_cent = (1.0 - alpha) * best_tr["centroid"] + alpha * cent
                else:
                    alpha = 0.50
                    sm_pts = (1.0 - alpha) * prev_pts + alpha * aligned
                    sm_cent = (1.0 - alpha) * best_tr["centroid"] + alpha * cent

                sm_conf = 0.55 * best_tr["conf"] + 0.45 * conf
                hits = best_tr["hits"] + 1
                tr_out = {
                    "id": best_tr["id"],
                    "label": lbl,
                    "pts": sm_pts,
                    "centroid": sm_cent,
                    "conf": sm_conf,
                    "hits": hits,
                }
                next_tracks.append(tr_out)

                if hits >= 2 or conf >= instant_conf:
                    emitted.append(self._materialize(det, sm_pts, sm_cent, sm_conf))
            else:
                tr_new = {
                    "id": self._next_id,
                    "label": lbl,
                    "pts": pts.copy(),
                    "centroid": cent.copy(),
                    "conf": conf,
                    "hits": 1,
                }
                self._next_id += 1
                next_tracks.append(tr_new)

                # Persistence gate: strong detections emit immediately; marginal <instant_conf wait 1 confirmation frame
                if conf >= instant_conf:
                    emitted.append(self._materialize(det, pts, cent, conf))

        self._tracks = next_tracks
        emitted.sort(key=lambda s: (-s["confidence"], s["norm_centroid"][1]))
        return emitted

    @staticmethod
    def _materialize(base: Dict[str, Any], pts: np.ndarray, cent: np.ndarray, conf: float) -> Dict[str, Any]:
        norm_poly = [[int(round(np.clip(x, 0, 1000))), int(round(np.clip(y, 0, 1000)))] for x, y in pts]
        norm_cent = [int(round(np.clip(cent[0], 0, 1000))), int(round(np.clip(cent[1], 0, 1000)))]
        # Recompute normalized area percentage from smoothed polygon in 0..1000 coordinates
        x = pts[:, 0]
        y = pts[:, 1]
        area_norm2 = abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))) * 0.5 / 1_000_000.0
        area_pct = round(area_norm2 * 100.0, 2)
        out = dict(base)
        out["confidence"] = round(float(conf), 3)
        out["norm_polygon"] = norm_poly
        out["polygons"] = [norm_poly]
        out["norm_centroid"] = norm_cent
        out["centroid"] = norm_cent
        out["vertex_count"] = len(norm_poly)
        out["mask_area_pct"] = area_pct
        out["area_ratio"] = round(area_pct / 100.0, 4)
        return out


class WikaSegmentationEngine:
    """Pure pixel-mask instance segmentation engine (smooth contour + centroid, zero boxes)."""

    def __init__(
        self,
        weights_path: str,
        device: str = "cuda:0",
        imgsz: int = 640,
    ):
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Segmentation weights not found: {weights_path}")

        self.weights_path = weights_path
        self.imgsz = imgsz
        self._is_onnx = weights_path.lower().endswith(".onnx")
        self._stabilizer = TemporalMaskStabilizer()
        self.model = None
        self._ort_sess = None
        self._ort_input_name = "images"

        if self._is_onnx:
            if ort is None:
                raise ImportError("onnxruntime is required to load .onnx segmentation weights.")
            self.device = "cpu"
            so = ort.SessionOptions()
            n_threads = int(os.environ.get("OMP_NUM_THREADS", "2"))
            so.intra_op_num_threads = max(1, n_threads)
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_sess = ort.InferenceSession(
                weights_path,
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            in_meta = self._ort_sess.get_inputs()[0]
            self._ort_input_name = in_meta.name
            in_shape = in_meta.shape
            onnx_hw = in_shape[2] if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 416
            self._infer_imgsz = int(onnx_hw)

            meta_map = self._ort_sess.get_modelmeta().custom_metadata_map or {}
            raw_names = meta_map.get("names")
            if raw_names:
                parsed = ast.literal_eval(raw_names)
                self.class_names = {int(k): str(v) for k, v in parsed.items()}
            else:
                self.class_names = {i: name for i, name in enumerate(SEG_CLASSES)}

            dummy = np.zeros((360, 480, 3), dtype=np.uint8)
            self._predict_onnx_compat(dummy, iou_threshold=0.50, conf_threshold=0.14)
            return

        if YOLO is None or torch is None:
            raise ImportError(
                "PyTorch & ultralytics are required for .pt weights; use .onnx weights for CPU-only deployment."
            )
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            print(f"[seg_runtime] CUDA unavailable; falling back from {device} to cpu.", flush=True)
            device = "cpu"
        self.device = device
        default_infer = 640 if str(self.device) != "cpu" else 480
        self._infer_imgsz = int(os.environ.get("WIKA_SEG_IMGSZ", str(default_infer)))
        self.model = YOLO(weights_path)
        self.class_names = self.model.names  # dict {int: str}

        warm_shapes = ((360, 640), (480, 640), (640, 480)) if str(self.device) != "cpu" else ((360, 480),)
        for hw in warm_shapes:
            dummy = np.zeros((hw[0], hw[1], 3), dtype=np.uint8)
            self.model.predict(dummy, imgsz=self._infer_imgsz, device=self.device, retina_masks=True, verbose=False)

    def _predict_onnx_compat(
        self,
        bgr: np.ndarray,
        iou_threshold: float = 0.50,
        conf_threshold: float = 0.14,
    ) -> Any:
        """Pure NumPy + OpenCV + ONNXRuntime YOLO-Seg inference & native mask decoder."""
        h, w = bgr.shape[:2]
        new_shape = self._infer_imgsz
        r = min(new_shape / max(1, h), new_shape / max(1, w))
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (w, h) != (nw, nh) else bgr
        lb = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        if lb.shape[0] != new_shape or lb.shape[1] != new_shape:
            lb = cv2.resize(lb, (new_shape, new_shape), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32) * np.float32(1.0 / 255.0)
        preds, protos = self._ort_sess.run(None, {self._ort_input_name: inp})

        nc = len(self.class_names)
        nm = int(protos.shape[1])
        mh, mw = int(protos.shape[2]), int(protos.shape[3])
        p = preds[0].T
        boxes_cxcywh = p[:, :4]
        cls_scores = p[:, 4:4 + nc]
        mask_coeffs = p[:, 4 + nc:4 + nc + nm]

        cids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cids)), cids]
        keep = confs >= float(conf_threshold)
        if not np.any(keep):
            return SimpleNamespace(boxes=None, masks=None)

        boxes_cxcywh = boxes_cxcywh[keep]
        confs = confs[keep]
        cids = cids[keep]
        mask_coeffs = mask_coeffs[keep]

        x1_lb = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
        y1_lb = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5
        x2_lb = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5
        y2_lb = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5

        off = cids.astype(np.float32) * 4096.0
        boxes_for_nms = [
            [
                float(x1_lb[i] + off[i]),
                float(y1_lb[i] + off[i]),
                float(boxes_cxcywh[i, 2]),
                float(boxes_cxcywh[i, 3]),
            ]
            for i in range(len(confs))
        ]
        idxs = cv2.dnn.NMSBoxes(boxes_for_nms, confs.tolist(), float(conf_threshold), float(iou_threshold))
        idxs = np.asarray(idxs, dtype=np.int64).reshape(-1) if len(idxs) else np.empty((0,), dtype=np.int64)
        if len(idxs) == 0:
            return SimpleNamespace(boxes=None, masks=None)

        idxs = idxs[np.argsort(-confs[idxs])[:30]]
        protos_flat = protos[0].reshape(nm, mh * mw)
        proto_logits = (mask_coeffs[idxs] @ protos_flat).reshape(-1, mh, mw)

        sx = (r * mw) / float(new_shape)
        sy = (r * mh) / float(new_shape)
        tx0 = left * (mw / float(new_shape)) + 0.5 * sx - 0.5
        ty0 = top * (mh / float(new_shape)) + 0.5 * sy - 0.5

        sel_confs: List[float] = []
        sel_cids: List[int] = []
        masks_list: List[np.ndarray] = []
        polys_xy: List[np.ndarray] = []

        for k, i in enumerate(idxs):
            cid_i = int(cids[i])
            conf_i = float(confs[i])
            lbl_i = self.class_names.get(cid_i, str(cid_i))
            # Skip heavy mask warp/contour decode on weak background boxes that fail class thresholds
            if conf_i < (0.18 if lbl_i == "loose_allen_key" else 0.25):
                continue
            bx1 = max(0, min(w - 1, int(math.floor((float(x1_lb[i]) - left) / r))))
            by1 = max(0, min(h - 1, int(math.floor((float(y1_lb[i]) - top) / r))))
            bx2 = max(bx1 + 1, min(w, int(math.ceil((float(x2_lb[i]) - left) / r))))
            by2 = max(by1 + 1, min(h, int(math.ceil((float(y2_lb[i]) - top) / r))))
            bw = bx2 - bx1
            bh = by2 - by1

            # Warp only inside the predicted box directly to native pixel resolution
            m_inv = np.array(
                [[sx, 0.0, tx0 + bx1 * sx], [0.0, sy, ty0 + by1 * sy]],
                dtype=np.float32,
            )
            crop_logit = cv2.warpAffine(
                proto_logits[k],
                m_inv,
                (bw, bh),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            crop_prob = 1.0 / (1.0 + np.exp(-np.clip(crop_logit, -20.0, 20.0)))
            bin_u8 = (crop_prob > 0.5).astype(np.uint8)
            cnts, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            largest = max(cnts, key=cv2.contourArea)
            if len(largest) < 3 or cv2.contourArea(largest) < 4.0:
                continue

            full_mask = np.zeros((h, w), dtype=np.float32)
            full_mask[by1:by2, bx1:bx2] = crop_prob

            poly = largest.reshape(-1, 2).astype(np.float32)
            poly[:, 0] += float(bx1)
            poly[:, 1] += float(by1)

            sel_confs.append(conf_i)
            sel_cids.append(cid_i)
            masks_list.append(full_mask)
            polys_xy.append(poly)

        if not masks_list:
            return SimpleNamespace(boxes=None, masks=None)

        boxes_ns = _OnnxBoxesShim(
            conf=_OnnxArrayShim(np.asarray(sel_confs, dtype=np.float32)),
            cls=_OnnxArrayShim(np.asarray(sel_cids, dtype=np.int64)),
        )
        masks_ns = SimpleNamespace(
            data=_OnnxArrayShim(np.stack(masks_list, axis=0)),
            xy=polys_xy,
        )
        return SimpleNamespace(boxes=boxes_ns, masks=masks_ns)

    def reset_stabilizer(self) -> None:
        self._stabilizer.reset()

    def _per_class_min_conf(self, lbl: str, conf_threshold: float) -> float:
        if lbl in ("front_plate", "rating_plate"):
            return max(conf_threshold, 0.44)
        if lbl == "loose_allen_key":
            return max(min(conf_threshold, 0.28), 0.26)
        if lbl == "cable_tie_tag":
            return min(conf_threshold, 0.36)
        if lbl == "manual":
            return min(conf_threshold, 0.36)
        if lbl == "empty_cover_only":
            return max(min(conf_threshold, 0.44), 0.42)
        if lbl == "allen_key_in_cover":
            return max(conf_threshold, 0.50)
        if lbl == "flow_detector":
            return max(conf_threshold, 0.46)
        return conf_threshold

    def detect(
        self,
        image: Union[Image.Image, np.ndarray],
        categories: Optional[Sequence[str]] = None,
        conf_threshold: float = 0.44,
        iou_threshold: float = 0.50,
        stabilize: Optional[bool] = None,
    ) -> Dict:
        t0 = time.time()
        if isinstance(image, np.ndarray):
            bgr = image
            orig_h, orig_w = bgr.shape[:2]
            h, w = orig_h, orig_w
            cap_dim = max(960, self._infer_imgsz)
            max_dim = max(w, h)
            if max_dim > cap_dim:
                nw = max(32, int(round(w * float(cap_dim) / max_dim)))
                nh = max(32, int(round(h * float(cap_dim) / max_dim)))
                bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                h, w = bgr.shape[:2]
        else:
            rgb_pil = image.convert("RGB")
            orig_w, orig_h = rgb_pil.size
            cap_dim = max(960, self._infer_imgsz)
            max_dim = max(orig_w, orig_h)
            if max_dim > cap_dim:
                rgb_pil = rgb_pil.resize(
                    (
                        max(32, int(round(orig_w * float(cap_dim) / max_dim))),
                        max(32, int(round(orig_h * float(cap_dim) / max_dim))),
                    ),
                    Image.Resampling.BILINEAR,
                )
            rgb = np.asarray(rgb_pil)
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        frame_area = float(max(1, h * w))

        allowed = set(categories) if categories else set(self.class_names.values())
        use_stab = True if stabilize is None else bool(stabilize)

        # Native-resolution masks (`retina_masks=True` or pure ONNX box-warp) avoid blocky contours
        if self._is_onnx:
            results = self._predict_onnx_compat(bgr, iou_threshold=iou_threshold, conf_threshold=0.14)
        else:
            results = self.model.predict(
                bgr,
                imgsz=self._infer_imgsz,
                conf=0.14,
                iou=iou_threshold,
                device=self.device,
                retina_masks=True,
                verbose=False,
            )[0]

        raw_items: List[Dict[str, Any]] = []
        low_pouch_hints: List[Dict[str, Any]] = []
        if results.masks is not None and results.boxes is not None and len(results.boxes) > 0:
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy().astype(int)
            masks_t = results.masks.data
            polys_xy = results.masks.xy

            for idx in range(len(clss)):
                cid = int(clss[idx])
                lbl = self.class_names.get(cid, str(cid))
                conf = float(confs[idx])

                # Quick raw polygon area & hint capture before heavy raster smoothing
                raw_poly = polys_xy[idx]
                if raw_poly is None or len(raw_poly) < 3:
                    continue
                pts_fast = raw_poly.astype(np.float32)

                if lbl == "loose_allen_key":
                    low_pouch_hints.append({"label": lbl, "conf": conf, "pts": pts_fast})

                if lbl not in allowed:
                    continue

                base_min_c = self._per_class_min_conf(lbl, conf_threshold)
                if conf < base_min_c * 0.72:
                    continue

                # Extract clean high-resolution mask & smooth contour
                m_np = masks_t[idx].cpu().numpy()
                if m_np.shape[0] != h or m_np.shape[1] != w:
                    m_np = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_LINEAR)
                m_u8 = ((m_np > 0.50).astype(np.uint8)) * 255

                smooth_pts, area_px, solidity = _smooth_mask_to_polygon(m_u8, lbl)
                if smooth_pts is None or area_px < 24.0:
                    continue

                area_ratio = area_px / frame_area
                min_area_r = (
                    0.0012
                    if lbl in ("loose_allen_key", "cable_tie_tag")
                    else (0.020 if lbl == "allen_key_in_cover" else 0.0040)
                )
                max_area_r = 0.62 if lbl in ("allen_key_in_cover", "empty_cover_only") else 0.88
                if area_ratio < min_area_r or area_ratio > max_area_r:
                    continue

                min_sol = MIN_CLASS_SOLIDITY.get(lbl, 0.55)
                if solidity < min_sol:
                    continue

                cx_norm = float(smooth_pts[:, 0].mean() / w * 1000.0)
                cy_norm = float(smooth_pts[:, 1].mean() / h * 1000.0)

                # Hysteresis: strict for Stage-2 Allen key inside cover so weak/ambiguous flashes cannot pass
                hyst_scale = 0.90 if lbl == "allen_key_in_cover" else 0.78
                if conf < base_min_c:
                    if not (use_stab and self._stabilizer.is_track_active_for_label(lbl, (cx_norm, cy_norm)) and conf >= base_min_c * hyst_scale):
                        continue

                raw_items.append({"label": lbl, "conf": conf, "pts": smooth_pts})

        raw_items = _refine_distant_pouch_items(raw_items, low_pouch_hints, frame_area)
        merged_items = _merge_same_class_fragments(raw_items, w, h)

        segments: List[Dict[str, Any]] = []
        for item in merged_items:
            lbl = item["label"]
            conf = float(item["conf"])
            pts = np.asarray(item["pts"], dtype=np.float32).reshape(-1, 2)

            area_px = float(cv2.contourArea(pts.reshape(-1, 1, 2)))
            if area_px < 24.0:
                continue
            area_pct = round(area_px / frame_area * 100.0, 2)

            # Re-ensure smooth equidistant closed contour after any fragment merge
            n_target = 40 if lbl in ("loose_allen_key", "cable_tie_tag") else 48
            if len(pts) != n_target:
                pts = _resample_closed_ring(pts, n_pts=n_target)
            pts = _ensure_cw_winding(pts)

            norm_poly: List[List[int]] = [
                [
                    int(round(np.clip(px / w * 1000.0, 0, 1000))),
                    int(round(np.clip(py / h * 1000.0, 0, 1000))),
                ]
                for px, py in pts
            ]

            M = cv2.moments(pts.reshape(-1, 1, 2))
            if M["m00"] > 1e-3:
                cx_px = float(M["m10"] / M["m00"])
                cy_px = float(M["m01"] / M["m00"])
            else:
                cx_px = float(pts[:, 0].mean())
                cy_px = float(pts[:, 1].mean())

            norm_centroid = [
                int(round(np.clip(cx_px / w * 1000.0, 0, 1000))),
                int(round(np.clip(cy_px / h * 1000.0, 0, 1000))),
            ]

            segments.append(
                {
                    "label": lbl,
                    "class_name": lbl,
                    "friendly_name": FRIENDLY_NAMES.get(lbl, lbl),
                    "confidence": round(conf, 3),
                    "mask_area_pct": area_pct,
                    "area_ratio": round(area_pct / 100.0, 4),
                    "norm_centroid": norm_centroid,
                    "centroid": norm_centroid,
                    "norm_polygon": norm_poly,
                    "polygons": [norm_poly],
                    "vertex_count": len(norm_poly),
                }
            )

        segments = _suppress_conflicting_pouch_masks(segments, bgr)
        segments = _suppress_packed_ubolt_loose_key(segments)
        if use_stab:
            instant_c = 0.48 if self._is_onnx else 0.62
            segments = self._stabilizer.update(segments, instant_conf=instant_c)
        else:
            segments.sort(key=lambda s: (-s["confidence"], s["norm_centroid"][1]))

        elapsed = round(time.time() - t0, 4)

        raw_str = (
            " · ".join(
                f"{s['label']}({int(round(s['confidence']*100))}%, area={s['mask_area_pct']}%, pts={s['vertex_count']})"
                for s in segments
            )
            if segments
            else "<mask>empty_scene</mask>"
        )

        return {
            "prompt": "Pure Smooth Stabilized Segmentation (YOLO11m-Seg v3)",
            "raw_answer": raw_str,
            "detections": segments,
            "latency_sec": elapsed,
            "image_size": [orig_w, orig_h],
        }


def _refine_distant_pouch_items(
    items: List[Dict],
    hints: List[Dict],
    frame_area: float,
) -> List[Dict]:
    """
    On distant overhead views (pouch < 16% of frame), promote `empty_cover_only` to
    `allen_key_in_cover` only when a co-detected Allen key is strongly inside the pouch.
    """
    for it in items:
        if it["label"] != "empty_cover_only":
            continue
        pts = it["pts"].reshape(-1, 1, 2)
        area = float(cv2.contourArea(pts))
        if area / frame_area > 0.16:
            continue
        hull = cv2.convexHull(pts)
        hull_area = max(1.0, float(cv2.contourArea(hull)))
        solidity = area / hull_area
        x, y, bw, bh = cv2.boundingRect(hull.astype(np.int32))

        co_key = False
        for h_it in hints:
            hx = float(h_it["pts"][:, 0].mean())
            hy = float(h_it["pts"][:, 1].mean())
            if (x - 0.15 * bw) <= hx <= (x + 1.15 * bw) and (y - 0.15 * bh) <= hy <= (y + 1.2 * bh):
                if h_it["conf"] >= 0.50:
                    co_key = True
                    break
        if co_key:
            it["label"] = "allen_key_in_cover"
            it["pts"] = _ensure_cw_winding(_resample_closed_ring(hull.reshape(-1, 2).astype(np.float32), 48))
    return items


def _merge_same_class_fragments(items: List[Dict], w: int, h: int) -> List[Dict]:
    """Merge split mask fragments belonging to the same physical part into one smooth unified mask."""
    if len(items) <= 1:
        return items

    by_lbl: Dict[str, List[Dict]] = {}
    for it in items:
        by_lbl.setdefault(it["label"], []).append(it)

    merged: List[Dict] = []
    for lbl, group in by_lbl.items():
        if len(group) == 1:
            merged.append(group[0])
            continue
        group.sort(key=lambda x: -x["conf"])
        kept: List[Dict] = []
        for cand in group:
            c_pts = cand["pts"]
            cx1, cy1 = float(c_pts[:, 0].min()), float(c_pts[:, 1].min())
            cx2, cy2 = float(c_pts[:, 0].max()), float(c_pts[:, 1].max())
            pad = max(5, int(min(w, h) * (0.045 if lbl == "loose_allen_key" else 0.02)))
            absorbed = False
            for prev in kept:
                p_pts = prev["pts"]
                if (
                    cx1 > float(p_pts[:, 0].max()) + pad * 2
                    or cx2 < float(p_pts[:, 0].min()) - pad * 2
                    or cy1 > float(p_pts[:, 1].max()) + pad * 2
                    or cy2 < float(p_pts[:, 1].min()) - pad * 2
                ):
                    continue
                m_cand = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(m_cand, [c_pts.astype(np.int32)], 255)
                m_prev = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(m_prev, [p_pts.astype(np.int32)], 255)
                kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
                touch = cv2.bitwise_and(cv2.dilate(m_prev, kern), m_cand).any()
                if touch:
                    union = cv2.bitwise_or(m_prev, m_cand)
                    if lbl == "loose_allen_key":
                        union = cv2.morphologyEx(
                            union,
                            cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad + 1, pad + 1)),
                        )
                    sm_pts, _, _ = _smooth_mask_to_polygon(union, lbl)
                    if sm_pts is not None:
                        prev["pts"] = sm_pts
                    absorbed = True
                    break
            if not absorbed:
                kept.append(cand)
        merged.extend(kept)
    return merged


def _measure_steel_shank_in_pouch(bgr: np.ndarray, norm_polygon: List[List[int]]) -> Tuple[float, float]:
    """Measure dark/metallic low-saturation L-bar evidence inside a standalone pouch polygon."""
    if bgr is None or len(norm_polygon) < 3:
        return 0.0, 0.0
    h, w = bgr.shape[:2]
    pts = np.array([[int(round(px / 1000.0 * w)), int(round(py / 1000.0 * h))] for px, py in norm_polygon], dtype=np.int32)
    x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
    x2, y2 = min(w, int(pts[:, 0].max())), min(h, int(pts[:, 1].max()))
    if (x2 - x1) < 24 or (y2 - y1) < 24:
        return 0.0, 0.0

    roi = bgr[y1:y2, x1:x2]
    rh0, rw0 = roi.shape[:2]
    sc = 220.0 / max(rh0, rw0)
    rz = cv2.resize(roi, (max(24, int(round(rw0 * sc))), max(24, int(round(rh0 * sc)))))
    rh, rw = rz.shape[:2]

    hsv = cv2.cvtColor(rz, cv2.COLOR_BGR2HSV)
    h_c, s_c, v_c = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_c, g_c, r_c = cv2.split(rz)
    red_stripe = ((r_c.astype(np.int16) - g_c.astype(np.int16)) > 35) & (s_c > 85)
    yellow_sticker = (s_c > 95) & (h_c >= 12) & (h_c <= 42) & (v_c > 110)

    interior = np.zeros((rh, rw), dtype=np.uint8)
    my, mx = max(2, int(rh * 0.10)), max(2, int(rw * 0.06))
    interior[my:max(my + 2, rh - max(2, int(rh * 0.06))), mx:max(mx + 2, rw - mx)] = 255

    gray = cv2.cvtColor(rz, cv2.COLOR_BGR2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    cand = (blackhat >= 28) & (s_c < 90) & (~red_stripe) & (interior > 0)

    lines = cv2.HoughLinesP(
        cand.astype(np.uint8) * 255,
        1,
        np.pi / 180,
        threshold=18,
        minLineLength=max(26, int(max(rh, rw) * 0.22)),
        maxLineGap=6,
    )
    max_line_len = 0.0
    if lines is not None:
        for l in lines.reshape(-1, 4):
            lx1, ly1, lx2, ly2 = [int(v) for v in l]
            if max(ly1, ly2) < rh * 0.20 and abs(ly2 - ly1) < 8:
                continue
            max_line_len = max(max_line_len, float(np.hypot(lx2 - lx1, ly2 - ly1)))

    cand_no_yel = (cand & (~yellow_sticker)).astype(np.uint8) * 255
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cand_no_yel)
    best_span = 0.0
    for i in range(1, n_lbl):
        area = stats[i, cv2.CC_STAT_AREA]
        bw_c = stats[i, cv2.CC_STAT_WIDTH]
        bh_c = stats[i, cv2.CC_STAT_HEIGHT]
        span = float(np.hypot(bw_c, bh_c))
        if area >= 40 and span >= max(rh, rw) * 0.25:
            best_span = max(best_span, span)

    denom = float(max(rh, rw))
    return max_line_len / denom, best_span / denom


def _poly_bbox_norm(poly: List[List[int]]) -> Tuple[int, int, int, int]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _is_near_flow_detector(pouch_poly: List[List[int]], fd_boxes: List[Tuple[int, int, int, int]], pad: int = 60) -> bool:
    if not fd_boxes or not pouch_poly:
        return False
    px1, py1, px2, py2 = _poly_bbox_norm(pouch_poly)
    for fx1, fy1, fx2, fy2 in fd_boxes:
        if not (px2 < fx1 - pad or px1 > fx2 + pad or py2 < fy1 - pad or py1 > fy2 + pad):
            return True
    return False


def _measure_yellow_sticker_ratio(bgr: Optional[np.ndarray], norm_polygon: List[List[int]]) -> float:
    """Measure fraction of yellow CAUTION sticker pixels inside a pouch polygon."""
    if bgr is None or not norm_polygon:
        return 0.0
    h, w = bgr.shape[:2]
    pts = np.array([[int(round(px / 1000.0 * w)), int(round(py / 1000.0 * h))] for px, py in norm_polygon], dtype=np.int32)
    x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
    x2, y2 = min(w, int(pts[:, 0].max())), min(h, int(pts[:, 1].max()))
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return 0.0
    roi = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yel = (hsv[:, :, 1] > 85) & (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 2] > 95)
    return float(yel.mean())


def _has_steel_shank_in_pouch(bgr: Optional[np.ndarray], poly: List[List[int]]) -> bool:
    ln_r, span_r = _measure_steel_shank_in_pouch(bgr, poly)
    return (ln_r >= 0.40 and span_r >= 0.45) or (ln_r >= 0.50)


def _suppress_conflicting_pouch_masks(segments: List[Dict], bgr: Optional[np.ndarray] = None) -> List[Dict]:
    pouch_classes = {"allen_key_in_cover", "empty_cover_only"}
    pouches = [s for s in segments if s["label"] in pouch_classes]
    if not pouches:
        return segments

    others = [s for s in segments if s["label"] not in pouch_classes]
    kit_boxes = [
        _poly_bbox_norm(s["norm_polygon"])
        for s in others
        if s["label"] in ("flow_detector", "cable_tie_tag", "manual", "front_plate") and s.get("norm_polygon")
    ]

    clusters: List[List[Dict]] = []
    for cand in pouches:
        cx1, cy1 = cand["norm_centroid"]
        placed = False
        for cl in clusters:
            cx2, cy2 = cl[0]["norm_centroid"]
            if abs(cx1 - cx2) < 160 and abs(cy1 - cy2) < 160:
                cl.append(cand)
                placed = True
                break
        if not placed:
            clusters.append([cand])

    kept_pouches: List[Dict] = []
    for cl in clusters:
        in_cov = [s for s in cl if s["label"] == "allen_key_in_cover"]
        empty = [s for s in cl if s["label"] == "empty_cover_only"]
        ref_poly = (in_cov[0] if in_cov else empty[0]).get("norm_polygon") or []
        near_kit = _is_near_flow_detector(ref_poly, kit_boxes, pad=60)

        if in_cov and empty:
            best_in = max(in_cov, key=lambda s: s["confidence"])
            best_emp = max(empty, key=lambda s: s["confidence"])
            if not near_kit and bgr is not None:
                if best_in["confidence"] >= 0.56 and _has_steel_shank_in_pouch(bgr, best_in["norm_polygon"]):
                    kept_pouches.append(best_in)
                else:
                    kept_pouches.append(best_emp)
                continue
            # Packed unit conflict: empty cover wins unless filled pouch clearly dominates by >= +12% and >= 62%
            if best_in["confidence"] >= 0.62 and best_in["confidence"] >= best_emp["confidence"] + 0.12:
                kept_pouches.append(best_in)
            else:
                kept_pouches.append(best_emp)
        elif in_cov:
            best_in = max(in_cov, key=lambda s: s["confidence"])
            # Guard small/medium standalone desk/hand pouches when empty_cover_only did not co-fire:
            # - Tiny white-back pouches (area <= 6.8%, no yellow caution front) fail steel check even up to 86%
            # - Larger pouches (<= 10%) without yellow caution sticker or steel shank fail below 78%
            if not near_kit and bgr is not None:
                ar = float(best_in.get("area_ratio", 0.0))
                conf_v = float(best_in["confidence"])
                yel_r = _measure_yellow_sticker_ratio(bgr, best_in["norm_polygon"]) if ar <= 0.10 else 0.0
                tiny_desk_fp = ar <= 0.068 and conf_v < 0.86
                med_white_fp = ar <= 0.10 and conf_v < 0.78 and yel_r < 0.15
                if (tiny_desk_fp or med_white_fp) and not _has_steel_shank_in_pouch(bgr, best_in["norm_polygon"]):
                    demoted = dict(best_in)
                    demoted["label"] = "empty_cover_only"
                    demoted["class_name"] = "empty_cover_only"
                    demoted["friendly_name"] = FRIENDLY_NAMES["empty_cover_only"]
                    demoted["confidence"] = round(max(0.65, conf_v * 0.85), 3)
                    kept_pouches.append(demoted)
                    continue
            kept_pouches.append(best_in)
        else:
            kept_pouches.append(max(cl, key=lambda s: s["confidence"]))
    return others + kept_pouches


def _suppress_packed_ubolt_loose_key(segments: List[Dict]) -> List[Dict]:
    """
    Prevent shiny chrome U-bolts or plastic packing edges overlapping a packed
    `flow_detector` / `allen_key_in_cover` from false-triggering `loose_allen_key`.
    True loose Allen keys are placed separately outside the packed unit/cover.
    """
    loose = [s for s in segments if s["label"] == "loose_allen_key"]
    pack_anchors = [s for s in segments if s["label"] in ("allen_key_in_cover", "flow_detector")]
    if not loose or not pack_anchors:
        return segments

    keep: List[Dict] = [s for s in segments if s["label"] != "loose_allen_key"]
    sz = 200
    anchor_mask = np.zeros((sz, sz), dtype=np.uint8)
    for anc in pack_anchors:
        ap = np.array(
            [[int(round(px / 1000.0 * sz)), int(round(py / 1000.0 * sz))] for px, py in anc["norm_polygon"]],
            dtype=np.int32,
        )
        if len(ap) >= 3:
            cv2.fillPoly(anchor_mask, [ap], 1)

    for lk in loose:
        lp = np.array(
            [[int(round(px / 1000.0 * sz)), int(round(py / 1000.0 * sz))] for px, py in lk["norm_polygon"]],
            dtype=np.int32,
        )
        if len(lp) < 3:
            continue
        lm = np.zeros((sz, sz), dtype=np.uint8)
        cv2.fillPoly(lm, [lp], 1)
        l_area = max(1, int(lm.sum()))
        overlap = int(np.logical_and(lm, anchor_mask).sum()) / float(l_area)
        # Drop if >= 35% of the detected metallic key silhouette lies inside the packed unit or pouch
        if overlap >= 0.35:
            continue
        keep.append(lk)
    return keep


def render_segmentation(image: Image.Image, segments: List[Dict]) -> Image.Image:
    """
    Pure pixel-mask & smooth contour rendering — NO rectangular bounding boxes anywhere!
    Draws translucent filled polygon masks, crisp glowing contour outlines, and centroid pills.
    """
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    overlay = rgb.copy()
    line_w = max(2, int(round(min(w, h) * 0.004)))

    # 1) Translucent pixel-mask fill
    for seg in segments:
        col = SEG_COLORS.get(seg["label"], (34, 197, 94))
        npoly = seg.get("norm_polygon") or []
        if len(npoly) >= 3:
            pts = np.array(
                [[int(round(px / 1000.0 * w)), int(round(py / 1000.0 * h))] for px, py in npoly],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [pts], col)

    blended = cv2.addWeighted(overlay, 0.36, rgb, 0.64, 0)

    # 2) Crisp anti-aliased smooth contour outline (zero rectangular boxes!)
    for seg in segments:
        col = SEG_COLORS.get(seg["label"], (34, 197, 94))
        npoly = seg.get("norm_polygon") or []
        if len(npoly) >= 3:
            pts = np.array(
                [[int(round(px / 1000.0 * w)), int(round(py / 1000.0 * h))] for px, py in npoly],
                dtype=np.int32,
            )
            cv2.polylines(blended, [pts], isClosed=True, color=(255, 255, 255), thickness=line_w + 2, lineType=cv2.LINE_AA)
            cv2.polylines(blended, [pts], isClosed=True, color=col, thickness=line_w, lineType=cv2.LINE_AA)

    # 3) Floating rounded pill badge anchored at the mask centroid
    vis = Image.fromarray(blended)
    draw = ImageDraw.Draw(vis)
    font_size = max(13, int(round(min(w, h) * 0.020)))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    for seg in segments:
        lbl = seg["label"]
        col = SEG_COLORS.get(lbl, (34, 197, 94))
        conf = seg.get("confidence", 1.0)
        title = FRIENDLY_NAMES.get(lbl, lbl)
        caption = f"{title} {int(round(conf * 100))}%"

        ncx, ncy = seg.get("norm_centroid", [500, 500])
        cx = int(round(ncx / 1000.0 * w))
        cy = int(round(ncy / 1000.0 * h))

        tbox = draw.textbbox((0, 0), caption, font=font)
        tw, th = tbox[2] - tbox[0], tbox[3] - tbox[1]
        pad_x, pad_y = 8, 4
        rx1 = max(4, min(w - tw - pad_x * 2 - 4, cx - (tw // 2) - pad_x))
        ry1 = max(4, min(h - th - pad_y * 2 - 4, cy - (th // 2) - pad_y))
        rx2 = rx1 + tw + pad_x * 2
        ry2 = ry1 + th + pad_y * 2

        draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=8, fill=col, outline=(255, 255, 255), width=1)
        draw.text((rx1 + pad_x, ry1 + pad_y - 1), caption, fill=(255, 255, 255), font=font)

    return vis
