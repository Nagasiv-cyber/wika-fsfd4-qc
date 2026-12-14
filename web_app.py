"""
web_app.py - 30-Second 4-Stage Guided Pure Image Segmentation QC Station (WIKA FSFD 4).
Runs on http://localhost:7860 inside WSL2 eagle-env (RTX 3050 6GB).

Guided Sequential Employee Flow (40.0s Max Window, Pure Pixel-Mask Segmentation — NO Boxes):
  Stage 1/4: Approve Flow Detector (`flow_detector`) -> Starts 40.0s Max Countdown Timer
  Stage 2/4: Verify Allen Key is IN Cover (`allen_key_in_cover`)
             - Explicitly flags & blocks `empty_cover_only` ("Empty Cover — No Allen Key!")
             - Explicitly flags & blocks `loose_allen_key` ("Loose Allen Key — Not in Cover!")
  Stage 3/4: Verify WIKA Operating Manual (`manual`)
  Stage 4/4: Verify Silver Front Rating Plate (`front_plate`)
  -> At the end of every check ("at last"), explicitly states AND announces aloud what is missing
     (if anything is missing), stitches a 4-Panel Pure-Segmentation Proof Image (for both APPROVED
     and REJECTED/MISSING sets), and logs SET-XXX to qc_guided_sets.csv!
"""
import base64
import csv
import datetime
import inspect
import io
import json
import os
import textwrap
import threading
from typing import Any, Dict, List, Optional

try:
    import torch
except ImportError:
    torch = None
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image, ImageDraw, ImageFont

from guided_flow import (
    MAX_WINDOW_SEC,
    STAGE_TITLES,
    evaluate_photo,
    format_spoken_missing_announcement,
)
from seg_runtime import (
    FRIENDLY_NAMES,
    SEG_CLASSES,
    SEG_COLORS,
    WikaSegmentationEngine,
    render_segmentation,
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_PHOTOS = os.environ.get("WIKA_PHOTOS_DIR", "").strip()
_WIN_PHOTOS = "/mnt/c/Users/Administrator/Downloads/photos"
_SAMPLE_PHOTOS = os.path.join(PROJECT_DIR, "sample_photos")
PHOTOS_DIR = (
    _ENV_PHOTOS
    if (_ENV_PHOTOS and os.path.isdir(_ENV_PHOTOS))
    else (_WIN_PHOTOS if os.path.isdir(_WIN_PHOTOS) else _SAMPLE_PHOTOS)
)
SEG_V7_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v7", "best.pt")
SEG_V7_SMALL_INT8_ONNX = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11s_seg_v7", "best_int8.onnx")
SEG_V7_SMALL_ONNX = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11s_seg_v7", "best.onnx")
SEG_V7_NANO_ONNX = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11n_seg_v7", "best.onnx")
SEG_V6_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v6", "best.pt")
SEG_V5_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v5", "best.pt")
SEG_V4_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v4", "best.pt")
SEG_V3_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v3", "best.pt")
SEG_V2_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2", "best.pt")
SEG_V1_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg", "best.pt")
SEG_V7_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v7", "metrics.json")
SEG_V7_SMALL_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11s_seg_v7", "metrics.json")
SEG_V7_NANO_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11n_seg_v7", "metrics.json")
SEG_V6_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v6", "metrics.json")
SEG_V5_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v5", "metrics.json")
SEG_V4_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v4", "metrics.json")
SEG_V3_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v3", "metrics.json")
SEG_V2_METRICS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2", "metrics.json")

LIVE_LOG_DIR = os.environ.get("WIKA_OUTPUTS_DIR", os.path.join(PROJECT_DIR, "outputs", "live_qc_logs"))
SET_PROOFS_DIR = os.path.join(LIVE_LOG_DIR, "guided_set_proofs")
VIDEO_OUT_DIR = os.path.join(LIVE_LOG_DIR, "annotated_videos")
SETS_CSV_PATH = os.path.join(LIVE_LOG_DIR, "qc_guided_sets.csv")
os.makedirs(SET_PROOFS_DIR, exist_ok=True)
os.makedirs(VIDEO_OUT_DIR, exist_ok=True)
PORT = int(os.environ.get("PORT", "7860"))

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

app = FastAPI(title="WIKA FSFD 4 · 40s 4-Stage Pure Image Segmentation QC Station")

_SEG_ENGINE: Optional[WikaSegmentationEngine] = None
_GPU_LOCK = threading.Lock()
_CSV_LOCK = threading.Lock()


def _has_cuda() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def get_active_weights() -> str:
    """Use full GPU v7 (.pt) when CUDA is available; use ultra-fast PyTorch-free ONNX on CPU/Render."""
    if _has_cuda() and os.path.isfile(SEG_V7_WEIGHTS):
        return SEG_V7_WEIGHTS
    if not _has_cuda():
        env_onnx = os.environ.get("WIKA_ONNX_WEIGHTS", "").strip()
        if env_onnx and os.path.isfile(env_onnx):
            return env_onnx
        if os.environ.get("WIKA_PREFER_FP32", "0") != "1" and os.path.isfile(SEG_V7_SMALL_INT8_ONNX):
            return SEG_V7_SMALL_INT8_ONNX
        if os.path.isfile(SEG_V7_SMALL_ONNX):
            return SEG_V7_SMALL_ONNX
        if os.path.isfile(SEG_V7_NANO_ONNX):
            return SEG_V7_NANO_ONNX
    if os.path.isfile(SEG_V7_WEIGHTS):
        return SEG_V7_WEIGHTS
    if os.path.isfile(SEG_V6_WEIGHTS):
        return SEG_V6_WEIGHTS
    if os.path.isfile(SEG_V5_WEIGHTS):
        return SEG_V5_WEIGHTS
    if os.path.isfile(SEG_V4_WEIGHTS):
        return SEG_V4_WEIGHTS
    if os.path.isfile(SEG_V3_WEIGHTS):
        return SEG_V3_WEIGHTS
    if os.path.isfile(SEG_V2_WEIGHTS):
        return SEG_V2_WEIGHTS
    return SEG_V1_WEIGHTS


def _get_weights_version(wpath: str) -> str:
    if wpath in (SEG_V7_SMALL_ONNX, SEG_V7_SMALL_INT8_ONNX):
        return "v7-small-onnx"
    if wpath == SEG_V7_NANO_ONNX:
        return "v7-nano-onnx"
    if wpath == SEG_V7_WEIGHTS:
        return "v7"
    if wpath == SEG_V6_WEIGHTS:
        return "v6"
    if wpath == SEG_V5_WEIGHTS:
        return "v5"
    if wpath == SEG_V4_WEIGHTS:
        return "v4"
    if wpath == SEG_V3_WEIGHTS:
        return "v3"
    if wpath == SEG_V2_WEIGHTS:
        return "v2"
    return "v1"


def _load_active_metrics() -> Optional[Dict[str, Any]]:
    active_m = os.path.join(os.path.dirname(get_active_weights()), "metrics.json")
    for mpath in (active_m, SEG_V7_METRICS, SEG_V7_SMALL_METRICS, SEG_V7_NANO_METRICS, SEG_V6_METRICS, SEG_V5_METRICS, SEG_V4_METRICS, SEG_V3_METRICS, SEG_V2_METRICS):
        if os.path.isfile(mpath):
            try:
                with open(mpath, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return None


def get_seg_engine() -> WikaSegmentationEngine:
    global _SEG_ENGINE
    wpath = get_active_weights()
    if _SEG_ENGINE is None or _SEG_ENGINE.weights_path != wpath:
        dev = "cuda:0" if _has_cuda() else "cpu"
        _SEG_ENGINE = WikaSegmentationEngine(wpath, device=dev, imgsz=832)
    return _SEG_ENGINE


def _reset_engine_stabilizer(engine: Any) -> bool:
    if engine is not None and hasattr(engine, "reset_stabilizer"):
        engine.reset_stabilizer()
        return True
    return False


def _engine_detect(
    engine: Any,
    img: Image.Image,
    *,
    conf_threshold: float = 0.44,
    stabilize: bool = True,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"conf_threshold": conf_threshold}
    try:
        params = inspect.signature(engine.detect).parameters
        if "stabilize" in params:
            kwargs["stabilize"] = stabilize
    except Exception:
        pass
    return engine.detect(img, **kwargs)


def _load_font(size: int):
    try:
        return ImageFont.truetype(FONT_BOLD_PATH, size)
    except Exception:
        return ImageFont.load_default()


def pil_to_data_url(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decode_data_url(data_url: str) -> Optional[Image.Image]:
    if not data_url:
        return None
    try:
        if "," in data_url:
            data_url = data_url.split(",", 1)[1]
        raw = base64.b64decode(data_url)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def _fill_band(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, fill: tuple) -> None:
    """Fill a layout panel band via polygon (zero rectangle primitives anywhere)."""
    draw.polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], fill=fill)


def build_4stage_proof_sheet(
    set_id: str,
    status: str,
    elapsed_sec: float,
    stage_imgs: List[Optional[Image.Image]],
    stage_notes: List[str],
    stage_statuses: Optional[List[str]] = None,
    stage_reasons: Optional[List[str]] = None,
    missing_short: Optional[List[str]] = None,
) -> Image.Image:
    """
    Stitch the 4 segmented stage frames (pure masks, zero rectangular boxes) into a 4-panel audit card.
    Supports both APPROVED sets and REJECTED / TIMEOUT_REJECTED sets with explicit MISSING banners
    and per-stage diagnostic cards or defect frames.
    """
    tw, th = 450, 290
    header_h = 66
    canvas = Image.new("RGB", (tw * 2, header_h + th * 2), (11, 16, 27))
    draw = ImageDraw.Draw(canvas)

    is_approved = (status == "APPROVED")
    statuses = list(stage_statuses or [])
    while len(statuses) < 4:
        idx = len(statuses)
        has_img = idx < len(stage_imgs) and stage_imgs[idx] is not None
        statuses.append("VERIFIED" if (is_approved and has_img) else ("VERIFIED" if has_img and is_approved else "MISSING"))

    reasons = list(stage_reasons or [])
    while len(reasons) < 4:
        reasons.append("")

    if missing_short is None:
        missing_short = [STAGE_TITLES[i] for i in range(4) if statuses[i] != "VERIFIED"]

    hdr_col = (15, 138, 92) if is_approved else (178, 30, 35)
    _fill_band(draw, 0, 0, tw * 2, header_h, hdr_col)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if is_approved:
        top_line = f"{set_id} \u00b7 APPROVED \u2014 ALL 4 ITEMS VERIFIED (NOTHING MISSING) ({elapsed_sec:.1f}s / {MAX_WINDOW_SEC:.1f}s)"
        sub_line = f"Pure Contour Segmentation Audit Proof \u00b7 {now_str}"
    else:
        short_str = ", ".join(missing_short) if missing_short else "Unverified Items"
        top_line = f"{set_id} \u00b7 REJECTED \u2014 MISSING: {short_str} ({elapsed_sec:.1f}s / {MAX_WINDOW_SEC:.1f}s)"
        tag = f"{MAX_WINDOW_SEC:.1f}s TIMEOUT EXCEEDED" if status == "TIMEOUT_REJECTED" else f"MISSING {len(missing_short)} OF 4 REQUIRED ITEMS"
        sub_line = f"{tag} \u00b7 {now_str}"

    hfont = _load_font(17 if len(top_line) <= 78 else 15)
    subfont = _load_font(12)
    sfont = _load_font(13)
    mfont = _load_font(17)
    rfont = _load_font(13)

    draw.text((16, 11), top_line, fill=(255, 255, 255), font=hfont)
    draw.text((16, 40), sub_line, fill=(236, 253, 245) if is_approved else (254, 202, 202), font=subfont)

    for i in range(4):
        r, c = i // 2, i % 2
        ox, oy = c * tw, header_h + r * th
        verified = (statuses[i] == "VERIFIED")
        title = STAGE_TITLES[i]
        note = stage_notes[i] if i < len(stage_notes) else ""
        reason = reasons[i] or ("verified" if verified else "not shown")
        im = stage_imgs[i] if i < len(stage_imgs) else None

        if verified:
            _fill_band(draw, ox + 4, oy + 4, ox + tw - 5, oy + th - 5, (16, 26, 39))
            _fill_band(draw, ox + 4, oy + 4, ox + tw - 5, oy + 34, (14, 108, 74))
            draw.text((ox + 12, oy + 10), f"VERIFIED \u00b7 {i + 1}/4 {title}", fill=(236, 253, 245), font=sfont)
            if note:
                nb = draw.textbbox((0, 0), note, font=subfont)
                nw = nb[2] - nb[0]
                draw.text((ox + tw - nw - 14, oy + 11), note, fill=(167, 243, 208), font=subfont)
            if im is not None:
                thumb = im.copy()
                thumb.thumbnail((tw - 18, th - 46), Image.Resampling.LANCZOS)
                px = ox + (tw - thumb.size[0]) // 2
                py = oy + 37 + (th - 44 - thumb.size[1]) // 2
                canvas.paste(thumb, (px, py))
            else:
                draw.text((ox + 135, oy + 135), "VERIFIED", fill=(52, 211, 153), font=mfont)
        else:
            _fill_band(draw, ox + 4, oy + 4, ox + tw - 5, oy + th - 5, (46, 13, 20))
            _fill_band(draw, ox + 4, oy + 4, ox + tw - 5, oy + 34, (153, 27, 27))
            draw.text(
                (ox + 12, oy + 10),
                f"MISSING: {i + 1}/4 {title.upper()}",
                fill=(255, 255, 255),
                font=sfont,
            )
            if im is not None:
                # Defect pure-segmentation frame provided -> render frame + dark-red reason footer
                thumb = im.copy()
                thumb.thumbnail((tw - 20, th - 84), Image.Resampling.LANCZOS)
                px = ox + (tw - thumb.size[0]) // 2
                py = oy + 38 + (th - 84 - thumb.size[1]) // 2
                canvas.paste(thumb, (px, py))
                _fill_band(draw, ox + 6, oy + th - 44, ox + tw - 7, oy + th - 7, (76, 15, 24))
                wrapped = textwrap.wrap(f"Defect: {reason}", width=54)[:2]
                for li, line in enumerate(wrapped):
                    draw.text((ox + 12, oy + th - 41 + li * 16), line, fill=(254, 202, 202), font=subfont)
            else:
                # Clean dark-red MISSING diagnostic card with specific reason
                _fill_band(draw, ox + 18, oy + 58, ox + tw - 19, oy + th - 22, (64, 16, 25))
                badge_txt = f"MISSING: {title.upper()}"
                bb = draw.textbbox((0, 0), badge_txt, font=mfont)
                bw = bb[2] - bb[0]
                draw.text((ox + max(24, (tw - bw) // 2), oy + 96), badge_txt, fill=(248, 113, 113), font=mfont)

                wrapped = textwrap.wrap(f"Reason: {reason}", width=42)[:3]
                for li, line in enumerate(wrapped):
                    lb = draw.textbbox((0, 0), line, font=rfont)
                    lw = lb[2] - lb[0]
                    draw.text(
                        (ox + max(24, (tw - lw) // 2), oy + 136 + li * 22),
                        line,
                        fill=(254, 226, 226),
                        font=rfont,
                    )

    return canvas


def _next_set_number(rows: List[Dict]) -> int:
    best = 0
    for r in rows:
        digits = "".join(ch for ch in str(r.get("set_id", "")).split("-")[-1] if ch.isdigit())
        if digits:
            best = max(best, int(digits))
    return max(best, len(rows)) + 1


@app.on_event("startup")
def _warm_start():
    """Load the v2 segmentation weights onto the GPU once at server start (not at import time)."""
    try:
        with _GPU_LOCK:
            get_seg_engine()
        print(f"[web_app] Segmentation engine ready: {get_active_weights()}", flush=True)
    except Exception as e:  # keep server alive so /api/health can report the problem
        print(f"[web_app] Segmentation engine failed to load: {e}", flush=True)


@app.get("/api/health")
def api_health():
    eng = get_seg_engine() if _SEG_ENGINE is not None else None
    w = get_active_weights()
    seg_metrics = _load_active_metrics()
    return {
        "status": "ok" if eng is not None else "model_not_loaded",
        "model_loaded": eng is not None,
        "weights": w,
        "weights_version": _get_weights_version(w),
        "classes": list(eng.class_names.values()) if eng is not None else SEG_CLASSES,
        "num_classes": len(eng.class_names) if eng is not None else len(SEG_CLASSES),
        "device": eng.device if eng is not None else None,
        "cuda_available": _has_cuda(),
        "gpu_name": torch.cuda.get_device_name(0) if _has_cuda() else "CPU ONNX Runtime (512MB Optimized)",
        "device_mode": "cuda" if _has_cuda() else "cpu",
        "port": PORT,
        "photos_dir": PHOTOS_DIR,
        "pwa_enabled": True,
        "max_window_sec": MAX_WINDOW_SEC,
        "mode": "pure_segmentation_no_boxes",
        "smooth_bezier_canvas": True,
        "guided_focus_filter_default": True,
        "auto_advance_sets_default": False,
        "missing_reporting": True,
        "voice_announce_supported": True,
        "seg_metrics": seg_metrics,
    }


@app.get("/api/meta")
def api_meta():
    samples = []
    if os.path.exists(PHOTOS_DIR):
        samples = sorted(
            f for f in os.listdir(PHOTOS_DIR)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        )
    seg_metrics = _load_active_metrics()

    gpu_name = torch.cuda.get_device_name(0) if _has_cuda() else "CPU ONNX Runtime (512MB Optimized)"

    recent_sets = []
    approved_count = 0
    rejected_count = 0
    next_num = 1
    if os.path.isfile(SETS_CSV_PATH):
        try:
            with open(SETS_CSV_PATH, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            next_num = _next_set_number(rows)
            approved_count = sum(1 for r in rows if r.get("status") == "APPROVED")
            rejected_count = sum(1 for r in rows if r.get("status") != "APPROVED")
            for r in reversed(rows[-12:]):
                mc_raw = r.get("missing_count", "")
                try:
                    mc = int(mc_raw) if str(mc_raw).strip() != "" else (0 if r.get("status") == "APPROVED" else 1)
                except Exception:
                    mc = 0 if r.get("status") == "APPROVED" else 1
                recent_sets.append(
                    {
                        "set_id": r.get("set_id", ""),
                        "timestamp": r.get("timestamp", ""),
                        "status": r.get("status", ""),
                        "elapsed_sec": r.get("elapsed_sec", ""),
                        "proof_file": r.get("proof_file", ""),
                        "proof_url": f"/api/set_proofs/{r.get('proof_file', '')}",
                        "notes": r.get("notes", ""),
                        "missing_count": mc,
                        "missing_items": r.get("missing_items", ""),
                        "final_summary": r.get("final_summary", ""),
                    }
                )
        except Exception:
            pass

    return {
        "classes": SEG_CLASSES,
        "colors": SEG_COLORS,
        "friendly_names": FRIENDLY_NAMES,
        "samples": samples,
        "seg_metrics": seg_metrics,
        "gpu_name": gpu_name,
        "approved_count": approved_count,
        "rejected_count": rejected_count,
        "next_set_number": next_num,
        "recent_sets": recent_sets,
    }


@app.get("/api/sample_thumb/{filename}")
def api_sample_thumb(filename: str):
    safe_name = os.path.basename(filename)
    fpath = os.path.join(PHOTOS_DIR, safe_name)
    if not os.path.isfile(fpath):
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(fpath)


@app.get("/api/set_proofs/{filename}")
def api_get_set_proof(filename: str):
    safe_name = os.path.basename(filename)
    fpath = os.path.join(SET_PROOFS_DIR, safe_name)
    if not os.path.isfile(fpath):
        raise HTTPException(status_code=404, detail="Proof image not found")
    return FileResponse(fpath)


@app.get("/api/download_sets_csv")
def api_download_sets_csv():
    if not os.path.isfile(SETS_CSV_PATH):
        raise HTTPException(status_code=404, detail="No guided set inspections logged yet.")
    return FileResponse(SETS_CSV_PATH, media_type="text/csv", filename="qc_guided_sets.csv")


@app.post("/api/reset_stream")
def api_reset_stream():
    """Reset temporal mask stabilizer state when switching streams, cameras, sets, or photos."""
    with _GPU_LOCK:
        did_reset = _reset_engine_stabilizer(_SEG_ENGINE)
    return {"status": "ok", "stream_reset": did_reset}


@app.post("/api/segment_frame")
@app.post("/api/detect_stream")
async def api_segment_frame(
    file: UploadFile = File(...),
    conf_threshold: float = Form(default=0.44),
    return_rendered: str = Form(default="false"),
    frame_seq: Optional[int] = Form(default=None),
    reset_stream: str = Form(default="0"),
):
    """Real-time pure pixel-mask segmentation endpoint (~25-50ms on RTX 3050 6GB)."""
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")

    want_reset = str(reset_stream).strip().lower() in ("1", "true", "yes")
    with _GPU_LOCK:
        engine = get_seg_engine()
        did_reset = _reset_engine_stabilizer(engine) if want_reset else False
        res = _engine_detect(engine, img, conf_threshold=conf_threshold, stabilize=True)

    payload = {
        "frame_seq": frame_seq,
        "stream_reset": did_reset,
        "detections": res["detections"],
        "raw_answer": res["raw_answer"],
        "latency_sec": res["latency_sec"],
        "fps_equiv": round(1.0 / max(0.005, res["latency_sec"]), 1),
        "image_size": res["image_size"],
    }
    if return_rendered.lower() == "true":
        vis = render_segmentation(img, res["detections"])
        payload["annotated_image"] = pil_to_data_url(vis)

    return JSONResponse(payload)


def _append_set_row(row: Dict[str, Any]) -> None:
    """Append to qc_guided_sets.csv, migrating an older header in place if columns were added."""
    with _CSV_LOCK:
        fields = list(row.keys())
        if os.path.isfile(SETS_CSV_PATH) and os.path.getsize(SETS_CSV_PATH) > 0:
            with open(SETS_CSV_PATH, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                old_fields = list(reader.fieldnames or [])
                old_rows = list(reader)
            if old_fields and old_fields != fields:
                merged = old_fields + [c for c in fields if c not in old_fields]
                with open(SETS_CSV_PATH, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=merged, restval="")
                    w.writeheader()
                    w.writerows(old_rows)
                fields = merged
            else:
                fields = old_fields or fields

        exists = os.path.isfile(SETS_CSV_PATH) and os.path.getsize(SETS_CSV_PATH) > 0
        with open(SETS_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            if not exists:
                w.writeheader()
            w.writerow(row)


def _parse_json_array(raw: str) -> List[Any]:
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except Exception:
        return []


@app.post("/api/log_guided_set")
async def api_log_guided_set(
    set_id: str = Form(...),
    status: str = Form(...),
    elapsed_sec: float = Form(...),
    notes: str = Form(default=""),
    stage1_img: str = Form(default=""),
    stage2_img: str = Form(default=""),
    stage3_img: str = Form(default=""),
    stage4_img: str = Form(default=""),
    stage_notes_json: str = Form(default="[]"),
    stage_splits_json: str = Form(default="[]"),
    stage_confs_json: str = Form(default="[]"),
    stage_statuses_json: str = Form(default="[]"),
    stage_reasons_json: str = Form(default="[]"),
    missing_items_json: str = Form(default="[]"),
    final_summary: str = Form(default=""),
    spoken_text: str = Form(default=""),
):
    def _s(v: Any, fallback: str = "") -> str:
        return v if isinstance(v, str) else fallback

    notes = _s(notes, "")
    stage1_img = _s(stage1_img, "")
    stage2_img = _s(stage2_img, "")
    stage3_img = _s(stage3_img, "")
    stage4_img = _s(stage4_img, "")
    stage_notes_json = _s(stage_notes_json, "[]")
    stage_splits_json = _s(stage_splits_json, "[]")
    stage_confs_json = _s(stage_confs_json, "[]")
    stage_statuses_json = _s(stage_statuses_json, "[]")
    stage_reasons_json = _s(stage_reasons_json, "[]")
    missing_items_json = _s(missing_items_json, "[]")
    final_summary = _s(final_summary, "")
    spoken_text = _s(spoken_text, "")

    now = datetime.datetime.now()
    ts_iso = now.isoformat(timespec="seconds")
    ts_slug = now.strftime("%Y%m%d_%H%M%S")
    safe_id = "".join(ch for ch in set_id if ch.isalnum() or ch in ("-", "_")) or "SET"
    status = "".join(ch for ch in status if ch.isalnum() or ch == "_") or "UNKNOWN"
    proof_fname = f"{safe_id}_{status}_{ts_slug}.jpg"
    proof_path = os.path.join(SET_PROOFS_DIR, proof_fname)

    imgs = [decode_data_url(x) for x in (stage1_img, stage2_img, stage3_img, stage4_img)]

    def _pad4(arr: List[Any], default: Any = None) -> List[Any]:
        return (list(arr) + [default] * 4)[:4]

    snotes = [x if isinstance(x, str) else "" for x in _pad4(_parse_json_array(stage_notes_json), "")]
    splits = _pad4(_parse_json_array(stage_splits_json), None)
    confs = _pad4(_parse_json_array(stage_confs_json), None)
    raw_statuses = _parse_json_array(stage_statuses_json)
    raw_reasons = _parse_json_array(stage_reasons_json)
    raw_missing = _parse_json_array(missing_items_json)

    is_approved = (status == "APPROVED")

    # Pre-match any missing_items_json entries (dicts or "Stage Title (reason)" strings) to stages 0..3
    explicit_missing_reasons: List[Optional[str]] = [None] * 4
    missing_diagnostics: List[str] = []
    missing_short: List[str] = []
    for entry in raw_missing:
        if isinstance(entry, dict):
            title = str(entry.get("title") or "").strip()
            reason = str(entry.get("reason") or "not shown").strip()
            diag = str(entry.get("diagnostic") or (f"{title} ({reason})" if title else reason)).strip()
            if diag:
                missing_diagnostics.append(diag)
            if title:
                missing_short.append(title)
            s_idx = entry.get("stage")
            if isinstance(s_idx, int) and 1 <= s_idx <= 4:
                explicit_missing_reasons[s_idx - 1] = reason
            elif title:
                for ti, st_title in enumerate(STAGE_TITLES):
                    if title.lower() == st_title.lower() or st_title.lower() in title.lower():
                        explicit_missing_reasons[ti] = reason
                        break
        elif isinstance(entry, str) and entry.strip():
            s_val = entry.strip()
            missing_diagnostics.append(s_val)
            if "(" in s_val and s_val.endswith(")"):
                short_name, inner = s_val.split("(", 1)
                short_name = short_name.strip()
                parsed_reason = inner[:-1].strip() or "not shown"
            else:
                short_name = s_val.split("—", 1)[0].split("-", 1)[0].strip()
                parsed_reason = "not shown"
            if short_name:
                missing_short.append(short_name)
            for ti, st_title in enumerate(STAGE_TITLES):
                if short_name.lower() == st_title.lower() or st_title.lower() in s_val.lower():
                    explicit_missing_reasons[ti] = parsed_reason
                    break

    statuses: List[str] = []
    for i in range(4):
        if i < len(raw_statuses) and isinstance(raw_statuses[i], str) and raw_statuses[i].strip():
            st = raw_statuses[i].strip().upper()
            statuses.append("VERIFIED" if st in ("VERIFIED", "PASS", "LOCKED", "APPROVED", "OK", "DONE") else "MISSING")
        elif is_approved:
            statuses.append("VERIFIED")
        elif explicit_missing_reasons[i] is not None:
            statuses.append("MISSING")
        elif raw_missing:
            statuses.append("VERIFIED")
        elif splits[i] is not None or (imgs[i] is not None and not snotes[i].upper().startswith("MISSING")):
            statuses.append("VERIFIED")
        else:
            statuses.append("MISSING")

    reasons: List[str] = []
    for i in range(4):
        if i < len(raw_reasons) and isinstance(raw_reasons[i], str) and raw_reasons[i].strip():
            reasons.append(raw_reasons[i].strip())
        elif explicit_missing_reasons[i] is not None:
            reasons.append(explicit_missing_reasons[i] or "not shown")
        elif statuses[i] == "VERIFIED":
            reasons.append("verified")
        elif snotes[i].upper().startswith("MISSING:"):
            reasons.append(snotes[i].split(":", 1)[1].strip() or "not shown")
        else:
            reasons.append("not shown")

    if not is_approved and not missing_diagnostics:
        for i in range(4):
            if statuses[i] != "VERIFIED":
                missing_short.append(STAGE_TITLES[i])
                missing_diagnostics.append(f"{STAGE_TITLES[i]} ({reasons[i]})")
    elif not is_approved and not missing_short:
        for i in range(4):
            if statuses[i] != "VERIFIED":
                missing_short.append(STAGE_TITLES[i])

    if is_approved:
        missing_count = 0
        missing_items_str = "NONE"
        if not final_summary:
            final_summary = (
                f"SET APPROVED ({elapsed_sec:.1f}s / {MAX_WINDOW_SEC:.1f}s) \u2014 "
                "ALL 4 ITEMS VERIFIED (NOTHING MISSING)"
            )
        if not spoken_text:
            spoken_text = "Set approved. Nothing missing."
    else:
        missing_count = len(missing_diagnostics) or sum(1 for st in statuses if st != "VERIFIED")
        missing_items_str = "; ".join(missing_diagnostics)
        if not final_summary:
            final_summary = (
                f"SET REJECTED ({elapsed_sec:.1f}s / {MAX_WINDOW_SEC:.1f}s) \u2014 "
                f"MISSING ({missing_count} OF 4): {missing_items_str}"
            )
        if not spoken_text:
            spoken_text = format_spoken_missing_announcement(missing_short)

    if not notes:
        notes = final_summary

    sheet = build_4stage_proof_sheet(
        set_id=safe_id,
        status=status,
        elapsed_sec=elapsed_sec,
        stage_imgs=imgs,
        stage_notes=snotes,
        stage_statuses=statuses,
        stage_reasons=reasons,
        missing_short=missing_short,
    )
    sheet.save(proof_path, quality=92)

    row: Dict[str, Any] = {
        "timestamp": ts_iso,
        "set_id": safe_id,
        "status": status,
        "elapsed_sec": round(elapsed_sec, 2),
        "max_window_sec": MAX_WINDOW_SEC,
        "missing_count": missing_count,
        "missing_items": missing_items_str,
        "final_summary": final_summary,
        "notes": notes,
        "proof_file": proof_fname,
    }
    for i in range(4):
        row[f"stage{i + 1}_status"] = statuses[i]
        row[f"stage{i + 1}_split_sec"] = "" if splits[i] is None else splits[i]
        row[f"stage{i + 1}_mask_conf"] = "" if confs[i] is None else confs[i]
    _append_set_row(row)

    return JSONResponse(
        {
            "set_id": safe_id,
            "timestamp": ts_iso,
            "status": status,
            "elapsed_sec": round(elapsed_sec, 2),
            "missing_count": missing_count,
            "missing_items": missing_items_str,
            "missing_list": missing_diagnostics,
            "final_summary": final_summary,
            "spoken_text": spoken_text,
            "proof_file": proof_fname,
            "proof_url": f"/api/set_proofs/{proof_fname}",
            "notes": notes,
        }
    )


@app.post("/api/inspect_photo")
async def api_inspect_photo(
    file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
    conf_threshold: float = Form(default=0.44),
):
    if file is not None and file.filename:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
        source_name = file.filename
    elif sample_name:
        safe_name = os.path.basename(sample_name)
        fpath = os.path.join(PHOTOS_DIR, safe_name)
        if not os.path.isfile(fpath):
            raise HTTPException(status_code=404, detail=f"Sample not found: {safe_name}")
        img = Image.open(fpath).convert("RGB")
        source_name = safe_name
    else:
        raise HTTPException(status_code=400, detail="Provide an image or sample_name.")

    with _GPU_LOCK:
        engine = get_seg_engine()
        _reset_engine_stabilizer(engine)
        res = _engine_detect(engine, img, conf_threshold=conf_threshold, stabilize=False)
        _reset_engine_stabilizer(engine)
    vis = render_segmentation(img, res["detections"])
    qc = evaluate_photo(res["detections"])
    return JSONResponse(
        {
            "source_name": source_name,
            "annotated_image": pil_to_data_url(vis),
            "detections": res["detections"],
            "qc": qc,
            "raw_answer": res["raw_answer"],
            "latency_sec": res["latency_sec"],
            "image_size": res["image_size"],
        }
    )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="theme-color" content="#080b12" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<link rel="manifest" href="/manifest.webmanifest" />
<link rel="icon" type="image/png" href="/icon-192.png" />
<link rel="apple-touch-icon" href="/icon-192.png" />
<title>WIKA FSFD 4 · 40s 4-Stage Guided Image Segmentation QC</title>
<style>
  :root {
    --bg: #080b12;
    --panel: #101624;
    --panel-2: #182235;
    --border: #26344f;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --pass: #10b981;
    --amber: #f59e0b;
    --fail: #ef4444;
    --blue: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  /* TOP GUIDED HUD BAR (locked min-height so headline/pills never shift viewport) */
  .guided-hud {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
    padding: 14px 24px;
    min-height: 118px;
    background: linear-gradient(90deg, #0f172a 0%, #151e34 100%);
    border-bottom: 2px solid var(--border);
  }
  .guided-hud.state-active { border-bottom-color: var(--amber); }
  .guided-hud.state-pass { border-bottom-color: var(--pass); background: linear-gradient(90deg, #064e3b 0%, #0f172a 100%); }
  .guided-hud.state-fail { border-bottom-color: var(--fail); background: linear-gradient(90deg, #7f1d1d 0%, #1e1018 100%); }

  .hud-left { flex: 1; min-width: 0; }
  .hud-title {
    font-size: 1.02rem;
    font-weight: 800;
    letter-spacing: 0.01em;
    color: #fbbf24;
    margin-bottom: 8px;
    min-height: 24px;
    line-height: 1.25;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .guided-hud.state-pass .hud-title { color: #6ee7b7; }
  .guided-hud.state-fail .hud-title { color: #fecaca; }

  .stage-pills { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 9px; min-height: 34px; }
  .stage-pill {
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 0.81rem;
    font-weight: 700;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    transition: 0.2s;
  }
  .stage-pill.active {
    background: rgba(245, 158, 11, 0.2);
    border-color: #fbbf24;
    color: #fde68a;
    box-shadow: 0 0 12px rgba(245, 158, 11, 0.35);
  }
  .stage-pill.done {
    background: rgba(16, 185, 129, 0.22);
    border-color: #10b981;
    color: #6ee7b7;
  }
  .stage-pill.failed {
    background: rgba(239, 68, 68, 0.26);
    border-color: #ef4444;
    color: #fecaca;
  }
  .timer-row { display: flex; align-items: center; gap: 12px; }
  .timer-track {
    flex: 1;
    height: 10px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
  }
  .timer-fill {
    height: 100%;
    width: 100%;
    background: linear-gradient(90deg, #10b981, #38bdf8);
    transition: width 0.08s linear;
  }
  .timer-fill.warn { background: linear-gradient(90deg, #f59e0b, #ef4444); animation: pulseBar 0.7s infinite alternate; }
  .timer-fill.dead { background: #ef4444; }
  @keyframes pulseBar { from { opacity: 1; } to { opacity: 0.55; } }
  .timer-label {
    font-size: 0.9rem;
    font-weight: 800;
    min-width: 320px;
    color: #7dd3fc;
    font-variant-numeric: tabular-nums;
  }
  .timer-label.warn { color: #fbbf24; }
  .timer-label.dead { color: #fca5a5; }
  .hud-right { display: flex; align-items: stretch; gap: 10px; }
  .reset-btn {
    background: #0b111e; color: #fca5a5; border: 1px solid #ef4444; border-radius: 12px;
    padding: 10px 14px; font-weight: 800; font-size: 0.8rem; cursor: pointer; min-width: 106px;
  }
  .reset-btn:hover { background: #7f1d1d; color: #fff; }
  .stage-pill.blocked { background: rgba(239, 68, 68, 0.3); border-color: #ef4444; color: #fecaca; animation: pulseBar 0.5s infinite alternate; }

  .defect-banner {
    position: absolute; left: 10px; right: 10px; top: 10px; z-index: 5; padding: 10px 14px;
    border-radius: 10px; font-weight: 800; font-size: 1rem; text-align: center; pointer-events: none;
    background: rgba(185, 28, 28, 0.92); border: 2px solid #fecaca; color: #fff;
  }
  .defect-banner.hint { background: rgba(180, 83, 9, 0.92); border-color: #fde68a; }

  /* PROMINENT END-OF-SET FINAL RESULT OVERLAY ("AT LAST") */
  .result-overlay {
    position: absolute; inset: 0; z-index: 6; display: none; flex-direction: column; align-items: center;
    justify-content: center; gap: 10px; padding: 18px 24px; text-align: center; color: #fff;
    background: rgba(6, 78, 59, 0.92);
    overflow-y: auto;
  }
  .result-overlay.fail { background: rgba(88, 14, 20, 0.94); }
  .result-badge {
    font-size: 0.75rem; font-weight: 900; letter-spacing: 0.1em; text-transform: uppercase;
    padding: 4px 12px; border-radius: 999px; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.35);
  }
  .result-title { font-size: 1.28rem; font-weight: 900; line-height: 1.3; max-width: 820px; }
  .result-checklist {
    width: 100%; max-width: 720px; text-align: left; background: rgba(8, 11, 18, 0.62);
    border: 1px solid rgba(255,255,255,0.22); border-radius: 12px; padding: 10px 14px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .chk-row {
    font-size: 0.88rem; font-weight: 700; padding: 6px 10px; border-radius: 8px;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }
  .chk-row.ok { background: rgba(16, 185, 129, 0.2); border: 1px solid rgba(52, 211, 153, 0.5); color: #a7f3d0; }
  .chk-row.miss { background: rgba(239, 68, 68, 0.25); border: 1px solid rgba(248, 113, 113, 0.65); color: #fecaca; }
  .announced-line {
    font-size: 0.86rem; font-weight: 700; color: #fde68a; background: rgba(0, 0, 0, 0.42);
    padding: 7px 14px; border-radius: 999px; border: 1px solid rgba(251, 191, 36, 0.45); max-width: 760px;
  }
  .result-overlay .sub { font-size: 0.85rem; font-weight: 600; opacity: 0.92; }
  .result-overlay-actions { display: flex; gap: 10px; flex-wrap: wrap; justify-content: center; }
  .result-overlay button {
    pointer-events: auto; padding: 10px 22px; border-radius: 10px; border: 1px solid #fff;
    background: linear-gradient(135deg, #2563eb, #0284c7); color: #fff; font-weight: 800; font-size: 0.9rem; cursor: pointer;
  }
  .result-overlay button.sec-overlay-btn {
    background: rgba(15, 23, 42, 0.78); border-color: rgba(255, 255, 255, 0.55); font-weight: 700;
  }
  .result-overlay button:hover { filter: brightness(1.1); }

  .approved-box {
    background: #0b111e;
    border: 1px solid #10b981;
    border-radius: 12px;
    padding: 10px 16px;
    text-align: center;
    min-width: 122px;
  }
  .approved-num { font-size: 1.65rem; font-weight: 900; color: #34d399; line-height: 1; }
  .approved-lbl { font-size: 0.68rem; font-weight: 700; color: var(--muted); margin-top: 4px; letter-spacing: 0.06em; }

  .layout {
    display: grid;
    grid-template-columns: 365px 1fr;
    gap: 18px;
    padding: 18px 24px;
    max-width: 1680px;
    margin: 0 auto;
  }
  @media (max-width: 1080px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 15px;
  }
  .card h2 {
    margin: 0 0 11px 0;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #93c5fd;
  }
  .tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 12px; }
  .tab-btn {
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 8px 6px;
    border-radius: 9px;
    font-size: 0.79rem;
    font-weight: 700;
    cursor: pointer;
  }
  .tab-btn.active {
    background: linear-gradient(135deg, #2563eb, #0284c7);
    border-color: #38bdf8;
    color: #fff;
  }
  label { display: block; font-size: 0.79rem; color: var(--muted); margin: 9px 0 4px; font-weight: 600; }
  select, input[type="range"] {
    width: 100%;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 0.84rem;
  }
  .btn-row { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  .btn {
    flex: 1;
    background: linear-gradient(135deg, #2563eb, #0284c7);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 12px;
    font-size: 0.85rem;
    font-weight: 700;
    cursor: pointer;
  }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn.green { background: linear-gradient(135deg, #059669, #10b981); }
  .btn.amber { background: linear-gradient(135deg, #d97706, #f59e0b); color: #fff; }
  .btn.red { background: linear-gradient(135deg, #b91c1c, #ef4444); }
  .btn.sec { background: var(--panel-2); border: 1px solid var(--border); color: var(--text); font-weight: 600; }
  .btn.voice-on { background: rgba(16, 185, 129, 0.18); border: 1px solid #10b981; color: #6ee7b7; }
  .btn.voice-off { background: var(--panel-2); border: 1px solid var(--border); color: var(--muted); }

  .alert-bar {
    padding: 8px 16px;
    border-radius: 10px;
    margin-bottom: 10px;
    font-weight: 700;
    font-size: 0.88rem;
    min-height: 54px;
    height: 54px;
    overflow: hidden;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  #alertMsg {
    flex: 1;
    min-width: 0;
    line-height: 1.25;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .alert-info { background: rgba(56, 189, 248, 0.13); border: 1px solid #38bdf8; color: #7dd3fc; }
  .alert-warn { background: rgba(239, 68, 68, 0.22); border: 1px solid #ef4444; color: #fecaca; }
  .alert-ok { background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; color: #6ee7b7; }

  .operator-action-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: nowrap;
    gap: 10px;
    margin-bottom: 12px;
    padding: 8px 12px;
    min-height: 54px;
    height: 54px;
    overflow: hidden;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 11px;
  }
  .operator-action-bar .hint {
    flex: 1;
    min-width: 0;
    font-size: 0.78rem;
    color: var(--muted);
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .operator-btns { display: flex; gap: 8px; flex-shrink: 0; }

  .stage-wrap {
    position: relative;
    display: flex;
    justify-content: center;
    align-items: center;
    background: #05070d;
    border: 2px solid var(--border);
    border-radius: 14px;
    min-height: 500px;
    height: 500px;
    overflow: hidden;
  }
  .video-box { position: relative; display: inline-block; max-width: 100%; max-height: 492px; }
  #liveVideo, #fileVideo { display: block; max-width: 100%; max-height: 492px; border-radius: 8px; }
  #overlayCanvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none; }
  #photoImg { max-width: 100%; max-height: 492px; border-radius: 8px; object-fit: contain; }

  .stage-thumbs {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 12px;
  }
  .stage-slot {
    background: var(--panel-2);
    border: 1px dashed var(--border);
    border-radius: 10px;
    overflow: hidden;
    text-align: center;
    min-height: 134px;
    height: 134px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .stage-slot.locked { border: 1px solid #10b981; background: rgba(16, 185, 129, 0.09); }
  .stage-slot.blocked { border: 1px solid #ef4444; background: rgba(239, 68, 68, 0.14); }
  .stage-slot.missing { border: 2px solid #ef4444; background: rgba(127, 29, 29, 0.34); }
  .stage-slot img { width: 100%; height: 86px; object-fit: cover; display: block; }
  .stage-slot .cap { font-size: 0.74rem; font-weight: 800; padding: 5px 6px 3px; color: var(--muted); }
  .stage-slot.locked .cap { color: #34d399; }
  .stage-slot.missing .cap { color: #fecaca; }
  .stage-slot .meta { font-size: 0.7rem; font-weight: 700; color: #7dd3fc; padding: 0 6px 6px; line-height: 1.25; }
  .stage-slot.missing .meta { color: #fca5a5; }
  .miss-badge {
    display: inline-block; margin: 8px auto 2px; padding: 3px 9px; border-radius: 999px;
    background: #dc2626; color: #fff; font-size: 0.7rem; font-weight: 900; letter-spacing: 0.03em;
  }

  /* PERSISTENT LAST CHECK VERDICT SUMMARY CARD */
  .final-summary-card {
    display: none;
    border-radius: 12px;
    padding: 13px 16px;
    margin-bottom: 15px;
    border: 2px solid var(--border);
  }
  .final-summary-card.pass {
    display: block;
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.45), rgba(16, 22, 36, 0.95));
    border-color: #10b981;
  }
  .final-summary-card.fail {
    display: block;
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.55), rgba(24, 14, 22, 0.96));
    border-color: #ef4444;
  }
  .final-summary-hdr {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
    font-size: 1rem; font-weight: 900; margin-bottom: 8px;
  }
  .final-summary-card.pass .final-summary-hdr { color: #6ee7b7; }
  .final-summary-card.fail .final-summary-hdr { color: #fecaca; }
  .final-summary-grid {
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-bottom: 8px;
  }
  @media (max-width: 900px) { .final-summary-grid { grid-template-columns: 1fr; } }

  .sample-list {
    max-height: 185px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--panel-2);
  }
  .sample-item {
    padding: 6px 10px;
    font-size: 0.78rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    cursor: pointer;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .sample-item:hover { background: rgba(56, 189, 248, 0.15); }
  .log-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(235px, 1fr));
    gap: 10px;
    margin-top: 10px;
  }
  .log-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    font-size: 0.75rem;
  }
  .log-card.rejected { border-color: rgba(239, 68, 68, 0.75); background: rgba(69, 14, 22, 0.35); }
  .log-card.approved { border-color: rgba(16, 185, 129, 0.6); }
  .log-card img { width: 100%; height: 135px; object-fit: cover; display: block; }
  .log-card .meta { padding: 8px 10px; }
  .log-missing-pill {
    margin-top: 5px; padding: 4px 7px; border-radius: 6px; font-weight: 700; font-size: 0.71rem;
    background: rgba(220, 38, 38, 0.25); border: 1px solid rgba(248, 113, 113, 0.55); color: #fecaca;
    line-height: 1.3;
  }
  .log-ok-pill {
    margin-top: 5px; padding: 3px 7px; border-radius: 6px; font-weight: 700; font-size: 0.71rem;
    background: rgba(16, 185, 129, 0.18); border: 1px solid rgba(52, 211, 153, 0.45); color: #a7f3d0;
  }
</style>
</head>
<body>

<!-- TOP 30-SECOND 4-STAGE GUIDED HUD -->
<div id="guidedHud" class="guided-hud">
  <div class="hud-left">
    <div id="hudHeadline" class="hud-title">
      🟡 GUIDED CHECK — STAGE 1/4 — SHOW FLOW DETECTOR TO START 40s CHECK (SET-001)
    </div>
    <div class="stage-pills">
      <div id="pill1" class="stage-pill active">👉 1. FLOW DETECTOR</div>
      <div id="pill2" class="stage-pill">2. Allen Key (In Cover)</div>
      <div id="pill3" class="stage-pill">3. WIKA Manual</div>
      <div id="pill4" class="stage-pill">4. Front Plate</div>
    </div>
    <div class="timer-row">
      <div class="timer-track"><div id="timerFill" class="timer-fill"></div></div>
      <div id="timerLabel" class="timer-label">⏱ 0.0s / 40.0s</div>
    </div>
  </div>
  <div class="hud-right">
    <button id="btnInstallPwa" class="reset-btn" style="display:none;color:#7dd3fc;border-color:#38bdf8;" onclick="installPwaApp()" title="Install as standalone desktop/mobile Web App">📲 INSTALL<br/>APP</button>
    <button class="reset-btn" onclick="resetNowClicked()" title="Reset / start next set">🔄 RESET<br/>SET</button>
    <div class="approved-box">
      <div id="approvedCounter" class="approved-num">0</div>
      <div class="approved-lbl">APPROVED SETS</div>
    </div>
  </div>
</div>

<div class="layout">
  <!-- LEFT CONTROLS -->
  <div>
    <div class="card">
      <h2>1. Camera / Video Feed</h2>
      <div class="tabs">
        <button id="tabCam" class="tab-btn active" onclick="switchMode('camera')">🎥 Live Camera</button>
        <button id="tabVid" class="tab-btn" onclick="switchMode('video')">🎞️ Video File</button>
        <button id="tabPhoto" class="tab-btn" onclick="switchMode('photo')">📷 Test Photo</button>
      </div>

      <div id="panelCamera">
        <label>Camera Device</label>
        <div style="display:flex;gap:6px;">
          <select id="cameraSelect"><option value="">Default Camera</option></select>
          <button class="btn sec" style="flex:0 0 auto;padding:8px 10px;" onclick="refreshCameras()">🔄</button>
        </div>
        <div class="btn-row">
          <button id="btnStartCam" class="btn green" onclick="startLiveCamera()">▶ Start Live QC Set Camera</button>
          <button id="btnStopCam" class="btn red" style="display:none" onclick="stopLiveCamera()">⏹ Stop</button>
        </div>
        <a id="directUrlLink" href="/" target="_blank" rel="noopener" class="btn sec" style="display:none;width:100%;margin-top:8px;text-align:center;text-decoration:none;">↗ Open Direct Fullscreen URL (Best for Phone Camera)</a>
      </div>

      <div id="panelVideo" style="display:none;">
        <button class="btn sec" style="width:100%;" onclick="document.getElementById('videoFileInput').click()">
          🎞️ Select Recorded Video (.mp4/.mov/.webm)
        </button>
        <input id="videoFileInput" type="file" accept="video/*" style="display:none" />
        <button class="btn green" style="width:100%;margin-top:8px;" onclick="replayVideo()">↺ Replay Video from Start (new set)</button>
        <div id="videoFileLabel" style="font-size:0.78rem;color:var(--muted);margin-top:6px;"></div>
      </div>

      <div id="panelPhoto" style="display:none;">
        <button class="btn sec" style="width:100%;margin-bottom:8px;" onclick="document.getElementById('photoFileInput').click()">
          📷 Upload Single Photo
        </button>
        <input id="photoFileInput" type="file" accept="image/*" style="display:none" />
        <div id="sampleList" class="sample-list"></div>
      </div>
    </div>

    <div class="card">
      <h2>2. Guided 40s Flow &amp; Voice Controls</h2>
      <label>Inspection Workflow Mode</label>
      <select id="workflowMode" onchange="resetGuidedSet()">
        <option value="guided">🎯 4-Stage Sequential Guided Check (40.0s Max)</option>
        <option value="free">🔬 Free-Explore All Segmentation Masks</option>
      </select>

      <label>Mask Confidence Threshold: <span id="confVal">44%</span></label>
      <input type="range" id="confSlider" min="25" max="80" value="44" oninput="document.getElementById('confVal').textContent=this.value+'%'" />

      <label>Mask Clutter &amp; Set Transition Controls</label>
      <div class="btn-row" style="margin-top:4px;">
        <button id="btnFocusToggle" class="btn voice-on" onclick="toggleGuidedFocusFilter()" title="Render only the active stage mask (+ relevant stage defects) in Guided Mode">
          🎯 Guided Focus Filter: ON
        </button>
      </div>
      <div class="btn-row" style="margin-top:6px;">
        <button id="btnAutoAdvanceToggle" class="btn voice-off" onclick="toggleAutoAdvanceSets()" title="Keep OFF so finished sets never auto-restart unattended">
          🔁 Auto-Advance Sets: OFF
        </button>
        <button id="btnVoiceToggle" class="btn voice-on" onclick="toggleVoiceAnnounce()">
          🔊 Voice Announce: ON
        </button>
      </div>

      <div class="btn-row" style="margin-top:10px;">
        <button class="btn amber" onclick="skipCurrentStage()" title="Mark current stage MISSING and check remaining stages">⏭ Skip Missing Stage</button>
        <button class="btn red" onclick="finishAndReportMissing()" title="Finish set now and report all missing items">🏁 Finish &amp; Report Missing</button>
      </div>
      <div class="btn-row" style="margin-top:8px;">
        <button class="btn sec" onclick="resetNowClicked()">🔄 Restart Current Set (40s)</button>
      </div>
      <div id="gpuTelemetry" style="font-size:0.76rem;color:var(--muted);margin-top:10px;">
        Pure Image Segmentation (Contour Masks Only · No Bounding Boxes)
      </div>
    </div>

    <div class="card">
      <h2>4-Stage Sequence &amp; Missing-Items Rules</h2>
      <div style="font-size:0.79rem;color:var(--muted);line-height:1.55;">
        1️⃣ <b>Flow Detector:</b> Locks &amp; starts the <b>40.0s</b> timer (or click <b>⏭ Skip Missing Stage</b> to start timer &amp; continue).<br/>
        2️⃣ <b>Allen Key in Cover:</b> Must be <i>inside</i> cover pouch — empty cover or loose key is <b>BLOCKED</b> &amp; remembered if missing.<br/>
        3️⃣ <b>WIKA Manual:</b> Show operating instructions booklet.<br/>
        4️⃣ <b>Front Plate:</b> Show silver WIKA FSFD 4 rating plate.<br/>
        🔊 <b>At Last (End of Check):</b> Announces aloud &amp; displays every <b>MISSING</b> item + exact reason, or confirms <b>Nothing Missing</b>!
      </div>
    </div>
  </div>

  <!-- RIGHT VIEWPORT, MISSING SUMMARY & 4-STAGE LOCKED PROOFS -->
  <div>
    <div id="liveAlert" class="alert-bar alert-info">
      <span id="alertMsg">Start Live QC Set Camera — Show 1. Flow Detector to begin 40.0s guided check.</span>
      <span id="latencyBadge" style="font-size:0.8rem;opacity:0.9;white-space:nowrap;">—</span>
    </div>

    <!-- QUICK OPERATOR CONTROLS FOR MISSING ITEMS DURING ACTIVE SET -->
    <div id="operatorBar" class="operator-action-bar">
      <span id="operatorHint" class="hint">Item missing on desk? Skip the missing stage or finish now to announce what is missing:</span>
      <div class="operator-btns">
        <button id="btnSkipStageTop" class="btn amber" style="flex:0 0 auto;padding:8px 13px;font-size:0.8rem;" onclick="skipCurrentStage()">
          ⏭ Skip Missing Stage
        </button>
        <button id="btnFinishReportTop" class="btn red" style="flex:0 0 auto;padding:8px 13px;font-size:0.8rem;" onclick="finishAndReportMissing()">
          🏁 Finish &amp; Report Missing
        </button>
        <button id="btnNextSetTop" class="btn green" style="display:none;flex:0 0 auto;padding:8px 14px;font-size:0.8rem;" onclick="advanceToNextSet()">
          ▶ Start Next Set
        </button>
      </div>
    </div>

    <div class="card">
      <div id="stageWrap" class="stage-wrap">
        <div id="defectBanner" class="defect-banner" style="display:none;"></div>

        <!-- PROMINENT FINAL RESULT OVERLAY (APPROVED OR MISSING ITEMS) -->
        <div id="resultOverlay" class="result-overlay">
          <div id="resultBadge" class="result-badge">FINAL RESULT</div>
          <div id="resultTitle" class="result-title"></div>
          <div id="resultChecklist" class="result-checklist"></div>
          <div id="resultAnnounced" class="announced-line"></div>
          <div id="resultSub" class="sub"></div>
          <div class="result-overlay-actions">
            <button id="btnStartNextOverlay" onclick="resetNowClicked()">▶ Start Next Set (Space / Enter)</button>
            <button id="btnDismissOverlay" class="sec-overlay-btn" onclick="dismissResultOverlay()">👁️ View Feed (Hold Result)</button>
          </div>
        </div>

        <div class="video-box">
          <video id="liveVideo" autoplay playsinline muted style="display:none;"></video>
          <video id="fileVideo" controls playsinline style="display:none;"></video>
          <canvas id="overlayCanvas" style="display:none;"></canvas>
          <img id="photoImg" style="display:none;" alt="segmented photo" />
          <div id="emptyPrompt" style="color:var(--muted);text-align:center;padding:40px 24px;">
            <div style="font-size:2.2rem;margin-bottom:8px;">🎯</div>
            <b>Pure Image Segmentation Guided Station</b><br/>
            Click <b>▶ Start Live QC Set Camera</b> on the left. Show each of the 4 items one-by-one within <b>40.0 seconds</b>!<br/>
            <span style="font-size:0.82rem;">At the end of every check, any missing items are displayed and announced aloud.</span>
          </div>
        </div>
      </div>

      <!-- 4 STAGE CAPTURED SEGMENTATION PROOFS / MISSING CARDS FOR CURRENT SET -->
      <div class="stage-thumbs">
        <div id="slot1" class="stage-slot">
          <div style="padding:26px 8px;font-size:0.75rem;color:var(--muted);">Waiting Stage 1</div>
          <div class="cap">1. Flow Detector</div>
        </div>
        <div id="slot2" class="stage-slot">
          <div style="padding:26px 8px;font-size:0.75rem;color:var(--muted);">Waiting Stage 2</div>
          <div class="cap">2. Allen Key in Cover</div>
        </div>
        <div id="slot3" class="stage-slot">
          <div style="padding:26px 8px;font-size:0.75rem;color:var(--muted);">Waiting Stage 3</div>
          <div class="cap">3. WIKA Manual</div>
        </div>
        <div id="slot4" class="stage-slot">
          <div style="padding:26px 8px;font-size:0.75rem;color:var(--muted);">Waiting Stage 4</div>
          <div class="cap">4. Front Plate</div>
        </div>
      </div>
    </div>

    <!-- PERSISTENT FINAL MISSING-ITEMS / APPROVED VERDICT SUMMARY CARD -->
    <div id="finalSummaryCard" class="final-summary-card">
      <div class="final-summary-hdr">
        <span id="finalCardHeader"></span>
        <button class="btn sec" style="flex:0 0 auto;padding:6px 12px;font-size:0.76rem;" onclick="replayLastAnnouncement()">🔊 Replay Voice</button>
      </div>
      <div id="finalCardChecklist" class="final-summary-grid"></div>
      <div id="finalCardAnnounced" style="font-size:0.82rem;font-weight:700;color:#fde68a;"></div>
    </div>

    <!-- COMPLETED SETS AUDIT LOG -->
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <h2 style="margin:0;">📋 Completed Set Audit Proofs (Approved &amp; Missing-Item Sets)</h2>
        <a href="/api/download_sets_csv" target="_blank" style="text-decoration:none;">
          <button class="btn sec" style="padding:6px 12px;font-size:0.77rem;">⬇ Download qc_guided_sets.csv</button>
        </a>
      </div>
      <div id="setsGallery" class="log-grid">
        <div style="color:var(--muted);font-size:0.81rem;grid-column:1/-1;">
          Approved and rejected (missing-items / timed-out) 4-stage proof cards appear here automatically.
        </div>
      </div>
    </div>
  </div>
</div>

<script>
// ===== 40-second 4-stage guided pure-segmentation station (mirrors guided_flow.py) =====
const MAX_WINDOW_SEC = 40.0;
const WARN_REMAINING_SEC = 8.0;       // bar turns orange/red + pulses under 8s
const MIN_LOCK_FRAMES = 3;            // consecutive confident frames (Stages 2..4)
const DWELL_SEC = 0.45;               // ...held at least this long (Stages 2..4)
const STAGE1_MIN_LOCK_FRAMES = 4;     // stricter consecutive frames to lock Stage 1 & start 40.0s clock
const STAGE1_DWELL_SEC = 0.55;        // stricter dwell (s) to lock Stage 1 & start 40.0s clock
const STAGE1_MIN_CONF = 0.58;         // solid flow_detector confidence required to start Stage 1
const STAGE1_MIN_AREA_RATIO = 0.025;  // >= 2.5% frame area required to start Stage 1
const STAGE2_MIN_LOCK_FRAMES = 4;     // strict frames required to approve Stage 2 Allen key in cover
const STAGE2_DWELL_SEC = 0.55;        // strict dwell (s) required to approve Stage 2 Allen key in cover
const STAGE2_MIN_CONF = 0.53;         // reject weak <= 52% yellow-sticker flashes
const DEFECT_MARGIN = -0.06;          // empty cover or loose key blocks Stage 2 even if slightly below cand
const DEFECT_SHOW_FRAMES = 3;         // consecutive warning frames required before showing warning banner
const DEFECT_CLEAR_FRAMES = 2;        // consecutive clean frames required to clear warning banner
const AUTO_ADVANCE_CLEAR_FRAMES = 4;  // empty frames required before re-arming Stage 1 on auto-advance
const CELEBRATE_MS = 3200;            // hold APPROVED summary when Auto-Advance Sets is ON
const MISSING_HOLD_MS = 6500;         // hold REJECTED summary when Auto-Advance Sets is ON
const SMOOTH_VERTEX_COUNT = 56;       // resampled closed spline contour vertex count for 60 FPS lerp

const STAGE_LABELS = ['flow_detector', 'allen_key_in_cover', 'manual', 'front_plate'];
const STAGE_SHORT = ['Flow Detector', 'Allen Key in Cover', 'WIKA Manual', 'Front Plate'];
const STAGE_TITLES = ['1. Flow Detector', '2. Allen Key in Cover', '3. WIKA Manual', '4. Front Plate'];
const PILL_NAMES = ['1. FLOW DETECTOR', '2. Allen Key (In Cover)', '3. WIKA Manual', '4. Front Plate'];
const GUIDED_FOCUS_SETS = {
  1: new Set(['flow_detector']),
  2: new Set(['allen_key_in_cover', 'empty_cover_only', 'loose_allen_key']),
  3: new Set(['manual']),
  4: new Set(['front_plate', 'flow_detector']),
};
const MSG_EMPTY = 'Empty cover detected \u2014 Allen key is NOT inside cover!';
const MSG_LOOSE = 'Loose Allen key detected \u2014 place inside protective cover!';
const MSG_PLATE = 'Show silver front rating plate clearly to camera';

let META = null;
let currentMode = 'camera';
let camStream = null;
let liveLoopActive = false;
let inferInFlight = false;
let latestSegments = [];
let voiceAnnounceEnabled = true;
let guidedFocusFilterEnabled = true;
let autoAdvanceSets = false;   // OFF by default so unattended camera never loops random TIMEOUT_REJECTED modals
let lastSpokenText = '';

// Strict request serialization & server stabilizer reset sync
let streamEpoch = 0;
let nextFrameSeq = 0;
let latestAppliedSeq = 0;
let pendingStreamReset = true;

// 60 FPS client-side smooth contour & centroid interpolation state
let activeRenderTracks = [];
let nextTrackId = 1;
let lastRafMs = performance.now();

// 4-stage guided state machine
let setNumber = 1;
let approvedSets = 0;
let setsCompletedInVideo = 0;
let currentStage = 1;          // 1..4 active, 5 = APPROVED summary, 0 = REJECTED / MISSING summary
let timerStartSec = null;      // clock seconds when Stage 1 locked or skipped (starts 40.0s window)
let finalElapsed = null;
let finalTimedOut = false;
let holdFrames = 0;
let holdStartSec = null;
let stage1Armed = true;        // when Auto-Advance triggers, waits for >= 4 empty frames before arming Stage 1
let requiredClearFrames = 0;
let clearFramesSeen = 0;

let stageStatuses = ['PENDING', 'PENDING', 'PENDING', 'PENDING']; // PENDING | VERIFIED | MISSING
let stageCaptures = [null, null, null, null];                     // verified pure-mask data URLs
let stageDefectCodes = [null, null, null, null];                  // empty_cover_only | loose_allen_key | unplated_housing
let stageDefectScores = [0, 0, 0, 0];
let stageDefectCaptures = [null, null, null, null];               // defect pure-mask data URLs
let stageNotes = ['', '', '', ''];
let stageSplits = [null, null, null, null];
let stageConfs = [null, null, null, null];
let hasSetActivity = false;
let finalizingSet = false;

let cooldownUntil = 0;
let autoResetArmed = false;
let warnStreak = 0;
let cleanWarnStreak = 0;
let activeWarnPair = null;     // [kind, msg] after >= DEFECT_SHOW_FRAMES consecutive frames
let defectActive = false;
let lastVerdict = null;
let setLogs = [];

const offscreen = document.createElement('canvas');
const proofCanvas = document.createElement('canvas');
const $ = (id) => document.getElementById(id);

function currentSetId() { return `SET-${String(setNumber).padStart(3, '0')}`; }
function isFree() { return $('workflowMode').value === 'free'; }

function getSegLabel(seg) {
  return (seg && (seg.label || seg.class_name)) || '';
}

function getSegNormPolygon(seg) {
  if (!seg) return [];
  if (Array.isArray(seg.norm_polygon) && seg.norm_polygon.length >= 3) return seg.norm_polygon;
  if (Array.isArray(seg.polygons) && seg.polygons.length > 0 && Array.isArray(seg.polygons[0]) && seg.polygons[0].length >= 3) {
    const raw = seg.polygons[0];
    const maxCoord = raw.reduce((m, pt) => Math.max(m, Math.abs(pt[0] || 0), Math.abs(pt[1] || 0)), 0);
    const scale = maxCoord <= 1.05 ? 1000.0 : 1.0;
    return raw.map(pt => [pt[0] * scale, pt[1] * scale]);
  }
  return [];
}

function getSegNormCentroid(seg) {
  if (!seg) return [500, 500];
  if (Array.isArray(seg.norm_centroid) && seg.norm_centroid.length === 2) return seg.norm_centroid;
  if (Array.isArray(seg.centroid) && seg.centroid.length === 2) {
    const [cx, cy] = seg.centroid;
    const scale = (Math.abs(cx) <= 1.05 && Math.abs(cy) <= 1.05) ? 1000.0 : 1.0;
    return [cx * scale, cy * scale];
  }
  const poly = getSegNormPolygon(seg);
  if (poly.length >= 3) {
    let sx = 0, sy = 0;
    for (const p of poly) { sx += p[0]; sy += p[1]; }
    return [sx / poly.length, sy / poly.length];
  }
  return [500, 500];
}

function getSegAreaRatio(seg) {
  if (!seg) return 0;
  if (typeof seg.area_ratio === 'number') return seg.area_ratio;
  if (typeof seg.mask_area_pct === 'number') return seg.mask_area_pct / 100.0;
  const poly = getSegNormPolygon(seg);
  if (poly.length >= 3) {
    let acc = 0;
    for (let i = 0; i < poly.length; i++) {
      const p1 = poly[i], p2 = poly[(i + 1) % poly.length];
      acc += p1[0] * p2[1] - p2[0] * p1[1];
    }
    return Math.abs(acc) * 0.5 / 1000000.0;
  }
  return 1.0;
}

function isValidStage1Candidate(seg) {
  if (!seg) return false;
  return (seg.confidence || 0) >= STAGE1_MIN_CONF && getSegAreaRatio(seg) >= STAGE1_MIN_AREA_RATIO;
}

function isValidStage2Candidate(seg, empSeg, looseSeg) {
  if (!seg) return false;
  const minS2 = (META && META.device_mode === 'cpu') ? 0.50 : STAGE2_MIN_CONF;
  if ((seg.confidence || 0) < minS2) return false;
  if (empSeg && empSeg.confidence >= seg.confidence + DEFECT_MARGIN) return false;
  if (looseSeg && looseSeg.confidence >= seg.confidence + DEFECT_MARGIN) return false;
  return true;
}

function filterSegmentsForDisplay(segments) {
  if (!segments || !segments.length) return [];
  if (isFree() || !guidedFocusFilterEnabled) return segments;
  const allowed = GUIDED_FOCUS_SETS[currentStage];
  if (!allowed) return [];
  return segments.filter(s => allowed.has(getSegLabel(s)));
}

function clearInterpolatedTracks() {
  activeRenderTracks = [];
}

function markStreamReset(notifyServer = false) {
  streamEpoch++;
  pendingStreamReset = true;
  latestSegments = [];
  clearInterpolatedTracks();
  if (notifyServer) {
    fetch('/api/reset_stream', { method: 'POST' }).catch(() => {});
  }
}

// Unified clock: video-file time while testing an uploaded video (pause/seek aware), wall clock otherwise.
function clockSec() {
  if (currentMode === 'video') return $('fileVideo').currentTime || 0;
  return performance.now() / 1000.0;
}

function getActiveMediaEl() {
  if (currentMode === 'camera' && $('liveVideo').videoWidth > 0) return $('liveVideo');
  if (currentMode === 'video' && $('fileVideo').videoWidth > 0) return $('fileVideo');
  if (currentMode === 'photo' && $('photoImg').naturalWidth > 0) return $('photoImg');
  return null;
}

function toggleGuidedFocusFilter() {
  guidedFocusFilterEnabled = !guidedFocusFilterEnabled;
  const btn = $('btnFocusToggle');
  btn.className = guidedFocusFilterEnabled ? 'btn voice-on' : 'btn voice-off';
  btn.textContent = guidedFocusFilterEnabled ? '\ud83c\udfaf Guided Focus Filter: ON' : '\ud83c\udfaf Guided Focus Filter: OFF';
  syncRenderTracksWithLatest();
}

function toggleAutoAdvanceSets() {
  autoAdvanceSets = !autoAdvanceSets;
  const btn = $('btnAutoAdvanceToggle');
  btn.className = autoAdvanceSets ? 'btn voice-on' : 'btn voice-off';
  btn.textContent = autoAdvanceSets ? '\ud83d\udd01 Auto-Advance Sets: ON' : '\ud83d\udd01 Auto-Advance Sets: OFF';
  if (currentStage === 5 || currentStage === 0) {
    const videoEnded = (currentMode === 'video' && $('fileVideo').ended);
    if (autoAdvanceSets && liveLoopActive && !videoEnded) {
      autoResetArmed = true;
      cooldownUntil = performance.now() + (currentStage === 5 ? CELEBRATE_MS : MISSING_HOLD_MS);
    } else {
      autoResetArmed = false;
      $('resultSub').textContent =
        `${currentSetId()} (${(finalElapsed || 0).toFixed(1)}s / 40.0s) \u00b7 held cleanly \u2014 click \u25b6 Start Next Set or press Space / Enter`;
    }
  }
}

function dismissResultOverlay() {
  $('resultOverlay').style.display = 'none';
}

function toggleVoiceAnnounce() {
  voiceAnnounceEnabled = !voiceAnnounceEnabled;
  const btn = $('btnVoiceToggle');
  btn.className = voiceAnnounceEnabled ? 'btn voice-on' : 'btn voice-off';
  btn.textContent = voiceAnnounceEnabled ? '\ud83d\udd0a Voice Announce: ON' : '\ud83d\udd07 Voice Announce: OFF';
  if (!voiceAnnounceEnabled) {
    try { if ('speechSynthesis' in window) window.speechSynthesis.cancel(); } catch (e) {}
  }
}

function speakAnnouncement(text) {
  lastSpokenText = text;
  if (!voiceAnnounceEnabled) return;
  try {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window && typeof SpeechSynthesisUtterance !== 'undefined') {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = 'en-US';
      utter.rate = 1.02;
      utter.pitch = 1.0;
      window.speechSynthesis.speak(utter);
    }
  } catch (e) {
    console.warn('Speech synthesis unavailable:', e);
  }
}

function replayLastAnnouncement() {
  if (!lastSpokenText) return;
  const prev = voiceAnnounceEnabled;
  voiceAnnounceEnabled = true;
  speakAnnouncement(lastSpokenText);
  voiceAnnounceEnabled = prev;
}

// Exact diagnostic reason & spoken phrase per stage (matches guided_flow.py)
function getMissingStageInfo(idx) {
  const title = STAGE_SHORT[idx];
  const dcode = stageDefectCodes[idx];
  if (idx === 1) {
    if (dcode === 'empty_cover_only') {
      const reason = 'empty cover shown \u2014 Allen key missing inside!';
      return { stage: 2, title, reason, diagnostic: `${title} (${reason})`, spoken: `${title} \u2014 empty cover only` };
    }
    if (dcode === 'loose_allen_key') {
      const reason = 'loose Allen key shown \u2014 not inside cover!';
      return { stage: 2, title, reason, diagnostic: `${title} (${reason})`, spoken: `${title} \u2014 loose Allen key not in cover` };
    }
  } else if (idx === 3) {
    if (dcode === 'unplated_housing') {
      const reason = 'flow detector housing shown without silver front plate!';
      return { stage: 4, title, reason, diagnostic: `${title} (${reason})`, spoken: `${title} \u2014 housing without front plate` };
    }
  }
  const reason = 'not shown';
  return { stage: idx + 1, title, reason, diagnostic: `${title} (${reason})`, spoken: title };
}

function buildSpokenMissingText(spokenPhrases) {
  if (!spokenPhrases.length) return 'Set approved. Nothing missing.';
  let joined = '';
  if (spokenPhrases.length === 1) joined = spokenPhrases[0];
  else if (spokenPhrases.length === 2) joined = `${spokenPhrases[0]}, and ${spokenPhrases[1]}`;
  else joined = `${spokenPhrases.slice(0, -1).join(', ')}, and ${spokenPhrases[spokenPhrases.length - 1]}`;
  return `Check complete. Missing: ${joined}.`;
}

async function init() {
  const r = await fetch('/api/meta');
  META = await r.json();
  approvedSets = META.approved_count || 0;
  setNumber = META.next_set_number || 1;
  $('approvedCounter').textContent = approvedSets;

  if (META.seg_metrics) {
    $('gpuTelemetry').textContent =
      `${META.gpu_name} \u00b7 Mask mAP50 ${META.seg_metrics.mask_map50}% \u00b7 Pure Contour Masks`;
  }
  if (META.recent_sets && META.recent_sets.length) {
    setLogs = META.recent_sets;
    renderSetsGallery();
  }

  const sList = $('sampleList');
  META.samples.forEach((fname, i) => {
    const div = document.createElement('div');
    div.className = 'sample-item';
    div.textContent = `${String(i + 1).padStart(2, '0')}. ${fname}`;
    div.onclick = () => testSamplePhoto(fname);
    sList.appendChild(div);
  });

  $('photoFileInput').onchange = (e) => {
    if (e.target.files.length > 0) testUploadedPhoto(e.target.files[0]);
  };

  const fv = $('fileVideo');
  $('videoFileInput').onchange = (e) => {
    if (e.target.files.length > 0) {
      const f = e.target.files[0];
      $('videoFileLabel').textContent = `Playing: ${f.name}`;
      fv.src = URL.createObjectURL(f);
      $('emptyPrompt').style.display = 'none';
      $('photoImg').style.display = 'none';
      $('liveVideo').style.display = 'none';
      fv.style.display = 'block';
      $('overlayCanvas').style.display = 'block';
      setsCompletedInVideo = 0;
      resetGuidedSet();
      fv.play();
    }
  };
  fv.onplay = () => startVideoFileLoop();
  fv.onseeked = () => {
    if (currentMode === 'video' && fv.currentTime < 0.3 && !fv.ended) {
      setsCompletedInVideo = 0;
      resetGuidedSet();
    }
  };
  fv.onended = async () => {
    liveLoopActive = false;
    if (!isFree() && currentStage >= 1 && currentStage <= 4) {
      if (timerStartSec !== null || hasSetActivity || setsCompletedInVideo === 0) {
        const dur = Number.isFinite(fv.duration) ? fv.duration : clockSec();
        const el = timerStartSec !== null ? Math.max(0, dur - timerStartSec) : 0.0;
        await finalizeGuidedSet({ reason: 'video_ended', timedOut: false, elapsedOverride: el });
      }
    }
  };

  window.addEventListener('keydown', (ev) => {
    if (ev.repeat || ev.ctrlKey || ev.altKey || ev.metaKey) return;
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toUpperCase() : '';
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (!isFree() && (currentStage === 5 || currentStage === 0)) {
      if (ev.code === 'Space' || ev.key === ' ' || ev.key === 'Enter') {
        ev.preventDefault();
        advanceToNextSet(false);
      }
    }
  });

  refreshCameras();
  setupPwaAndSecurityCheck();
  resetGuidedSet(false);
  lastRafMs = performance.now();
  requestAnimationFrame(masterRenderLoop);
}

let deferredInstallPrompt = null;
function setupPwaAndSecurityCheck() {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  }
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    const b = $('btnInstallPwa');
    if (b) b.style.display = 'block';
  });
  window.addEventListener('appinstalled', () => {
    deferredInstallPrompt = null;
    const b = $('btnInstallPwa');
    if (b) b.style.display = 'none';
  });
  if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
    setAlert('warn', 'Open via HTTPS (or localhost) for Live Camera access; Video File & Test Photo modes work on any URL.');
  }
}

async function installPwaApp() {
  if (!deferredInstallPrompt) {
    alert('Use your browser address bar "Install App" / "Add to Home Screen" menu to install WIKA QC.');
    return;
  }
  deferredInstallPrompt.prompt();
  try { await deferredInstallPrompt.userChoice; } catch (e) {}
  deferredInstallPrompt = null;
  const b = $('btnInstallPwa');
  if (b) b.style.display = 'none';
}

function resetGuidedSet(requireClear = false) {
  markStreamReset(false);
  currentStage = 1;
  timerStartSec = null;
  finalElapsed = null;
  finalTimedOut = false;
  holdFrames = 0;
  holdStartSec = null;
  requiredClearFrames = requireClear ? AUTO_ADVANCE_CLEAR_FRAMES : 0;
  clearFramesSeen = 0;
  stage1Armed = !requireClear;
  stageStatuses = ['PENDING', 'PENDING', 'PENDING', 'PENDING'];
  stageCaptures = [null, null, null, null];
  stageDefectCodes = [null, null, null, null];
  stageDefectScores = [0, 0, 0, 0];
  stageDefectCaptures = [null, null, null, null];
  stageNotes = ['', '', '', ''];
  stageSplits = [null, null, null, null];
  stageConfs = [null, null, null, null];
  hasSetActivity = false;
  finalizingSet = false;
  cooldownUntil = 0;
  autoResetArmed = false;
  warnStreak = 0;
  cleanWarnStreak = 0;
  activeWarnPair = null;
  latestSegments = [];
  hideDefect();
  $('resultOverlay').style.display = 'none';
  updateOperatorButtons();
  updateHudPills();
  renderStageSlots();
  if (isFree()) {
    setAlert('info', 'Free-Explore: all segmentation masks are shown, no timer.');
  } else if (!stage1Armed) {
    setAlert('info', `Clear previous set from camera view (0/${requiredClearFrames} empty frames) to arm ${currentSetId()}\u2026`);
  } else {
    setAlert('info', `STAGE 1/4 (${currentSetId()}): Show 1. FLOW DETECTOR steadily to start the 40.0s check.`);
  }
}

function updateOperatorButtons() {
  const free = isFree();
  const activeGuided = !free && currentStage >= 1 && currentStage <= 4;
  const endedSet = !free && (currentStage === 0 || currentStage === 5);
  $('btnSkipStageTop').style.display = activeGuided ? 'inline-block' : 'none';
  $('btnFinishReportTop').style.display = activeGuided ? 'inline-block' : 'none';
  $('btnNextSetTop').style.display = endedSet ? 'inline-block' : 'none';
  $('operatorBar').style.display = 'flex';
  if (free) {
    $('operatorHint').textContent =
      '\ud83d\udd2c Free-Explore Mode active \u2014 rendering all detected segmentation masks without 40.0s timer.';
  } else if (activeGuided) {
    $('operatorHint').textContent =
      `Active ${currentSetId()} (Stage ${currentStage}/4): Skip current item if missing, or finish now to announce missing items.`;
  } else if (endedSet) {
    $('operatorHint').textContent =
      `${currentSetId()} finalized \u2014 click \u25b6 Start Next Set (or press Space / Enter) when ready for the next kit.`;
  }
}

// Start next set if finished, or restart the running set.
function resetNowClicked() {
  if (currentStage === 5 || currentStage === 0) {
    advanceToNextSet(false);
  } else {
    resetGuidedSet(false);
    if (currentMode === 'video') {
      const fv = $('fileVideo');
      if (fv.src) { setsCompletedInVideo = 0; fv.currentTime = 0; fv.play(); }
    }
  }
}

function advanceToNextSet(requireClear = false) {
  setNumber++;
  resetGuidedSet(Boolean(requireClear));
}

function replayVideo() {
  const fv = $('fileVideo');
  if (!fv.src) return;
  setsCompletedInVideo = 0;
  resetGuidedSet(false);
  fv.currentTime = 0;
  fv.play();
}

// Operator control 1: Skip current missing stage (starting 40.0s timer if Stage 1!)
async function skipCurrentStage() {
  if (isFree() || finalizingSet || currentStage < 1 || currentStage > 4) return;
  const idx = currentStage - 1;
  const clk = clockSec();
  hasSetActivity = true;

  // Capture any currently visible defect on this stage before marking MISSING
  stage1Armed = true;
  if (latestSegments && latestSegments.length) {
    const by = {};
    for (const s of latestSegments) {
      const lbl = getSegLabel(s);
      if (lbl && (!by[lbl] || s.confidence > by[lbl].confidence)) by[lbl] = s;
    }
    recordOpportunisticDefects(by, getActiveMediaEl(), true);
  }

  if (idx === 0 && timerStartSec === null) {
    timerStartSec = clk;
  }

  stageStatuses[idx] = 'MISSING';
  const info = getMissingStageInfo(idx);
  stageNotes[idx] = `MISSING: ${info.reason}`;
  holdFrames = 0;
  holdStartSec = null;
  hideDefect();
  clearInterpolatedTracks();
  playTone(330, 0.14);

  if (idx < 3) {
    currentStage = idx + 2;
    syncRenderTracksWithLatest();
    updateOperatorButtons();
    updateHudPills();
    renderStageSlots();
    const timerNote = idx === 0 ? ' (40.0s timer STARTED)' : '';
    setAlert(
      'warn',
      `\u23ed Stage ${idx + 1} ${STAGE_SHORT[idx]} marked MISSING (${info.reason})${timerNote}. Now show ${STAGE_TITLES[currentStage - 1]}.`
    );
  } else {
    await finalizeGuidedSet({ reason: 'skip_stage4', timedOut: false });
  }
}

// Operator control 2: Finish set immediately & report all unverified stages as MISSING
async function finishAndReportMissing() {
  if (isFree() || finalizingSet || currentStage < 1 || currentStage > 4) return;
  if (latestSegments && latestSegments.length) {
    const by = {};
    for (const s of latestSegments) {
      const lbl = getSegLabel(s);
      if (lbl && (!by[lbl] || s.confidence > by[lbl].confidence)) by[lbl] = s;
    }
    recordOpportunisticDefects(by, getActiveMediaEl(), true);
  }
  await finalizeGuidedSet({ reason: 'operator_finish', timedOut: false });
}

function updateHudPills() {
  const hud = $('guidedHud');
  const hl = $('hudHeadline');

  if (isFree()) {
    hud.className = 'guided-hud';
    hl.textContent = '\ud83d\udd2c FREE-EXPLORE PURE SEGMENTATION MODE \u2014 SHOW ANY OBJECTS';
    for (let i = 1; i <= 4; i++) { const el = $(`pill${i}`); el.className = 'stage-pill'; el.textContent = PILL_NAMES[i - 1]; }
    return;
  }

  if (currentStage >= 1 && currentStage <= 4) {
    hud.className = timerStartSec !== null ? 'guided-hud state-active' : 'guided-hud';
    const actionTxt = (currentStage === 1 && timerStartSec === null)
      ? `SHOW 1. FLOW DETECTOR TO START 40.0s CHECK (${currentSetId()})`
      : `SHOW ${PILL_NAMES[currentStage - 1].toUpperCase()} (${currentSetId()})`;
    hl.textContent = `\ud83d\udfe1 GUIDED CHECK \u2014 STAGE ${currentStage}/4 \u2014 ${actionTxt}`;
  } else if (currentStage === 5) {
    hud.className = 'guided-hud state-pass';
  } else if (currentStage === 0) {
    hud.className = 'guided-hud state-fail';
  }

  for (let i = 1; i <= 4; i++) {
    const el = $(`pill${i}`);
    const st = stageStatuses[i - 1];
    if (st === 'VERIFIED') {
      el.className = 'stage-pill done';
      el.textContent = `\u2705 ${PILL_NAMES[i - 1]} \u00b7 ${stageSplits[i - 1].toFixed(1)}s`;
    } else if (st === 'MISSING') {
      el.className = 'stage-pill failed';
      el.textContent = `\u274c MISSING: ${STAGE_SHORT[i - 1]}`;
    } else if (i === currentStage) {
      el.className = (i === 2 && defectActive) ? 'stage-pill blocked' : 'stage-pill active';
      el.textContent = (i === 2 && defectActive) ? `\u26d4 BLOCKED \u2014 ${PILL_NAMES[1]}` : `\ud83d\udc49 SHOW ${PILL_NAMES[i - 1]}`;
    } else {
      el.className = 'stage-pill';
      el.textContent = PILL_NAMES[i - 1];
    }
  }
}

function renderStageSlots() {
  for (let i = 0; i < 4; i++) {
    const slot = $(`slot${i + 1}`);
    const st = stageStatuses[i];
    if (st === 'VERIFIED' && stageCaptures[i]) {
      slot.className = 'stage-slot locked';
      slot.innerHTML = `<img src="${stageCaptures[i]}" alt="stage ${i + 1}" />` +
        `<div class="cap">\u2705 ${STAGE_TITLES[i]}</div>` +
        `<div class="meta">mask ${Math.round(stageConfs[i] * 100)}% \u00b7 split ${stageSplits[i].toFixed(1)}s</div>`;
    } else if (st === 'VERIFIED') {
      slot.className = 'stage-slot locked';
      slot.innerHTML = `<div style="padding:22px 8px;font-size:0.78rem;color:#34d399;font-weight:800;">\u2705 VERIFIED</div>` +
        `<div class="cap">\u2705 ${STAGE_TITLES[i]}</div>` +
        `<div class="meta">mask ${Math.round((stageConfs[i] || 0) * 100)}% \u00b7 split ${(stageSplits[i] || 0).toFixed(1)}s</div>`;
    } else if (st === 'MISSING') {
      const info = getMissingStageInfo(i);
      slot.className = 'stage-slot missing';
      if (stageDefectCaptures[i]) {
        slot.innerHTML = `<img src="${stageDefectCaptures[i]}" alt="missing stage ${i + 1}" />` +
          `<div class="cap">\u274c MISSING \u00b7 ${STAGE_TITLES[i]}</div>` +
          `<div class="meta">${info.reason}</div>`;
      } else {
        slot.innerHTML = `<div><span class="miss-badge">\u274c MISSING</span></div>` +
          `<div class="cap">${STAGE_TITLES[i]}</div>` +
          `<div class="meta">${info.reason}</div>`;
      }
    } else if (i === 1 && currentStage === 2 && defectActive) {
      slot.className = 'stage-slot blocked';
      slot.innerHTML = `<div style="padding:22px 8px;font-size:0.75rem;color:#fca5a5;font-weight:800;">\u26d4 BLOCKED<br/>fix Allen key</div><div class="cap">${STAGE_TITLES[i]}</div>`;
    } else {
      slot.className = 'stage-slot';
      slot.innerHTML = `<div style="padding:26px 8px;font-size:0.75rem;color:var(--muted);">${currentStage === i + 1 ? '\ud83d\udc49 Scanning...' : 'Pending'}</div><div class="cap">${STAGE_TITLES[i]}</div>`;
    }
  }
}

function setAlert(kind, msg) {
  $('liveAlert').className = `alert-bar alert-${kind}`;
  $('alertMsg').textContent = msg;
}

function showDefect(kind, msg) {
  const b = $('defectBanner');
  b.className = kind === 'hint' ? 'defect-banner hint' : 'defect-banner';
  b.textContent = (kind === 'hint' ? '\ud83d\udd0d ' : '\u26d4 ') + msg;
  b.style.display = 'block';
  const was = defectActive;
  defectActive = (kind === 'defect');
  if (was !== defectActive) { updateHudPills(); renderStageSlots(); }
}

function hideDefect() {
  warnStreak = 0;
  cleanWarnStreak = 0;
  activeWarnPair = null;
  $('defectBanner').style.display = 'none';
  if (defectActive) { defectActive = false; updateHudPills(); renderStageSlots(); }
}

// ===== Smooth closed midpoint quadratic-Bezier mask contours + 60 FPS client interpolation (ZERO boxes!) =====
function pillPath(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function prepareSmoothPolygon(rawPoly, numPts = SMOOTH_VERTEX_COUNT) {
  if (!Array.isArray(rawPoly) || rawPoly.length < 3) return [];
  const cleaned = [];
  for (let i = 0; i < rawPoly.length; i++) {
    const px = Number(rawPoly[i][0]);
    const py = Number(rawPoly[i][1]);
    if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
    if (!cleaned.length || Math.hypot(px - cleaned[cleaned.length - 1][0], py - cleaned[cleaned.length - 1][1]) >= 0.4) {
      cleaned.push([px, py]);
    }
  }
  if (cleaned.length > 2 && Math.hypot(cleaned[0][0] - cleaned[cleaned.length - 1][0], cleaned[0][1] - cleaned[cleaned.length - 1][1]) < 0.4) {
    cleaned.pop();
  }
  if (cleaned.length < 3) return rawPoly;

  // Enforce consistent clockwise winding in screen coordinates so vertex lerp never twists
  let signed2 = 0;
  for (let i = 0; i < cleaned.length; i++) {
    const a = cleaned[i], b = cleaned[(i + 1) % cleaned.length];
    signed2 += a[0] * b[1] - b[0] * a[1];
  }
  if (signed2 < 0) cleaned.reverse();

  // 2-pass closed-ring Laplacian smoothing to eliminate spiky 1-vertex teeth before resampling
  let ring = cleaned;
  const n = cleaned.length;
  for (let pass = 0; pass < 2; pass++) {
    const nextRing = new Array(n);
    for (let i = 0; i < n; i++) {
      const prev = ring[(i - 1 + n) % n];
      const curr = ring[i];
      const next = ring[(i + 1) % n];
      nextRing[i] = [
        0.22 * prev[0] + 0.56 * curr[0] + 0.22 * next[0],
        0.22 * prev[1] + 0.56 * curr[1] + 0.22 * next[1],
      ];
    }
    ring = nextRing;
  }

  // Equidistant closed-perimeter arc-length resampling to fixed numPts vertices
  const cum = [0];
  let totalLen = 0;
  for (let i = 0; i < n; i++) {
    const a = ring[i], b = ring[(i + 1) % n];
    totalLen += Math.hypot(b[0] - a[0], b[1] - a[1]);
    cum.push(totalLen);
  }
  if (totalLen < 1e-3) return ring;

  const out = new Array(numPts);
  let segIdx = 0;
  for (let k = 0; k < numPts; k++) {
    const targetD = (k / numPts) * totalLen;
    while (segIdx < n - 1 && cum[segIdx + 1] < targetD) segIdx++;
    const segLen = Math.max(1e-6, cum[segIdx + 1] - cum[segIdx]);
    const t = Math.max(0, Math.min(1, (targetD - cum[segIdx]) / segLen));
    const a = ring[segIdx], b = ring[(segIdx + 1) % n];
    out[k] = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  }
  return out;
}

function alignPolygonPhase(refPts, candPts) {
  const n = refPts.length;
  if (n !== candPts.length || n < 3) return candPts;
  let bestShift = 0;
  let bestCost = Infinity;
  for (let s = 0; s < n; s++) {
    let cost = 0;
    for (let i = 0; i < n; i++) {
      const r = refPts[i], c = candPts[(i + s) % n];
      const dx = r[0] - c[0], dy = r[1] - c[1];
      cost += dx * dx + dy * dy;
      if (cost >= bestCost) break;
    }
    if (cost < bestCost) {
      bestCost = cost;
      bestShift = s;
    }
  }
  if (bestShift === 0) return candPts;
  const aligned = new Array(n);
  for (let i = 0; i < n; i++) aligned[i] = candPts[(i + bestShift) % n];
  return aligned;
}

function syncRenderTracksWithLatest() {
  const visible = (currentStage === 0 || currentStage === 5) && !isFree()
    ? []
    : filterSegmentsForDisplay(latestSegments);

  if (!visible.length) {
    // Clear immediately when server reports zero visible objects so masks never hang in mid-air after removal
    activeRenderTracks = [];
    return;
  }

  const usedTracks = new Set();
  const nextTracks = [];

  for (const seg of visible) {
    const lbl = getSegLabel(seg);
    const rawPoly = getSegNormPolygon(seg);
    if (!lbl || rawPoly.length < 3) continue;
    const smoothPts = prepareSmoothPolygon(rawPoly, SMOOTH_VERTEX_COUNT);
    if (smoothPts.length < 3) continue;
    const cent = getSegNormCentroid(seg);

    // Match closest active track of the same class
    let bestTr = null;
    let bestDist = 220.0;
    for (const tr of activeRenderTracks) {
      if (usedTracks.has(tr.id) || tr.label !== lbl) continue;
      const d = Math.hypot(cent[0] - tr.displayCentroid[0], cent[1] - tr.displayCentroid[1]);
      if (d < bestDist) {
        bestDist = d;
        bestTr = tr;
      }
    }

    if (bestTr) {
      usedTracks.add(bestTr.id);
      const aligned = alignPolygonPhase(bestTr.displayPts, smoothPts);
      const cShift = Math.hypot(cent[0] - bestTr.displayCentroid[0], cent[1] - bestTr.displayCentroid[1]);
      let sqSum = 0;
      for (let i = 0; i < aligned.length; i++) {
        const dx = aligned[i][0] - bestTr.displayPts[i][0];
        const dy = aligned[i][1] - bestTr.displayPts[i][1];
        sqSum += dx * dx + dy * dy;
      }
      const rmsShift = Math.sqrt(sqSum / Math.max(1, aligned.length));

      // Stationary deadband: suppress micro-tremor on still objects while gliding smoothly when moving
      if (cShift < 7.5 && rmsShift < 11.5) {
        const damp = 0.14;
        bestTr.targetPts = bestTr.targetPts.map((pt, i) => [
          pt[0] + (aligned[i][0] - pt[0]) * damp,
          pt[1] + (aligned[i][1] - pt[1]) * damp,
        ]);
        if (cShift >= 4.0) {
          bestTr.targetCentroid = [
            bestTr.targetCentroid[0] + (cent[0] - bestTr.targetCentroid[0]) * damp,
            bestTr.targetCentroid[1] + (cent[1] - bestTr.targetCentroid[1]) * damp,
          ];
        }
      } else {
        bestTr.targetPts = aligned;
        bestTr.targetCentroid = [cent[0], cent[1]];
        if (cShift > 165.0) {
          // Fast motion catch-up so contours never trail far behind rapid hand sweeps
          bestTr.displayPts = bestTr.displayPts.map((pt, i) => [
            pt[0] + (aligned[i][0] - pt[0]) * 0.6,
            pt[1] + (aligned[i][1] - pt[1]) * 0.6,
          ]);
          bestTr.displayCentroid = [
            bestTr.displayCentroid[0] + (cent[0] - bestTr.displayCentroid[0]) * 0.6,
            bestTr.displayCentroid[1] + (cent[1] - bestTr.displayCentroid[1]) * 0.6,
          ];
        }
      }
      bestTr.confidence = 0.55 * bestTr.confidence + 0.45 * (seg.confidence || 0);
      bestTr.friendly_name = seg.friendly_name || lbl;
      bestTr.retiring = false;
      nextTracks.push(bestTr);
    } else {
      nextTracks.push({
        id: nextTrackId++,
        label: lbl,
        friendly_name: seg.friendly_name || lbl,
        confidence: seg.confidence || 0,
        displayPts: smoothPts.map(p => [p[0], p[1]]),
        targetPts: smoothPts.map(p => [p[0], p[1]]),
        displayCentroid: [cent[0], cent[1]],
        targetCentroid: [cent[0], cent[1]],
        opacity: 0.45,
        retiring: false,
      });
    }
  }

  for (const tr of activeRenderTracks) {
    if (!usedTracks.has(tr.id)) {
      // Drop unmatched tracks promptly so removed classes never linger over open background
      continue;
    }
  }
  activeRenderTracks = nextTracks;
}

function stepInterpolatedTracks(dtSec) {
  if (!activeRenderTracks.length) return [];
  const tLerp = 1.0 - Math.exp(-18.5 * dtSec);
  const fadeIn = 1.0 - Math.exp(-16.0 * dtSec);
  const fadeOut = 1.0 - Math.exp(-22.0 * dtSec);
  const alive = [];

  for (const tr of activeRenderTracks) {
    if (tr.retiring) {
      tr.opacity += (0.0 - tr.opacity) * fadeOut;
      if (tr.opacity <= 0.06) continue;
    } else {
      tr.opacity += (1.0 - tr.opacity) * fadeIn;
    }

    const dcx = tr.targetCentroid[0] - tr.displayCentroid[0];
    const dcy = tr.targetCentroid[1] - tr.displayCentroid[1];
    if (Math.hypot(dcx, dcy) > 0.3) {
      tr.displayCentroid[0] += dcx * tLerp;
      tr.displayCentroid[1] += dcy * tLerp;
    }

    const n = Math.min(tr.displayPts.length, tr.targetPts.length);
    for (let i = 0; i < n; i++) {
      const dx = tr.targetPts[i][0] - tr.displayPts[i][0];
      const dy = tr.targetPts[i][1] - tr.displayPts[i][1];
      if (Math.abs(dx) > 0.25 || Math.abs(dy) > 0.25) {
        tr.displayPts[i][0] += dx * tLerp;
        tr.displayPts[i][1] += dy * tLerp;
      }
    }

    alive.push({
      label: tr.label,
      friendly_name: tr.friendly_name,
      confidence: tr.confidence,
      norm_polygon: tr.displayPts,
      norm_centroid: tr.displayCentroid,
      _opacity: Math.max(0.05, Math.min(1.0, tr.opacity)),
      _preSmoothed: true,
    });
  }
  activeRenderTracks = activeRenderTracks.filter(t => !t.retiring || t.opacity > 0.06);
  return alive;
}

function traceSmoothClosedSpline(ctx, pts, cw, ch) {
  const k = pts.length;
  if (k < 3) return;
  const lastX = (pts[k - 1][0] / 1000.0) * cw;
  const lastY = (pts[k - 1][1] / 1000.0) * ch;
  const firstX = (pts[0][0] / 1000.0) * cw;
  const firstY = (pts[0][1] / 1000.0) * ch;

  ctx.beginPath();
  ctx.moveTo((lastX + firstX) * 0.5, (lastY + firstY) * 0.5);
  for (let i = 0; i < k; i++) {
    const curr = pts[i];
    const next = pts[(i + 1) % k];
    const cpx = (curr[0] / 1000.0) * cw;
    const cpy = (curr[1] / 1000.0) * ch;
    const midX = (((curr[0] + next[0]) * 0.5) / 1000.0) * cw;
    const midY = (((curr[1] + next[1]) * 0.5) / 1000.0) * ch;
    ctx.quadraticCurveTo(cpx, cpy, midX, midY);
  }
  ctx.closePath();
}

function drawPureMasksOnContext(ctx, cw, ch, segments) {
  const fontPx = Math.max(12, Math.round(cw / 54));
  const lw = Math.max(2, cw / 300);
  const placedPills = [];
  for (const seg of segments) {
    const lbl = getSegLabel(seg);
    const col = (META && META.colors && META.colors[lbl]) || [16, 185, 129];
    const alphaScale = typeof seg._opacity === 'number' ? seg._opacity : 1.0;
    const stroke = `rgb(${col.join(',')})`;
    const rawPoly = getSegNormPolygon(seg);
    if (rawPoly.length < 3) continue;
    const poly = seg._preSmoothed ? rawPoly : prepareSmoothPolygon(rawPoly, SMOOTH_VERTEX_COUNT);
    if (poly.length < 3) continue;

    ctx.save();
    ctx.globalAlpha = alphaScale;
    traceSmoothClosedSpline(ctx, poly, cw, ch);
    ctx.fillStyle = `rgba(${col.join(',')}, 0.34)`;
    ctx.fill();

    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.save();
    ctx.shadowColor = stroke;
    ctx.shadowBlur = 12;
    ctx.lineWidth = lw * 1.85;
    ctx.strokeStyle = 'rgba(255,255,255,0.88)';
    ctx.stroke();
    ctx.restore();
    ctx.lineWidth = lw * 1.05;
    ctx.strokeStyle = stroke;
    ctx.stroke();

    const [ncx, ncy] = getSegNormCentroid(seg);
    const cx = (ncx / 1000.0) * cw;
    const cy = (ncy / 1000.0) * ch;
    const caption = `${seg.friendly_name || lbl} ${Math.round((seg.confidence || 0) * 100)}%`;
    ctx.font = `bold ${fontPx}px Inter, sans-serif`;
    const tw = ctx.measureText(caption).width + 16;
    const th = fontPx + 10;
    const rx = Math.max(4, Math.min(cw - tw - 4, cx - tw / 2));
    let ry = Math.max(4, Math.min(ch - th - 4, cy - th / 2));
    for (let attempt = 0; attempt < 4; attempt++) {
      const clash = placedPills.find(p =>
        rx < p.x + p.w + 4 && rx + tw + 4 > p.x && ry < p.y + p.h + 4 && ry + th + 4 > p.y
      );
      if (!clash) break;
      ry = (clash.y + clash.h + th + 8 <= ch - 4) ? (clash.y + clash.h + 5) : Math.max(4, clash.y - th - 5);
    }
    placedPills.push({ x: rx, y: ry, w: tw, h: th });

    pillPath(ctx, rx, ry, tw, th, th / 2);
    ctx.fillStyle = stroke;
    ctx.fill();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.fillText(caption, rx + 8, ry + th / 2 + 1);
    ctx.textBaseline = 'alphabetic';
    ctx.restore();
  }
}

function captureAnnotatedProofDataUrl(sourceEl, segments) {
  if (!sourceEl) return '';
  const vw = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width || 0;
  const vh = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height || 0;
  if (vw <= 0 || vh <= 0) return '';
  const sc = Math.min(1.0, 640.0 / Math.max(vw, vh));
  const cw = Math.round(vw * sc);
  const ch = Math.round(vh * sc);
  proofCanvas.width = cw;
  proofCanvas.height = ch;
  const ctx = proofCanvas.getContext('2d');
  ctx.drawImage(sourceEl, 0, 0, cw, ch);
  drawPureMasksOnContext(ctx, cw, ch, segments);
  return proofCanvas.toDataURL('image/jpeg', 0.88);
}

// Track Stage-2 pouch/key defects and Stage-4 unplated housing sightings during active check
function recordOpportunisticDefects(by, sourceEl, forceNow = false) {
  if (!forceNow && currentStage === 1 && timerStartSec === null) return;
  if (Object.keys(by).length > 0 && (timerStartSec !== null || currentStage > 1)) hasSetActivity = true;

  if (stageStatuses[1] !== 'VERIFIED') {
    const cand2 = by['allen_key_in_cover'];
    const emp = by['empty_cover_only'];
    const loose = by['loose_allen_key'];
    let defect = null;
    if (emp && (!loose || emp.confidence >= loose.confidence)) defect = emp;
    else if (loose) defect = loose;

    if (defect && (!cand2 || defect.confidence > cand2.confidence + DEFECT_MARGIN)) {
      const score = defect.confidence + (currentStage === 2 ? 0.2 : 0.0);
      if (!stageDefectCodes[1] || score >= stageDefectScores[1]) {
        stageDefectCodes[1] = getSegLabel(defect);
        stageDefectScores[1] = score;
        const snap = captureAnnotatedProofDataUrl(sourceEl, [defect]);
        if (snap) stageDefectCaptures[1] = snap;
      }
    }
  }

  if (currentStage === 4 && stageStatuses[3] !== 'VERIFIED') {
    if (!by['front_plate'] && by['flow_detector']) {
      const fd = by['flow_detector'];
      if (!stageDefectCodes[3] || fd.confidence >= stageDefectScores[3]) {
        stageDefectCodes[3] = 'unplated_housing';
        stageDefectScores[3] = fd.confidence;
        const snap = captureAnnotatedProofDataUrl(sourceEl, [fd]);
        if (snap) stageDefectCaptures[3] = snap;
      }
    }
  }
}

// ===== Guided state machine =====
function lockStage(idx, seg, extraSegs, videoEl) {
  const clk = clockSec();
  hasSetActivity = true;
  if (idx === 0 && timerStartSec === null) timerStartSec = clk;
  const split = Math.max(0, clk - (timerStartSec !== null ? timerStartSec : clk));
  const snap = captureAnnotatedProofDataUrl(videoEl, [seg, ...extraSegs]);
  if (snap) stageCaptures[idx] = snap;
  stageStatuses[idx] = 'VERIFIED';
  stageSplits[idx] = split;
  stageConfs[idx] = seg.confidence;
  stageNotes[idx] = `${Math.round(seg.confidence * 100)}% \u00b7 ${split.toFixed(1)}s`;
  holdFrames = 0;
  holdStartSec = null;
  hideDefect();
  return split;
}

async function processGuidedStateMachine(segments, videoEl) {
  if (isFree()) {
    const names = segments.map(s => `${s.friendly_name || getSegLabel(s)} (${Math.round((s.confidence || 0) * 100)}%)`);
    setAlert(segments.length ? 'ok' : 'info', segments.length ? `Segmented: ${names.join(' \u00b7 ')}` : 'Desk clear \u2014 place any object');
    return;
  }
  if (finalizingSet || currentStage === 5 || currentStage === 0) return;

  const clk = clockSec();
  if (timerStartSec !== null) {
    if (clk < timerStartSec - 0.25) { resetGuidedSet(false); return; }   // video seeked backwards
    const elapsed = clk - timerStartSec;
    if (elapsed > MAX_WINDOW_SEC) {
      await finalizeGuidedSet({ reason: 'timeout', timedOut: true, elapsedOverride: elapsed });
      return;
    }
  }

  const by = {};
  for (const s of segments) {
    const lbl = getSegLabel(s);
    if (lbl && (!by[lbl] || s.confidence > by[lbl].confidence)) by[lbl] = s;
  }

  // If Auto-Advance Sets is ON, require >= 4 empty frames before arming Stage 1 so an object left on desk never auto-starts a duplicate set
  if (currentStage === 1 && !stage1Armed) {
    if (Object.keys(by).length === 0) {
      clearFramesSeen++;
      if (clearFramesSeen >= requiredClearFrames) {
        stage1Armed = true;
        setAlert('info', `STAGE 1/4 (${currentSetId()}): Desk cleared \u2014 show 1. FLOW DETECTOR steadily to start 40.0s check.`);
      } else {
        setAlert('info', `\ud83e\uddf9 Clear previous set from camera view (${clearFramesSeen}/${requiredClearFrames} empty frames) to arm ${currentSetId()}\u2026`);
      }
    } else {
      clearFramesSeen = 0;
      setAlert('info', `\ud83e\uddf9 Clear previous set from camera view (0/${requiredClearFrames} empty frames) to arm ${currentSetId()} (or click \ud83d\udd04 RESET SET).`);
    }
    return;
  }

  recordOpportunisticDefects(by, videoEl, false);

  let cand = by[STAGE_LABELS[currentStage - 1]] || null;
  let rawWarn = null;

  if (currentStage === 1 && cand && !isValidStage1Candidate(cand)) {
    cand = null;
  } else if (currentStage === 2) {
    const e = by['empty_cover_only'], l = by['loose_allen_key'];
    let defect = null, msg = '';
    if (e && (!l || e.confidence >= l.confidence)) { defect = e; msg = MSG_EMPTY; }
    else if (l) { defect = l; msg = MSG_LOOSE; }
    if (defect && (!cand || defect.confidence >= cand.confidence + DEFECT_MARGIN)) {
      cand = null;
      rawWarn = ['defect', msg];
    } else if (!isValidStage2Candidate(cand, e, l)) {
      cand = null;
    }
  } else if (currentStage === 4 && !cand && by['flow_detector']) {
    rawWarn = ['hint', MSG_PLATE];
  }

  // Debounce Stage-2 / Stage-4 warning banners (>= 3 consecutive frames to show, 2 clean frames to clear)
  if (rawWarn) {
    cleanWarnStreak = 0;
    warnStreak++;
    if (warnStreak >= DEFECT_SHOW_FRAMES || activeWarnPair !== null) {
      activeWarnPair = rawWarn;
      showDefect(activeWarnPair[0], activeWarnPair[1]);
      setAlert('warn', (activeWarnPair[0] === 'defect' ? '\u26a0\ufe0f DEFECT \u2014 STAGE 2 BLOCKED: ' : '\ud83d\udd0d STAGE 4/4: ') + activeWarnPair[1]);
    }
  } else {
    warnStreak = 0;
    if (activeWarnPair !== null) {
      cleanWarnStreak++;
      if (cleanWarnStreak >= DEFECT_CLEAR_FRAMES) {
        hideDefect();
      }
    }
  }

  if (!cand) {
    holdFrames = 0;
    holdStartSec = null;
    if (!activeWarnPair) {
      const hints = [
        'Show 1. FLOW DETECTOR steadily (\u226558% conf) to start the 40.0s check (or click \u23ed Skip Missing Stage)',
        'STAGE 2/4: Show ALLEN KEY IN COVER inside camera view...',
        'STAGE 3/4: Show WIKA OPERATING MANUAL inside camera view...',
        'STAGE 4/4: Tilt the Flow Detector to show the SILVER FRONT RATING PLATE...'
      ];
      setAlert('info', `\ud83d\udc49 ${hints[currentStage - 1]}`);
    }
    return;
  }

  // Stage-1 & Stage-2 stricter dwell lock on GPU; crisp 2-frame lock in CPU/mobile mode
  const cpuFast = Boolean(META && META.device_mode === 'cpu');
  const reqFrames = cpuFast ? 2 : (currentStage === 1 ? STAGE1_MIN_LOCK_FRAMES : (currentStage === 2 ? STAGE2_MIN_LOCK_FRAMES : MIN_LOCK_FRAMES));
  const reqDwell = cpuFast ? 0.30 : (currentStage === 1 ? STAGE1_DWELL_SEC : (currentStage === 2 ? STAGE2_DWELL_SEC : DWELL_SEC));
  if (holdStartSec === null) holdStartSec = clk;
  holdFrames++;
  const progress = Math.min(1, Math.min(holdFrames / reqFrames, (clk - holdStartSec) / reqDwell) * 0.5 + Math.max(holdFrames / reqFrames, (clk - holdStartSec) / reqDwell) * 0.5);
  if (holdFrames < reqFrames || (clk - holdStartSec) < reqDwell) {
    setAlert('info', `\ud83d\udd12 Locking ${STAGE_TITLES[currentStage - 1]}\u2026 ${Math.min(99, Math.round(progress * 100))}% (hold steady)`);
    return;
  }

  const idx = currentStage - 1;
  if (idx === 0) {
    lockStage(0, cand, [], videoEl);
    currentStage = 2;
    playTone(784, 0.12);
    setAlert('ok', '\u2705 Stage 1 Flow Detector approved \u2014 40.0s timer STARTED. Now show 2. ALLEN KEY IN COVER.');
  } else if (idx === 1) {
    const extra = (!guidedFocusFilterEnabled && by['cable_tie_tag']) ? [by['cable_tie_tag']] : [];
    const sp = lockStage(1, cand, extra, videoEl);
    currentStage = 3;
    playTone(880, 0.12);
    setAlert('ok', `\u2705 Stage 2 Allen Key in Cover approved (${sp.toFixed(1)}s). Now show 3. WIKA MANUAL.`);
  } else if (idx === 2) {
    const sp = lockStage(2, cand, [], videoEl);
    currentStage = 4;
    playTone(987.77, 0.12);
    setAlert('ok', `\u2705 Stage 3 WIKA Manual approved (${sp.toFixed(1)}s). Final step: 4. FRONT RATING PLATE.`);
  } else {
    const extra = by['flow_detector'] ? [by['flow_detector']] : [];
    const total = lockStage(3, cand, extra, videoEl);
    await finalizeGuidedSet({ reason: 'stage4_locked', timedOut: false, elapsedOverride: total });
    return;
  }
  syncRenderTracksWithLatest();
  updateOperatorButtons();
  updateHudPills();
  renderStageSlots();
}

// Unified end-of-check ("at last") verdict builder, UI display, spoken readout, and proof logger
async function finalizeGuidedSet({ reason = 'complete', timedOut = false, elapsedOverride = null } = {}) {
  if (finalizingSet || currentStage === 5 || currentStage === 0) return;
  finalizingSet = true;
  hideDefect();

  const clk = clockSec();
  const elapsed = elapsedOverride !== null
    ? Math.max(0, elapsedOverride)
    : (timerStartSec !== null ? Math.max(0, clk - timerStartSec) : 0.0);
  finalElapsed = elapsed;
  finalTimedOut = timedOut;

  // Mark every non-VERIFIED stage as MISSING and collect diagnostics
  const missingItems = [];
  const missingShort = [];
  const spokenPhrases = [];
  const stageReasons = [];

  for (let i = 0; i < 4; i++) {
    if (stageStatuses[i] === 'VERIFIED') {
      stageReasons.push('verified');
    } else {
      stageStatuses[i] = 'MISSING';
      const info = getMissingStageInfo(i);
      stageReasons.push(info.reason);
      stageNotes[i] = `MISSING: ${info.reason}`;
      missingItems.push(info);
      missingShort.push(info.title);
      spokenPhrases.push(info.spoken);
    }
  }

  const missingCount = missingItems.length;
  const approved = (missingCount === 0) && !timedOut;
  const sid = currentSetId();
  if (currentMode === 'video') setsCompletedInVideo++;

  // Hold Final Result cleanly without auto-starting a new timed set unless Auto-Advance Sets is explicitly ON
  const videoEnded = (currentMode === 'video' && $('fileVideo').ended);
  autoResetArmed = Boolean(autoAdvanceSets && liveLoopActive && !videoEnded);
  cooldownUntil = performance.now() + (approved ? CELEBRATE_MS : MISSING_HOLD_MS);
  latestSegments = [];
  clearInterpolatedTracks();

  let status = 'APPROVED';
  let spokenText = '';
  let headerText = '';
  let finalSummary = '';

  if (approved) {
    currentStage = 5;
    status = 'APPROVED';
    approvedSets++;
    $('approvedCounter').textContent = approvedSets;
    spokenText = 'Set approved. Nothing missing.';
    headerText = `\u2705 SET APPROVED (${elapsed.toFixed(1)}s / 40.0s) \u2014 ALL 4 ITEMS VERIFIED (NOTHING MISSING)`;
    finalSummary = `${sid}: ${headerText}`;
    $('hudHeadline').textContent = `${sid} \u00b7 ${headerText}`;
    setAlert('ok', `${sid} \u00b7 ${headerText}`);
    playVictoryChime();
  } else {
    currentStage = 0;
    status = timedOut ? 'TIMEOUT_REJECTED' : 'REJECTED';
    spokenText = buildSpokenMissingText(spokenPhrases);
    const shortJoin = missingShort.join(', ');
    headerText = `\u274c SET REJECTED \u2014 MISSING (${missingCount} OF 4): ${shortJoin}`;
    const fullDiagJoin = missingItems.map(m => m.diagnostic).join('; ');
    finalSummary = `${sid} ${status} (${elapsed.toFixed(1)}s / 40.0s) \u2014 MISSING (${missingCount} OF 4): ${fullDiagJoin}`;
    $('hudHeadline').textContent = `${sid} \u00b7 ${headerText} (${elapsed.toFixed(1)}s / 40.0s)`;
    setAlert('warn', `${sid} \u00b7 ${headerText} \u2014 ${fullDiagJoin}`);
    playTone(220, 0.35);
  }

  updateOperatorButtons();
  updateHudPills();
  renderStageSlots();
  renderFinalResultSummary({ sid, approved, timedOut, elapsed, headerText, missingCount, stageReasons, spokenText });
  speakAnnouncement(spokenText);

  lastVerdict = { sid, status, approved, elapsed, missingCount, missingItems, spokenText, finalSummary };
  await submitGuidedSetLog({
    sid,
    status,
    elapsedSec: elapsed,
    notes: finalSummary,
    stageReasons,
    missingItems,
    finalSummary,
    spokenText,
  });
  finalizingSet = false;
}

function renderFinalResultSummary({ sid, approved, timedOut, elapsed, headerText, missingCount, stageReasons, spokenText }) {
  const rowsHtml = [];
  for (let i = 0; i < 4; i++) {
    if (stageStatuses[i] === 'VERIFIED') {
      const confPct = Math.round((stageConfs[i] || 0) * 100);
      const sp = (stageSplits[i] || 0).toFixed(1);
      rowsHtml.push(
        `<div class="chk-row ok"><span>\u2705 ${STAGE_TITLES[i]} \u2014 Verified</span><span>${confPct}% \u00b7 ${sp}s</span></div>`
      );
    } else {
      rowsHtml.push(
        `<div class="chk-row miss"><span>\u274c MISSING: ${STAGE_TITLES[i]} \u2014 ${stageReasons[i]}</span><span>MISSING</span></div>`
      );
    }
  }

  const announceLine = `${voiceAnnounceEnabled ? '\ud83d\udd0a' : '\ud83d\udd07'} Announced: "${spokenText}"`;

  // 1) Prominent Viewport Final Result Overlay
  const ov = $('resultOverlay');
  ov.className = approved ? 'result-overlay' : 'result-overlay fail';
  $('resultBadge').textContent = approved
    ? `${sid} \u00b7 FINAL RESULT \u2014 NOTHING MISSING`
    : (timedOut ? `${sid} \u00b7 40.0s TIMEOUT \u2014 FINAL RESULT \u2014 MISSING ITEMS` : `${sid} \u00b7 FINAL RESULT \u2014 MISSING ITEMS`);
  $('resultTitle').textContent = headerText;
  $('resultChecklist').innerHTML = rowsHtml.join('');
  $('resultAnnounced').textContent = announceLine;
  $('resultSub').textContent = autoResetArmed
    ? `${sid} (${elapsed.toFixed(1)}s / 40.0s) \u00b7 auto-advancing in ${(approved ? CELEBRATE_MS : MISSING_HOLD_MS) / 1000}s (requires 4 clear frames)`
    : `${sid} (${elapsed.toFixed(1)}s / 40.0s) \u00b7 held cleanly \u2014 click \u25b6 Start Next Set or press Space / Enter`;
  ov.style.display = 'flex';

  // 2) Persistent Final Summary Card (remains readable even after overlay closes)
  const card = $('finalSummaryCard');
  card.className = approved ? 'final-summary-card pass' : 'final-summary-card fail';
  $('finalCardHeader').textContent = `${sid} \u00b7 ${headerText}`;
  $('finalCardChecklist').innerHTML = rowsHtml.join('');
  $('finalCardAnnounced').textContent = announceLine;
}

async function submitGuidedSetLog({ sid, status, elapsedSec, notes, stageReasons, missingItems, finalSummary, spokenText }) {
  try {
    const fd = new FormData();
    fd.append('set_id', sid);
    fd.append('status', status);
    fd.append('elapsed_sec', String(elapsedSec.toFixed(2)));
    fd.append('notes', notes);
    for (let i = 0; i < 4; i++) {
      const imgData = stageStatuses[i] === 'VERIFIED' ? (stageCaptures[i] || '') : (stageDefectCaptures[i] || '');
      fd.append(`stage${i + 1}_img`, imgData);
    }
    fd.append('stage_notes_json', JSON.stringify(stageNotes));
    fd.append('stage_splits_json', JSON.stringify(stageSplits.map(v => v === null ? null : Number(v.toFixed(2)))));
    fd.append('stage_confs_json', JSON.stringify(stageConfs.map(v => v === null ? null : Number(v.toFixed(3)))));
    fd.append('stage_statuses_json', JSON.stringify(stageStatuses));
    fd.append('stage_reasons_json', JSON.stringify(stageReasons));
    fd.append('missing_items_json', JSON.stringify(missingItems));
    fd.append('final_summary', finalSummary);
    fd.append('spoken_text', spokenText);

    const r = await fetch('/api/log_guided_set', { method: 'POST', body: fd });
    if (r.ok) {
      const entry = await r.json();
      setLogs.unshift(entry);
      renderSetsGallery();
    }
  } catch (e) {
    console.warn('Set log error:', e);
  }
}

function escapeHtml(s) {
  return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function renderSetsGallery() {
  const gal = $('setsGallery');
  if (!setLogs.length) return;
  gal.innerHTML = '';
  setLogs.slice(0, 12).forEach(item => {
    const ok = item.status === 'APPROVED';
    const div = document.createElement('div');
    div.className = ok ? 'log-card approved' : 'log-card rejected';
    const missTxt = item.missing_items && item.missing_items !== 'NONE'
      ? item.missing_items
      : (item.notes || 'Missing required stage(s)');
    const badgeHtml = ok
      ? `<div class="log-ok-pill">\u2705 All 4 items verified \u2014 Nothing missing</div>`
      : `<div class="log-missing-pill">\u274c Missing: ${escapeHtml(missTxt)}</div>`;
    div.innerHTML = `
      <a href="${item.proof_url}" target="_blank"><img src="${item.proof_url}" alt="${escapeHtml(item.set_id)}" /></a>
      <div class="meta">
        <div style="color:${ok ? '#34d399' : '#f87171'};font-weight:800;">
          ${ok ? '\u2705' : '\u274c'} ${escapeHtml(item.set_id)} \u00b7 ${escapeHtml(item.status)} (${escapeHtml(item.elapsed_sec)}s / 40.0s)
        </div>
        ${badgeHtml}
      </div>`;
    gal.appendChild(div);
  });
}

function masterRenderLoop(rafTs) {
  const fill = $('timerFill');
  const lbl = $('timerLabel');
  const nowMs = typeof rafTs === 'number' ? rafTs : performance.now();
  const dtSec = Math.min(0.06, Math.max(0.001, (nowMs - lastRafMs) / 1000.0));
  lastRafMs = nowMs;

  if (isFree()) {
    fill.className = 'timer-fill'; fill.style.width = '100%';
    lbl.className = 'timer-label'; lbl.textContent = '\ud83d\udd2c Free-Explore (no timer)';
  } else if (currentStage >= 1 && currentStage <= 4 && timerStartSec === null) {
    fill.className = 'timer-fill'; fill.style.width = '100%';
    lbl.className = 'timer-label';
    lbl.textContent = stage1Armed
      ? '\u23f1 0.0s / 40.0s \u2014 starts when Stage 1 locks (\u22654 steady frames)'
      : `\u23f1 Waiting for clear view (${clearFramesSeen}/${requiredClearFrames} empty frames)`;
  } else if (currentStage >= 1 && currentStage <= 4 && timerStartSec !== null) {
    const elapsed = Math.max(0, clockSec() - timerStartSec);
    const rem = Math.max(0, MAX_WINDOW_SEC - elapsed);
    const warn = rem <= WARN_REMAINING_SEC;
    fill.className = warn ? 'timer-fill warn' : 'timer-fill';
    fill.style.width = `${(rem / MAX_WINDOW_SEC) * 100}%`;
    lbl.className = warn ? 'timer-label warn' : 'timer-label';
    lbl.textContent = `\u23f1 ${elapsed.toFixed(1)}s / 40.0s \u00b7 ${rem.toFixed(1)}s left`;
    if (elapsed > MAX_WINDOW_SEC && !finalizingSet) {
      finalizeGuidedSet({ reason: 'timeout', timedOut: true, elapsedOverride: elapsed });
    }
  } else if (currentStage === 5) {
    fill.className = 'timer-fill'; fill.style.width = `${Math.max(0, (1 - (finalElapsed || 0) / MAX_WINDOW_SEC)) * 100}%`;
    lbl.className = 'timer-label'; lbl.textContent = `\u2705 ${(finalElapsed || 0).toFixed(1)}s / 40.0s \u2014 APPROVED (NOTHING MISSING)`;
  } else {
    fill.className = 'timer-fill dead'; fill.style.width = '0%';
    lbl.className = 'timer-label dead';
    const mc = lastVerdict ? lastVerdict.missingCount : 0;
    lbl.textContent = finalTimedOut
      ? `\u26d4 40.0s TIMEOUT \u2014 MISSING ${mc} OF 4 ITEMS`
      : `\u274c SET REJECTED \u2014 MISSING ${mc} OF 4 ITEMS`;
  }

  // Update live countdown subtitle ONLY when Auto-Advance Sets is explicitly enabled
  if (currentStage === 5 || currentStage === 0) {
    if (autoResetArmed && autoAdvanceSets) {
      const remSec = Math.max(0, (cooldownUntil - nowMs) / 1000.0);
      $('resultSub').textContent =
        `${currentSetId()} (${(finalElapsed || 0).toFixed(1)}s / 40.0s) \u00b7 auto-advancing in ${remSec.toFixed(1)}s (or click \u25b6 Start Next Set)`;
      if (nowMs >= cooldownUntil) advanceToNextSet(true);
    }
  }

  const interpolated = stepInterpolatedTracks(dtSec);
  const canvas = $('overlayCanvas');
  const activeVid = currentMode === 'camera' ? $('liveVideo') : (currentMode === 'video' ? $('fileVideo') : null);
  if (activeVid && activeVid.style.display !== 'none' && activeVid.clientWidth > 0) {
    const cw = activeVid.clientWidth;
    const ch = activeVid.clientHeight;
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, cw, ch);
    if (interpolated.length) {
      drawPureMasksOnContext(ctx, cw, ch, interpolated);
    }
  }
  requestAnimationFrame(masterRenderLoop);
}

async function pumpFrame(videoEl) {
  if (inferInFlight || videoEl.videoWidth === 0) return;
  if (!isFree() && (currentStage === 5 || currentStage === 0)) return;
  inferInFlight = true;
  const reqEpoch = streamEpoch;
  const reqSeq = ++nextFrameSeq;
  const sendReset = pendingStreamReset;
  if (sendReset) pendingStreamReset = false;

  try {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    const cpuFast = Boolean(META && META.device_mode === 'cpu');
    const maxDim = cpuFast ? 416.0 : 640.0;
    const jpgQual = cpuFast ? 0.72 : 0.84;
    const sc = Math.min(1.0, maxDim / Math.max(vw, vh));
    offscreen.width = Math.round(vw * sc);
    offscreen.height = Math.round(vh * sc);
    offscreen.getContext('2d').drawImage(videoEl, 0, 0, offscreen.width, offscreen.height);

    const blob = await new Promise(res => offscreen.toBlob(res, 'image/jpeg', jpgQual));
    if (!blob) {
      if (sendReset && reqEpoch === streamEpoch) pendingStreamReset = true;
      return;
    }

    const conf = parseInt($('confSlider').value, 10) / 100.0;
    const fd = new FormData();
    fd.append('file', blob, 'frame.jpg');
    fd.append('conf_threshold', String(conf));
    fd.append('frame_seq', String(reqSeq));
    if (sendReset) fd.append('reset_stream', '1');

    const r = await fetch('/api/segment_frame', { method: 'POST', body: fd });
    if (!r.ok) {
      if (sendReset && reqEpoch === streamEpoch) pendingStreamReset = true;
      return;
    }
    const data = await r.json();
    const respSeq = (data && data.frame_seq != null) ? Number(data.frame_seq) : reqSeq;
    // Discard stale or out-of-order inference responses
    if (reqEpoch !== streamEpoch || respSeq < latestAppliedSeq) return;
    latestAppliedSeq = respSeq;

    if (!isFree() && (currentStage === 5 || currentStage === 0)) {
      latestSegments = [];
      clearInterpolatedTracks();
      return;
    }
    latestSegments = data.detections || [];
    syncRenderTracksWithLatest();

    const shownCount = filterSegmentsForDisplay(latestSegments).length;
    const maskLabel = (!isFree() && guidedFocusFilterEnabled && shownCount !== latestSegments.length)
      ? `Masks: ${shownCount}/${latestSegments.length} (Focus)`
      : `Masks: ${latestSegments.length}`;
    $('latencyBadge').textContent =
      `ML Latency: ${Math.round(data.latency_sec * 1000)} ms (${data.fps_equiv} FPS) \u00b7 ${maskLabel}`;

    await processGuidedStateMachine(latestSegments, videoEl);
  } catch (e) {
    if (sendReset && reqEpoch === streamEpoch) pendingStreamReset = true;
    console.warn('Segment pump error:', e);
  } finally {
    inferInFlight = false;
  }
}

async function refreshCameras() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter(d => d.kind === 'videoinput');
    const sel = $('cameraSelect');
    const prev = sel.value;
    sel.innerHTML = cams.length ? '' : '<option value="">Default Webcam</option>';
    cams.forEach((c, i) => {
      const opt = document.createElement('option');
      opt.value = c.deviceId;
      opt.textContent = c.label || `Camera ${i + 1}`;
      sel.appendChild(opt);
    });
    if (prev) sel.value = prev;
  } catch (e) {}
}

function switchMode(mode) {
  const changed = currentMode !== mode;
  currentMode = mode;
  $('tabCam').classList.toggle('active', mode === 'camera');
  $('tabVid').classList.toggle('active', mode === 'video');
  $('tabPhoto').classList.toggle('active', mode === 'photo');
  $('panelCamera').style.display = mode === 'camera' ? 'block' : 'none';
  $('panelVideo').style.display = mode === 'video' ? 'block' : 'none';
  $('panelPhoto').style.display = mode === 'photo' ? 'block' : 'none';

  if (mode !== 'camera') stopLiveCamera();
  if (mode !== 'video') {
    const fv = $('fileVideo');
    fv.pause();
    fv.style.display = 'none';
  }
  if (mode === 'photo') {
    $('overlayCanvas').style.display = 'none';
    markStreamReset(true);
  }
  if (changed && mode !== 'photo') resetGuidedSet(false);
}

async function startLiveCamera() {
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(
        window.isSecureContext
          ? 'Browser camera API is unavailable on this device. Use Video File or Test Photo mode.'
          : 'Live webcam requires HTTPS (or http://localhost). Open the deployed HTTPS URL or use Video File / Test Photo.'
      );
    }
    if (camStream) stopLiveCamera();
    const devId = $('cameraSelect').value;
    camStream = await navigator.mediaDevices.getUserMedia({
      video: devId
        ? { deviceId: { exact: devId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    });
    await refreshCameras();
    const lv = $('liveVideo');
    lv.srcObject = camStream;
    $('emptyPrompt').style.display = 'none';
    $('photoImg').style.display = 'none';
    $('fileVideo').style.display = 'none';
    lv.style.display = 'block';
    $('overlayCanvas').style.display = 'block';
    $('btnStartCam').style.display = 'none';
    $('btnStopCam').style.display = 'block';

    resetGuidedSet();
    liveLoopActive = true;
    while (liveLoopActive && currentMode === 'camera') {
      if (lv.readyState >= 2 && lv.videoWidth > 0) {
        await pumpFrame(lv);
        await new Promise(r => setTimeout(r, 5));
      } else {
        await new Promise(r => setTimeout(r, 80));
      }
    }
  } catch (err) {
    alert('Camera access error: ' + err.message);
  }
}

function stopLiveCamera() {
  liveLoopActive = false;
  autoResetArmed = false;
  markStreamReset(true);
  if (camStream) {
    camStream.getTracks().forEach(t => t.stop());
    camStream = null;
  }
  const lv = $('liveVideo');
  lv.srcObject = null;
  lv.style.display = 'none';
  $('btnStartCam').style.display = 'block';
  $('btnStopCam').style.display = 'none';
}

function startVideoFileLoop() {
  const fv = $('fileVideo');
  liveLoopActive = true;
  async function step() {
    if (!liveLoopActive || currentMode !== 'video' || fv.paused || fv.ended) return;
    await pumpFrame(fv);
    if (liveLoopActive && currentMode === 'video' && !fv.paused && !fv.ended) setTimeout(step, 5);
  }
  step();
}

async function testSamplePhoto(fname) {
  markStreamReset(false);
  const conf = parseInt($('confSlider').value, 10) / 100.0;
  const fd = new FormData();
  fd.append('sample_name', fname);
  fd.append('conf_threshold', String(conf));
  const r = await fetch('/api/inspect_photo', { method: 'POST', body: fd });
  showRenderedPhoto(await r.json());
}

async function testUploadedPhoto(file) {
  markStreamReset(false);
  const conf = parseInt($('confSlider').value, 10) / 100.0;
  const fd = new FormData();
  fd.append('file', file);
  fd.append('conf_threshold', String(conf));
  const r = await fetch('/api/inspect_photo', { method: 'POST', body: fd });
  showRenderedPhoto(await r.json());
}

function showRenderedPhoto(data) {
  $('emptyPrompt').style.display = 'none';
  $('liveVideo').style.display = 'none';
  $('fileVideo').style.display = 'none';
  $('overlayCanvas').style.display = 'none';
  $('resultOverlay').style.display = 'none';
  const img = $('photoImg');
  img.src = data.annotated_image;
  img.style.display = 'block';
  latestSegments = data.detections || [];
  $('latencyBadge').textContent =
    `ML Latency: ${Math.round(data.latency_sec * 1000)} ms \u00b7 Masks: ${latestSegments.length}`;
  if (data.qc && data.qc.missing_count > 0) {
    setAlert(
      data.qc.defect_message ? 'warn' : 'info',
      `${data.source_name}: ${data.raw_answer} \u00b7 Not visible in single photo: ${data.qc.missing_items.join('; ')}`
    );
  } else {
    setAlert('ok', `${data.source_name}: ${data.raw_answer} \u00b7 All 4 stages visible (Nothing missing)`);
  }
}

function playTone(freq, dur) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.frequency.setValueAtTime(freq, ctx.currentTime);
    g.gain.setValueAtTime(0.11, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dur);
    osc.connect(g); g.connect(ctx.destination);
    osc.start(); osc.stop(ctx.currentTime + dur);
  } catch (e) {}
}

function playVictoryChime() {
  playTone(880, 0.12);
  setTimeout(() => playTone(1174.66, 0.14), 110);
  setTimeout(() => playTone(1318.51, 0.22), 230);
}

if (window.self !== window.top) {
  const dl = document.getElementById('directUrlLink');
  if (dl) {
    dl.href = window.location.href;
    dl.style.display = 'block';
  }
}

init();
</script>
</body>
</html>
"""


_PWA_ICON_CACHE: Dict[int, bytes] = {}


def _build_pwa_icon_png(size: int) -> bytes:
    """Render a clean pure-polygon PWA app icon (`size`x`size` PNG, zero rectangle primitives)."""
    if size in _PWA_ICON_CACHE:
        return _PWA_ICON_CACHE[size]
    img = Image.new("RGBA", (size, size), (8, 11, 18, 255))
    d = ImageDraw.Draw(img)
    s = float(size)
    # Outer emerald inspection ring
    pad = int(round(s * 0.08))
    d.ellipse([pad, pad, size - pad, size - pad], fill=(16, 24, 40, 255), outline=(16, 185, 129, 255), width=max(4, int(round(s * 0.045))))
    # Stylized smooth WIKA red housing silhouette polygon inside ring
    poly = [
        (s * 0.30, s * 0.25),
        (s * 0.62, s * 0.25),
        (s * 0.72, s * 0.36),
        (s * 0.72, s * 0.72),
        (s * 0.64, s * 0.78),
        (s * 0.32, s * 0.78),
        (s * 0.26, s * 0.70),
        (s * 0.26, s * 0.32),
    ]
    d.polygon(poly, fill=(239, 68, 68, 210), outline=(255, 255, 255, 245))
    # Stylized blue front plate polygon
    plate = [
        (s * 0.34, s * 0.44),
        (s * 0.64, s * 0.44),
        (s * 0.64, s * 0.67),
        (s * 0.34, s * 0.67),
    ]
    d.polygon(plate, fill=(59, 130, 246, 235), outline=(255, 255, 255, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    _PWA_ICON_CACHE[size] = data
    return data


@app.get("/icon-192.png")
def pwa_icon_192():
    return Response(content=_build_pwa_icon_png(192), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/icon-512.png")
def pwa_icon_512():
    return Response(content=_build_pwa_icon_png(512), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/manifest.webmanifest")
def pwa_manifest():
    manifest = {
        "name": "WIKA FSFD 4 · 40s 4-Stage Guided Segmentation QC",
        "short_name": "WIKA QC",
        "description": "Real-time 30-second 4-stage pure image segmentation quality inspection station.",
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "orientation": "any",
        "background_color": "#080b12",
        "theme_color": "#080b12",
        "icons": [
            {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }
    return Response(content=json.dumps(manifest, indent=2), media_type="application/manifest+json")


@app.get("/sw.js")
def pwa_service_worker():
    sw_code = """const CACHE_NAME = 'wika-qc-v3-shell-1';
const SHELL_ASSETS = ['/manifest.webmanifest', '/icon-192.png', '/icon-512.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.pathname.startsWith('/api/')) {
    return;
  }
  event.respondWith(
    fetch(event.request).catch(() => caches.match(event.request))
  );
});
"""
    return Response(content=sw_code, media_type="application/javascript", headers={"Service-Worker-Allowed": "/"})


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
