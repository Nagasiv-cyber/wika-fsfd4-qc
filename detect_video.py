r"""
detect_video.py - Replay a recorded video through the 30-second 4-stage guided pure-segmentation QC flow.

Uses YOLO11m-Seg v3/v2 pixel masks only (translucent polygon masks + glowing contours + centroid pills, NO boxes).
Runs the same state machine as the web station (guided_flow.py), driven by VIDEO time:
  Stage 1 flow_detector (starts the 30.0s timer) -> Stage 2 allen_key_in_cover (empty cover / loose key BLOCK)
  -> Stage 3 manual -> Stage 4 front_plate -> APPROVED.
At the end of every check (Stage 4 completion, 30.0s timeout, or video end), explicitly reports what is
missing (with exact per-stage defect reasons), saves a 4-panel composite proof card (for both APPROVED
and REJECTED / TIMEOUT_REJECTED sets), logs to qc_guided_sets.csv, and prints `=== FINAL CHECK SUMMARY ===`.

Outputs (in --output-dir):
  <video>_annotated.mp4        full video with mask overlay + guided HUD banner
  <video>_timeline.csv         per-inference timeline (stage, warnings, labels, latency)
  guided_set_proofs/*.jpg      4-panel composite proof card per finished set (APPROVED or REJECTED)
  qc_guided_sets.csv           one row per set (status, elapsed, missing_count, missing_items, splits)

Usage from Windows PowerShell/CMD:
  .\detect_video.bat --input "C:\path\to\video.mp4"
"""
import argparse
import csv
import datetime
import inspect
import os
import re
import textwrap
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from guided_flow import (
    AUTO_ADVANCE_CLEAR_FRAMES,
    GuidedFlowTracker,
    MAX_WINDOW_SEC,
    STAGE_TITLES,
    best_by_label,
    filter_detections_for_stage,
)
from seg_runtime import WikaSegmentationEngine, render_segmentation

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SEG_V3 = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v3", "best.pt")
DEFAULT_SEG_V2 = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2", "best.pt")
DEFAULT_SEG_V1 = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg", "best.pt")
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def normalize_wsl_path(p: str) -> str:
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m and os.name != "nt":
        return f"/mnt/{m.group(1).lower()}/{m.group(2).replace(chr(92), '/')}"
    return p


def resolve_weights(user_path):
    if user_path:
        path = normalize_wsl_path(user_path)
    elif os.path.isfile(DEFAULT_SEG_V3):
        path = DEFAULT_SEG_V3
    elif os.path.isfile(DEFAULT_SEG_V2):
        path = DEFAULT_SEG_V2
    else:
        print(f"[warn] v3/v2 weights missing; falling back to v1 ({DEFAULT_SEG_V1}).", flush=True)
        path = DEFAULT_SEG_V1
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Segmentation weights not found: {path}")
    return path


def _font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def _poly_band(draw, x1, y1, x2, y2, fill):
    draw.polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], fill=fill)


def build_proof_card(set_id, verdict, thumbs, defect_thumbs, max_window=MAX_WINDOW_SEC):
    """Build 4-panel pure-segmentation composite proof card (zero rectangle primitives)."""
    tw, th, hh = 450, 290, 66
    canvas = Image.new("RGB", (tw * 2, hh + th * 2), (11, 16, 27))
    d = ImageDraw.Draw(canvas)

    status = verdict["status"]
    approved = verdict["approved"]
    elapsed = verdict["elapsed_sec"]
    missing_short = verdict["missing_short"]
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    _poly_band(d, 0, 0, tw * 2, hh, (15, 138, 92) if approved else (178, 30, 35))
    if approved:
        top_line = (
            f"{set_id} \u00b7 APPROVED \u2014 ALL 4 ITEMS VERIFIED (NOTHING MISSING) "
            f"({elapsed:.1f}s / {max_window:.1f}s)"
        )
        sub_line = f"Pure Contour Segmentation Audit Proof \u00b7 {now_str}"
    else:
        short_str = ", ".join(missing_short) if missing_short else "Unverified Items"
        top_line = (
            f"{set_id} \u00b7 REJECTED \u2014 MISSING: {short_str} "
            f"({elapsed:.1f}s / {max_window:.1f}s)"
        )
        tag = "30.0s TIMEOUT EXCEEDED" if status == "TIMEOUT_REJECTED" else f"MISSING {len(missing_short)} OF 4 REQUIRED ITEMS"
        sub_line = f"{tag} \u00b7 {now_str}"

    hf = _font(17 if len(top_line) <= 78 else 15)
    subf, sf, mf, rf = _font(12), _font(13), _font(17), _font(13)
    d.text((16, 11), top_line, fill=(255, 255, 255), font=hf)
    d.text((16, 40), sub_line, fill=(236, 253, 245) if approved else (254, 202, 202), font=subf)

    for i, st in enumerate(verdict["stages"]):
        ox, oy = (i % 2) * tw, hh + (i // 2) * th
        title = STAGE_TITLES[i]
        if st["status"] == "VERIFIED":
            _poly_band(d, ox + 4, oy + 4, ox + tw - 5, oy + th - 5, (16, 26, 39))
            _poly_band(d, ox + 4, oy + 4, ox + tw - 5, oy + 34, (14, 108, 74))
            d.text((ox + 12, oy + 10), f"VERIFIED \u00b7 {i + 1}/4 {title}", fill=(236, 253, 245), font=sf)
            note = ""
            if st["confidence"] is not None and st["split_sec"] is not None:
                note = f"{int(round(st['confidence'] * 100))}% \u00b7 {st['split_sec']:.1f}s"
            if note:
                nb = d.textbbox((0, 0), note, font=subf)
                d.text((ox + tw - (nb[2] - nb[0]) - 14, oy + 11), note, fill=(167, 243, 208), font=subf)
            if thumbs[i] is not None:
                t = thumbs[i].copy()
                t.thumbnail((tw - 18, th - 46), Image.Resampling.LANCZOS)
                canvas.paste(t, (ox + (tw - t.size[0]) // 2, oy + 37 + (th - 44 - t.size[1]) // 2))
            else:
                d.text((ox + 140, oy + 135), "VERIFIED", fill=(52, 211, 153), font=mf)
        else:
            _poly_band(d, ox + 4, oy + 4, ox + tw - 5, oy + th - 5, (46, 13, 20))
            _poly_band(d, ox + 4, oy + 4, ox + tw - 5, oy + 34, (153, 27, 27))
            d.text((ox + 12, oy + 10), f"MISSING: {i + 1}/4 {title.upper()}", fill=(255, 255, 255), font=sf)
            reason = st.get("reason") or "not shown"
            dthumb = defect_thumbs[i] if i < len(defect_thumbs) else None
            if dthumb is not None:
                t = dthumb.copy()
                t.thumbnail((tw - 20, th - 84), Image.Resampling.LANCZOS)
                canvas.paste(t, (ox + (tw - t.size[0]) // 2, oy + 38 + (th - 84 - t.size[1]) // 2))
                _poly_band(d, ox + 6, oy + th - 44, ox + tw - 7, oy + th - 7, (76, 15, 24))
                for li, line in enumerate(textwrap.wrap(f"Defect: {reason}", width=54)[:2]):
                    d.text((ox + 12, oy + th - 41 + li * 16), line, fill=(254, 202, 202), font=subf)
            else:
                _poly_band(d, ox + 18, oy + 58, ox + tw - 19, oy + th - 22, (64, 16, 25))
                badge = f"MISSING: {title.upper()}"
                bb = d.textbbox((0, 0), badge, font=mf)
                d.text((ox + max(24, (tw - (bb[2] - bb[0])) // 2), oy + 96), badge, fill=(248, 113, 113), font=mf)
                for li, line in enumerate(textwrap.wrap(f"Reason: {reason}", width=42)[:3]):
                    lb = d.textbbox((0, 0), line, font=rf)
                    d.text((ox + max(24, (tw - (lb[2] - lb[0])) // 2), oy + 136 + li * 22), line, fill=(254, 226, 226), font=rf)
    return canvas


def main():
    ap = argparse.ArgumentParser(description="30s 4-stage guided pure-segmentation QC on a recorded video")
    ap.add_argument("--input", required=True, help="Input video (.mp4, .mov, .avi, .mkv, .webm)")
    ap.add_argument("--output-dir", default=os.path.join(PROJECT_DIR, "outputs", "video_detections"))
    ap.add_argument("--weights", default=None, help="Default: checkpoints/wika_yolo11m_seg_v3/best.pt (fallback v2)")
    ap.add_argument("--sample-every", type=float, default=0.1, help="Run the model every N video seconds (default 0.1)")
    ap.add_argument("--conf", type=float, default=0.44)
    ap.add_argument("--imgsz", type=int, default=832)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-window", type=float, default=MAX_WINDOW_SEC, help="Max seconds per set (default 30.0)")
    ap.add_argument("--start-set", type=int, default=1, help="First set number (SET-001)")
    ap.add_argument(
        "--all-masks",
        action="store_true",
        help="Render all classes on video frames instead of Guided Focus Filter (active stage + stage defects)",
    )
    args = ap.parse_args()

    in_video = normalize_wsl_path(args.input)
    out_dir = normalize_wsl_path(args.output_dir)
    proof_dir = os.path.join(out_dir, "guided_set_proofs")
    os.makedirs(proof_dir, exist_ok=True)
    if not os.path.isfile(in_video):
        raise FileNotFoundError(f"Video file not found: {in_video}")

    cap = cv2.VideoCapture(in_video)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {in_video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(fps * max(0.04, args.sample_every))))

    base = os.path.splitext(os.path.basename(in_video))[0]
    out_mp4 = os.path.join(out_dir, f"{base}_annotated.mp4")
    timeline_csv = os.path.join(out_dir, f"{base}_timeline.csv")
    sets_csv = os.path.join(out_dir, "qc_guided_sets.csv")

    weights = resolve_weights(args.weights)
    print(f"Loading YOLO11m-Seg ({weights}) | Video {width}x{height} @ {fps:.1f} FPS "
          f"({total} frames, stride={stride})...", flush=True)
    engine = WikaSegmentationEngine(weights, device=args.device, imgsz=args.imgsz)
    if hasattr(engine, "reset_stabilizer"):
        engine.reset_stabilizer()
    supports_stabilize_kw = False
    try:
        supports_stabilize_kw = "stabilize" in inspect.signature(engine.detect).parameters
    except Exception:
        supports_stabilize_kw = False

    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    tracker = GuidedFlowTracker(max_window=args.max_window)
    set_num = args.start_set
    thumbs = [None] * 4
    defect_thumbs = [None] * 4
    defect_thumb_scores = [0.0] * 4
    timeline, set_rows, finished_verdicts = [], [], []
    last_dets, last_warn, last_lat = [], "", 0.0
    banner_note = ""
    frame_idx, t0 = 0, time.time()

    def finish_set(verdict):
        nonlocal set_num, thumbs, defect_thumbs, defect_thumb_scores, banner_note
        sid = f"SET-{set_num:03d}"
        status = verdict["status"]
        elapsed = verdict["elapsed_sec"]
        proof = f"{sid}_{status}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jpg"
        card = build_proof_card(sid, verdict, thumbs, defect_thumbs, max_window=args.max_window)
        card.save(os.path.join(proof_dir, proof), quality=92)

        missing_str = "NONE" if verdict["approved"] else "; ".join(verdict["missing_diagnostics"])
        row = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "set_id": sid,
            "status": status,
            "elapsed_sec": round(elapsed, 2),
            "max_window_sec": args.max_window,
            "missing_count": verdict["missing_count"],
            "missing_items": missing_str,
            "final_summary": verdict["final_summary"],
            "spoken_text": verdict["spoken_text"],
            "proof_file": proof,
        }
        for i in range(4):
            row[f"stage{i + 1}_status"] = verdict["stages"][i]["status"]
            row[f"stage{i + 1}_split_sec"] = "" if tracker.splits[i] is None else tracker.splits[i]
            row[f"stage{i + 1}_mask_conf"] = "" if tracker.confs[i] is None else round(tracker.confs[i], 3)
        set_rows.append(row)
        finished_verdicts.append((sid, verdict, proof))

        if verdict["approved"]:
            print(
                f"  => {sid} APPROVED in {elapsed:.1f}s | NOTHING MISSING — ALL 4 ITEMS VERIFIED | proof={proof}",
                flush=True,
            )
            banner_note = f"{sid} APPROVED ({elapsed:.1f}s) - NOTHING MISSING"
        else:
            print(
                f"  => {sid} {status} in {elapsed:.1f}s | MISSING ({verdict['missing_count']} OF 4): "
                f"{missing_str} | proof={proof}",
                flush=True,
            )
            banner_note = f"{sid} {status} - MISSING: {', '.join(verdict['missing_short'])}"

        set_num += 1
        thumbs = [None] * 4
        defect_thumbs = [None] * 4
        defect_thumb_scores = [0.0] * 4
        tracker.reset(require_clear_frames=AUTO_ADVANCE_CLEAR_FRAMES)
        if hasattr(engine, "reset_stabilizer"):
            engine.reset_stabilizer()

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        ts = frame_idx / fps
        rgb_pil = None
        if frame_idx % stride == 0:
            rgb_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            detect_kwargs = {"conf_threshold": args.conf}
            if supports_stabilize_kw:
                detect_kwargs["stabilize"] = True
            res = engine.detect(rgb_pil, **detect_kwargs)
            last_dets, last_lat = res["detections"], res["latency_sec"]
            ev = tracker.update(ts, last_dets)
            last_warn = ev["warning"][1] if ev["warning"] else ""

            # Capture defect frame snapshots for missing-stage proof panels
            by = best_by_label(last_dets)
            if tracker.stage_statuses[1] != "VERIFIED" and tracker.defect_segments[1] is not None:
                if tracker.defect_confs[1] >= defect_thumb_scores[1] and (
                    "empty_cover_only" in by or "loose_allen_key" in by
                ):
                    dseg = by.get(tracker.defect_codes[1]) or tracker.defect_segments[1]
                    dsnap = render_segmentation(rgb_pil, [dseg])
                    dsnap.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    defect_thumbs[1] = dsnap
                    defect_thumb_scores[1] = tracker.defect_confs[1]
            if tracker.stage == 4 and tracker.stage_statuses[3] != "VERIFIED" and "flow_detector" in by and "front_plate" not in by:
                fd_seg = by["flow_detector"]
                if fd_seg["confidence"] >= defect_thumb_scores[3]:
                    dsnap = render_segmentation(rgb_pil, [fd_seg])
                    dsnap.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    defect_thumbs[3] = dsnap
                    defect_thumb_scores[3] = fd_seg["confidence"]

            if ev["locked"] is not None:
                idx = ev["locked"]
                seg = tracker.segments[idx]
                rel = [seg] + ([d for d in last_dets if d["label"] == "flow_detector"] if idx == 3 else [])
                snap = render_segmentation(rgb_pil, rel)
                snap.thumbnail((640, 640), Image.Resampling.LANCZOS)
                thumbs[idx] = snap
                print(f"  t={ts:6.2f}s Stage {idx + 1}/4 {STAGE_TITLES[idx]} LOCKED "
                      f"(conf {seg['confidence']:.2f}, split {tracker.splits[idx]:.1f}s)", flush=True)
            timeline.append({
                "time_sec": round(ts, 2), "frame": frame_idx, "set_id": f"SET-{set_num:03d}",
                "stage": tracker.stage, "warning": last_warn,
                "labels": ";".join(d["label"] for d in last_dets), "latency_sec": last_lat,
            })
            if ev["approved"] or ev["timeout"] or ev["rejected"]:
                finish_set(ev["verdict"])

        pil = rgb_pil or Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        active_stage = min(max(tracker.stage, 1), 4)
        vis_dets = filter_detections_for_stage(active_stage, last_dets, focus_enabled=not args.all_masks)
        out = cv2.cvtColor(np.array(render_segmentation(pil, vis_dets)), cv2.COLOR_RGB2BGR)
        if tracker.timer_start is not None and tracker.stage in (1, 2, 3, 4):
            el = ts - tracker.timer_start
            hud = f"SET-{set_num:03d} STAGE {active_stage}/4 {STAGE_TITLES[active_stage - 1]} | {el:.1f}s / {args.max_window:.1f}s"
            col = (40, 50, 210) if args.max_window - el <= 8.0 else (16, 160, 100)
        else:
            hud = f"SET-{set_num:03d} STAGE {active_stage}/4 {STAGE_TITLES[active_stage - 1]} | waiting"
            col = (60, 110, 200)
        if last_warn:
            hud += f" | {last_warn}"
            col = (30, 90, 230)
        if banner_note and not last_warn and tracker.stage == 1 and tracker.timer_start is None:
            hud = f"{banner_note} | " + hud
        bar = np.array([[0, 0], [width, 0], [width, 42], [0, 42]], dtype=np.int32)
        cv2.fillPoly(out, [bar], col)
        cv2.putText(out, hud.encode("ascii", "replace").decode(), (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.45, width / 1700.0), (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(out)
        frame_idx += 1

    cap.release()
    writer.release()

    end_ts = frame_idx / fps if fps > 0 else 0.0
    if tracker.stage in (1, 2, 3, 4) and (tracker.timer_start is not None or tracker.has_activity or not set_rows):
        verdict = tracker.finalize(t=end_ts, timed_out=False)
        print("  (video ended with incomplete set; finalizing missing-items verdict)", flush=True)
        finish_set(verdict)

    if timeline:
        with open(timeline_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(timeline[0].keys()))
            w.writeheader()
            w.writerows(timeline)
    if set_rows:
        with open(sets_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(set_rows[0].keys()))
            w.writeheader()
            w.writerows(set_rows)

    print("\n=== FINAL CHECK SUMMARY ===", flush=True)
    for sid, v, proof in finished_verdicts:
        print(f"{sid} \u00b7 {v['status']} ({v['elapsed_sec']:.1f}s / {args.max_window:.1f}s) \u00b7 proof={proof}")
        for st in v["stages"]:
            if st["status"] == "VERIFIED":
                conf_pct = int(round((st["confidence"] or 0.0) * 100))
                sp = st["split_sec"] or 0.0
                print(f"  [VERIFIED] {st['stage']}/4 {st['title']} ({conf_pct}% \u00b7 {sp:.1f}s)")
            else:
                print(f"  [MISSING]  {st['stage']}/4 {st['title']} \u2014 {st['reason']}")
        if v["approved"]:
            print("  MISSING ITEMS      : NOTHING MISSING \u2014 ALL 4 ITEMS VERIFIED")
        else:
            print(
                f"  MISSING ITEMS ({v['missing_count']} OF 4): "
                + "; ".join(v["missing_diagnostics"])
            )
        print(f'  SPOKEN ANNOUNCEMENT: "{v["spoken_text"]}"')
    print("===========================", flush=True)

    approved = sum(1 for r in set_rows if r["status"] == "APPROVED")
    rejected = len(set_rows) - approved
    print(f"\nCompleted in {time.time() - t0:.1f}s | sets={len(set_rows)} approved={approved} rejected={rejected}")
    print(f"Annotated MP4 saved to : {out_mp4}")
    print(f"Timeline CSV saved to  : {timeline_csv}")
    print(f"Guided sets CSV        : {sets_csv}")
    print(f"4-panel proof cards in : {proof_dir}")


if __name__ == "__main__":
    main()
