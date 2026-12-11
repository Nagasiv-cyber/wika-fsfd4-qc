r"""
detect_parts.py - WIKA FSFD 4 Pure Image-Segmentation CLI (YOLO11m-Seg v3/v2, pixel masks only - NO boxes).

Renders translucent polygon masks, glowing contours and centroid pill badges, reports the
4-stage guided QC view of each photo, and prints an explicit `=== FINAL KIT COMPLETENESS SUMMARY ===`
at the end stating which of the 4 required items were verified and WHAT IS MISSING (plus any defects):
  Stage 1 flow_detector | Stage 2 allen_key_in_cover (blocked by empty_cover_only / loose_allen_key)
  Stage 3 manual        | Stage 4 front_plate

Default weights: checkpoints/wika_yolo11m_seg_v3/best.pt (falls back gracefully to v2/best.pt)

Examples (inside WSL eagle-env):
  python detect_parts.py --input "/mnt/c/Users/Administrator/Downloads/photos/front plate.jpeg"
  python detect_parts.py --input "/mnt/c/Users/Administrator/Downloads/photos" --output-dir outputs/cli_run

Or from Windows PowerShell / CMD via detect_parts.bat:
  .\detect_parts.bat --input "C:\Users\Administrator\Downloads\photos\front plate.jpeg"

(Legacy: --engine vlm runs the old LocateAnything-3B box detector; it is NOT part of the segmentation station.)
"""
import argparse
import csv
import inspect
import json
import os
import re

from PIL import Image

from guided_flow import evaluate_photo, summarize_photo_kit

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SEG_V3_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v3", "best.pt")
SEG_V2_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg_v2", "best.pt")
SEG_V1_WEIGHTS = os.path.join(PROJECT_DIR, "checkpoints", "wika_yolo11m_seg", "best.pt")
DEFAULT_SEG_WEIGHTS = SEG_V3_WEIGHTS if os.path.isfile(SEG_V3_WEIGHTS) else SEG_V2_WEIGHTS
DEFAULT_ADAPTER_V2 = os.path.join(PROJECT_DIR, "checkpoints", "wika_fsfd_qlora_v2")
DEFAULT_ADAPTER = (
    DEFAULT_ADAPTER_V2
    if os.path.exists(os.path.join(DEFAULT_ADAPTER_V2, "llm_lora"))
    else os.path.join(PROJECT_DIR, "checkpoints", "wika_fsfd_qlora")
)


def normalize_wsl_path(p: str) -> str:
    """Automatically convert Windows C:\\... paths if passed from Windows into WSL."""
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m and os.name != "nt":
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return p


def resolve_seg_weights(user_path=None) -> str:
    if user_path:
        path = normalize_wsl_path(user_path)
    elif os.path.isfile(SEG_V3_WEIGHTS):
        path = SEG_V3_WEIGHTS
    elif os.path.isfile(SEG_V2_WEIGHTS):
        path = SEG_V2_WEIGHTS
    else:
        print(f"[warn] v3/v2 weights missing; falling back to v1 ({SEG_V1_WEIGHTS}).", flush=True)
        path = SEG_V1_WEIGHTS
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Segmentation weights not found: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="WIKA FSFD 4 pure image-segmentation inspector (4-stage guided QC view + missing-items summary)"
    )
    parser.add_argument("--input", required=True, help="Path to an image file or directory of images")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(PROJECT_DIR, "outputs", "cli_detections"),
        help="Directory to save segmented images, JSON and CSV results",
    )
    parser.add_argument("--weights", default=None, help="Segmentation weights (default: wika_yolo11m_seg_v3/best.pt, fallback v2)")
    parser.add_argument("--classes", nargs="+", default=None, help="Optional filter of segmentation classes")
    parser.add_argument("--conf", type=float, default=0.44, help="Mask confidence threshold (default 0.44)")
    parser.add_argument("--imgsz", type=int, default=832, help="Inference size (default 832, same as web station)")
    parser.add_argument("--device", default="cuda:0", help="Torch device (default cuda:0)")
    parser.add_argument(
        "--engine",
        choices=["seg", "vlm"],
        default="seg",
        help="'seg' = YOLO11m-Seg v2 pure masks (default). 'vlm' = legacy LocateAnything-3B box detector.",
    )
    # Legacy VLM-only options
    parser.add_argument("--profile", default="auto", help="(legacy vlm) checklist profile")
    parser.add_argument("--required", nargs="*", default=None, help="(legacy vlm) explicit required parts")
    parser.add_argument("--mode", choices=["hybrid", "fast", "slow"], default="hybrid", help="(legacy vlm) decoding mode")
    parser.add_argument("--zeroshot", action="store_true", help="(legacy vlm) base LocateAnything-3B, no adapter")
    parser.add_argument("--model-path", default="/home/adminstrator/models/LocateAnything-3B")
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER)
    args = parser.parse_args()

    inp = normalize_wsl_path(args.input)
    out_dir = normalize_wsl_path(args.output_dir)
    ann_dir = os.path.join(out_dir, "annotated")
    os.makedirs(ann_dir, exist_ok=True)

    if os.path.isdir(inp):
        image_paths = [
            os.path.join(inp, f)
            for f in sorted(os.listdir(inp))
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))
        ]
    elif os.path.isfile(inp):
        image_paths = [inp]
    else:
        raise FileNotFoundError(f"Input path not found: {inp}")

    if args.engine == "vlm":
        return run_legacy_vlm(args, image_paths, out_dir, ann_dir)

    from seg_runtime import WikaSegmentationEngine, render_segmentation

    weights = resolve_seg_weights(args.weights)
    print(f"Loading YOLO11m-Seg pure segmentation ({weights}) on {args.device}...", flush=True)
    engine = WikaSegmentationEngine(weights, device=args.device, imgsz=args.imgsz)
    supports_stabilize_kw = False
    try:
        supports_stabilize_kw = "stabilize" in inspect.signature(engine.detect).parameters
    except Exception:
        supports_stabilize_kw = False

    all_results, csv_rows = [], []
    for idx, ipath in enumerate(image_paths, 1):
        fname = os.path.basename(ipath)
        img = Image.open(ipath).convert("RGB")
        # Reset temporal stabilizer between unrelated photos so photo i never bleeds into photo i+1
        if hasattr(engine, "reset_stabilizer"):
            engine.reset_stabilizer()
        detect_kwargs = {"categories": args.classes, "conf_threshold": args.conf}
        if supports_stabilize_kw:
            detect_kwargs["stabilize"] = False
        res = engine.detect(img, **detect_kwargs)
        vis = render_segmentation(img, res["detections"])
        out_img_path = os.path.join(ann_dir, fname)
        vis.save(out_img_path, quality=92)

        qc = evaluate_photo(res["detections"])
        found = [
            f"{d['label']}({int(round(d['confidence'] * 100))}%, area={d['mask_area_pct']}%)"
            for d in res["detections"]
        ]
        stage_str = " | ".join(f"S{s['stage']}:{s['status']}" for s in qc["stages"])
        print(
            f"[{idx:02d}/{len(image_paths)}] {fname} | {res['latency_sec']}s | {qc['verdict']} | {stage_str}\n"
            f"   Masks ({len(found)}): {found if found else 'None'}",
            flush=True,
        )
        if qc["defect_message"]:
            print(f"   !! {qc['defect_message']}", flush=True)

        missing_photo_str = "NONE" if qc["missing_count"] == 0 else "; ".join(qc["missing_items"])
        for d in res["detections"]:
            csv_rows.append(
                {
                    "file": fname,
                    "verdict": qc["verdict"],
                    "label": d["label"],
                    "confidence": d["confidence"],
                    "mask_area_pct": d["mask_area_pct"],
                    "centroid_x": d["norm_centroid"][0],
                    "centroid_y": d["norm_centroid"][1],
                    "polygon_vertices": d["vertex_count"],
                    "missing_in_photo": missing_photo_str,
                }
            )
        if not res["detections"]:
            csv_rows.append(
                {
                    "file": fname,
                    "verdict": qc["verdict"],
                    "label": "NONE",
                    "confidence": "",
                    "mask_area_pct": "",
                    "centroid_x": "",
                    "centroid_y": "",
                    "polygon_vertices": "",
                    "missing_in_photo": missing_photo_str,
                }
            )
        all_results.append({"file": fname, "annotated_image": out_img_path, "qc": qc, **res})

    kit_summary = summarize_photo_kit(all_results)

    json_out = os.path.join(out_dir, "results.json")
    kit_json_out = os.path.join(out_dir, "kit_completeness_summary.json")
    csv_out = os.path.join(out_dir, "results.csv")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    with open(kit_json_out, "w", encoding="utf-8") as f:
        json.dump(kit_summary, f, indent=2)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "verdict",
                "label",
                "confidence",
                "mask_area_pct",
                "centroid_x",
                "centroid_y",
                "polygon_vertices",
                "missing_in_photo",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n=== FINAL KIT COMPLETENESS SUMMARY ===", flush=True)
    print(f"Photos inspected : {kit_summary['photos_inspected']}")
    if kit_summary["complete"]:
        print("Kit Verdict      : COMPLETE \u2014 ALL 4 STAGES VERIFIED (NOTHING MISSING)")
    else:
        print(
            f"Kit Verdict      : INCOMPLETE \u2014 MISSING ({kit_summary['missing_count']} OF 4): "
            + ", ".join(kit_summary["missing_short"])
        )
    for st in kit_summary["stages"]:
        if st["status"] == "VERIFIED":
            conf_pct = int(round((st["confidence"] or 0.0) * 100))
            print(f"  [VERIFIED] {st['stage']}. {st['title']} ({conf_pct}% in {st['source_file']})")
        else:
            print(f"  [MISSING]  {st['stage']}. {st['title']} \u2014 {st['reason']}")

    if kit_summary["complete"]:
        print("MISSING ITEMS    : NOTHING MISSING \u2014 ALL 4 ITEMS VERIFIED")
    else:
        print(
            f"MISSING ITEMS ({kit_summary['missing_count']} OF 4): "
            + "; ".join(kit_summary["missing_items"])
        )
    print(f'SPOKEN SUMMARY   : "{kit_summary["spoken_summary"]}"')
    if kit_summary["defect_warnings"]:
        print("DEFECT WARNINGS  :")
        for w_msg in kit_summary["defect_warnings"]:
            print(f"  !! {w_msg}")
    print("======================================", flush=True)

    print(f"\nSegmented images saved to: {ann_dir}")
    print(f"JSON report saved to     : {json_out}")
    print(f"Kit summary JSON saved to: {kit_json_out}")
    print(f"CSV report saved to      : {csv_out}")


def run_legacy_vlm(args, image_paths, out_dir, ann_dir):
    """Legacy LocateAnything-3B box path (kept for backwards compatibility only)."""
    from la_runtime import (
        INSPECTION_PROFILES, LocateAnything4BitEngine, PART_CLASSES, evaluate_checklist, render_detections,
    )

    adapter = None if args.zeroshot else normalize_wsl_path(args.adapter_dir)
    engine = LocateAnything4BitEngine(
        model_path=args.model_path, adapter_dir=adapter, in_token_limit=2048 if args.zeroshot else 1280
    )
    required = args.required if args.required is not None else INSPECTION_PROFILES.get(args.profile, {"required": []})["required"]
    rows = []
    for idx, ipath in enumerate(image_paths, 1):
        fname = os.path.basename(ipath)
        img = Image.open(ipath).convert("RGB")
        res = engine.detect(img, categories=args.classes or PART_CLASSES, use_zeroshot_aliases=args.zeroshot,
                            generation_mode=args.mode, temperature=0.0)
        render_detections(img, res["detections"]).save(os.path.join(ann_dir, fname), quality=92)
        qc = evaluate_checklist(res["detections"], required)
        print(f"[{idx:02d}/{len(image_paths)}] {fname} | {res['latency_sec']}s | {qc['status']}", flush=True)
        rows.append({"file": fname, "qc": qc, **res})
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nLegacy VLM results saved to: {out_dir}")


if __name__ == "__main__":
    main()
