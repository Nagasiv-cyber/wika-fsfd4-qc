"""
evaluate_models.py - Evaluates and compares Zero-Shot LocateAnything-3B vs QLoRA Fine-Tuned
LocateAnything-3B across all 45 photos (with separate train & held-out val metrics),
exports annotated images, JSON & CSV reports, and side-by-side comparison panels.
"""
import csv
import json
import os
import sys
from typing import Dict, List, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)

from la_runtime import LocateAnything4BitEngine, PART_CLASSES, render_detections

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
GT_JSON = os.path.join(PROJECT_DIR, "data", "verified_annotations.json")
ADAPTER_DIR = os.path.join(PROJECT_DIR, "checkpoints", "wika_fsfd_qlora")
OUT_ROOT = os.path.join(PROJECT_DIR, "outputs")


def box_iou(b1: List[float], b2: List[float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def match_predictions(
    preds: List[Dict], gts: List[Dict], iou_thresh: float = 0.5
) -> Dict[str, Dict[str, float]]:
    stats = {c: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for c in PART_CLASSES}
    for cls in PART_CLASSES:
        p_boxes = [p["norm_box"] for p in preds if p["label"] == cls]
        g_boxes = [g["norm_box"] for g in gts if g["label"] == cls]
        matched_g = set()
        for pb in p_boxes:
            best_iou = 0.0
            best_gi = -1
            for gi, gb in enumerate(g_boxes):
                if gi in matched_g:
                    continue
                iou = box_iou(pb, gb)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= iou_thresh and best_gi >= 0:
                stats[cls]["tp"] += 1
                stats[cls]["ious"].append(best_iou)
                matched_g.add(best_gi)
            else:
                stats[cls]["fp"] += 1
        stats[cls]["fn"] += len(g_boxes) - len(matched_g)
    return stats


def summarize_metrics(records: List[Dict], pred_key: str) -> Dict:
    agg = {c: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for c in PART_CLASSES}
    for rec in records:
        st = match_predictions(rec[pred_key]["detections"], rec["gt_annotations"], iou_thresh=0.5)
        for c in PART_CLASSES:
            agg[c]["tp"] += st[c]["tp"]
            agg[c]["fp"] += st[c]["fp"]
            agg[c]["fn"] += st[c]["fn"]
            agg[c]["ious"].extend(st[c]["ious"])

    per_class = {}
    tot_tp = tot_fp = tot_fn = 0
    all_ious = []
    for c in PART_CLASSES:
        tp, fp, fn = agg[c]["tp"], agg[c]["fp"], agg[c]["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        all_ious.extend(agg[c]["ious"])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
        miou = sum(agg[c]["ious"]) / len(agg[c]["ious"]) if agg[c]["ious"] else 0.0
        per_class[c] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec * 100, 1),
            "recall": round(rec_v * 100, 1),
            "f1": round(f1 * 100, 1),
            "mean_iou": round(miou * 100, 1),
        }

    p_all = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    r_all = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    f1_all = (2 * p_all * r_all / (p_all + r_all)) if (p_all + r_all) > 0 else 0.0
    miou_all = sum(all_ious) / len(all_ious) if all_ious else 0.0

    return {
        "overall": {
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(p_all * 100, 1),
            "recall": round(r_all * 100, 1),
            "f1": round(f1_all * 100, 1),
            "mean_iou": round(miou_all * 100, 1),
        },
        "per_class": per_class,
    }


def make_comparison_panel(
    orig: Image.Image,
    zs_dets: List[Dict],
    ft_dets: List[Dict],
    gt_dets: List[Dict],
    fname: str,
    split: str,
) -> Image.Image:
    zs_im = render_detections(orig, zs_dets)
    ft_im = render_detections(orig, ft_dets)
    gt_im = render_detections(orig, gt_dets)

    panel_w, panel_h = 420, 540
    for im in (zs_im, ft_im, gt_im):
        im.thumbnail((panel_w - 16, panel_h - 16), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (panel_w * 3, panel_h + 44), (20, 22, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()

    titles = [
        f"Zero-Shot Pretrained ({len(zs_dets)} boxes)",
        f"QLoRA Fine-Tuned ({len(ft_dets)} boxes)",
        f"Ground Truth [{split.upper()}] ({len(gt_dets)} boxes)",
    ]
    colors = [(250, 204, 21), (52, 211, 153), (96, 165, 250)]

    for i, (im, title, col) in enumerate(zip((zs_im, ft_im, gt_im), titles, colors)):
        ox = i * panel_w
        draw.rectangle([ox, 0, ox + panel_w - 2, 38], fill=(36, 40, 52))
        draw.text((ox + 10, 10), title, fill=col, font=font)
        px = ox + (panel_w - im.size[0]) // 2
        py = 42 + (panel_h - im.size[1]) // 2
        canvas.paste(im, (px, py))

    return canvas


def main():
    with open(GT_JSON, "r", encoding="utf-8") as f:
        gt_items = json.load(f)

    zs_json_path = os.path.join(OUT_ROOT, "zeroshot", "zeroshot_results.json")
    zs_by_file = {}
    if os.path.exists(zs_json_path):
        with open(zs_json_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                zs_by_file[r["file"]] = r

    ft_ann_dir = os.path.join(OUT_ROOT, "finetuned", "annotated")
    comp_dir = os.path.join(OUT_ROOT, "comparison_panels")
    os.makedirs(ft_ann_dir, exist_ok=True)
    os.makedirs(comp_dir, exist_ok=True)

    print("Loading Fine-Tuned QLoRA LocateAnything-3B engine...", flush=True)
    engine = LocateAnything4BitEngine(
        model_path="/home/adminstrator/models/LocateAnything-3B",
        adapter_dir=ADAPTER_DIR,
        in_token_limit=1536,
    )

    records = []
    csv_rows = []

    for idx, item in enumerate(gt_items, 1):
        fname = item["file"]
        fpath = os.path.join(PHOTOS_DIR, fname)
        img = Image.open(fpath).convert("RGB")

        ft_res = engine.detect(
            img,
            categories=PART_CLASSES,
            use_zeroshot_aliases=False,
            generation_mode="hybrid",
            temperature=0.0,
        )

        # Save fine-tuned annotated image
        ft_vis = render_detections(img, ft_res["detections"])
        ft_vis.save(os.path.join(ft_ann_dir, fname), quality=92)

        zs_entry = zs_by_file.get(fname, {})
        zs_desc = zs_entry.get("zeroshot_descriptive", {"detections": [], "raw_answer": ""})
        zs_direct = zs_entry.get("zeroshot_direct", {"detections": [], "raw_answer": ""})

        # Save side-by-side comparison panel for validation images + key showcase images
        if item["split"] == "val" or idx in (1, 7, 11, 20, 41, 43, 45):
            panel = make_comparison_panel(
                img,
                zs_desc["detections"],
                ft_res["detections"],
                item["annotations"],
                fname,
                item["split"],
            )
            panel.save(os.path.join(comp_dir, fname), quality=92)

        ft_summary = [f"{d['label']}:{d['norm_box']}" for d in ft_res["detections"]]
        gt_summary = [f"{d['label']}:{d['norm_box']}" for d in item["annotations"]]
        print(
            f"[{idx:02d}/{len(gt_items)}] [{item['split'].upper()}] {fname} ({ft_res['latency_sec']}s)\n"
            f"   FT: {ft_summary}\n"
            f"   GT: {gt_summary}",
            flush=True,
        )

        for d in ft_res["detections"]:
            csv_rows.append(
                {
                    "file": fname,
                    "split": item["split"],
                    "label": d["label"],
                    "norm_x1": d["norm_box"][0],
                    "norm_y1": d["norm_box"][1],
                    "norm_x2": d["norm_box"][2],
                    "norm_y2": d["norm_box"][3],
                    "pixel_x1": d["pixel_box"][0],
                    "pixel_y1": d["pixel_box"][1],
                    "pixel_x2": d["pixel_box"][2],
                    "pixel_y2": d["pixel_box"][3],
                }
            )
        if not ft_res["detections"]:
            csv_rows.append(
                {
                    "file": fname,
                    "split": item["split"],
                    "label": "NONE",
                    "norm_x1": "",
                    "norm_y1": "",
                    "norm_x2": "",
                    "norm_y2": "",
                    "pixel_x1": "",
                    "pixel_y1": "",
                    "pixel_x2": "",
                    "pixel_y2": "",
                }
            )

        records.append(
            {
                "file": fname,
                "split": item["split"],
                "width": item["width"],
                "height": item["height"],
                "gt_annotations": item["annotations"],
                "zeroshot_descriptive": zs_desc,
                "zeroshot_direct": zs_direct,
                "finetuned": ft_res,
            }
        )

    val_records = [r for r in records if r["split"] == "val"]

    summary = {
        "all_45_photos": {
            "zeroshot_direct": summarize_metrics(records, "zeroshot_direct"),
            "zeroshot_descriptive": summarize_metrics(records, "zeroshot_descriptive"),
            "finetuned_qlora": summarize_metrics(records, "finetuned"),
        },
        "held_out_val_9_photos": {
            "zeroshot_direct": summarize_metrics(val_records, "zeroshot_direct"),
            "zeroshot_descriptive": summarize_metrics(val_records, "zeroshot_descriptive"),
            "finetuned_qlora": summarize_metrics(val_records, "finetuned"),
        },
    }

    report_json = os.path.join(OUT_ROOT, "detections_report.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump({"metrics_summary": summary, "photos": records}, f, indent=2)

    report_csv = os.path.join(OUT_ROOT, "detections_report.csv")
    with open(report_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "split",
                "label",
                "norm_x1",
                "norm_y1",
                "norm_x2",
                "norm_y2",
                "pixel_x1",
                "pixel_y1",
                "pixel_x2",
                "pixel_y2",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n================ EVALUATION SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print(f"Saved JSON report: {report_json}")
    print(f"Saved CSV report : {report_csv}")


if __name__ == "__main__":
    main()
