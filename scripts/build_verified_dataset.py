"""
build_verified_dataset.py - Builds the 45-image ground-truth dataset for WIKA FSFD 4 Flow Switch
component inspection across 6 classes:
  flow_detector_box, rating_plate, allen_key, cover_pouch, cable_tie_tag, manual

Outputs:
1. data/verified_annotations.json (structured annotations + stratified train/val split)
2. data/locateanything_train.jsonl, data/locateanything_val.jsonl, data/locateanything_all.jsonl
   (official NVIDIA LocateAnything ShareGPT JSONL format)
3. data/lam_recipe.json (official NVIDIA LocateAnything recipe JSON)
4. data/gt_verify_sheets/gt_sheet_1..5.jpg (visual verification contact sheets)
"""
import json
import math
import os
import sys
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)

from la_runtime import PART_CLASSES, render_detections

PHOTOS_DIR = "/mnt/c/Users/Administrator/Downloads/photos"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
GT_SHEETS_DIR = os.path.join(DATA_DIR, "gt_verify_sheets")
os.makedirs(GT_SHEETS_DIR, exist_ok=True)

RAW_GT = [
    # #00 .. #08
    {
        "file": "Backside full product view.jpeg",
        "split": "val",
        "annotations": [
            {"label": "manual", "norm_box": [220, 165, 495, 455]},
            {"label": "flow_detector_box", "norm_box": [285, 555, 815, 1000]},
        ],
    },
    {
        "file": "Box top view of the fire sprinkler without plate.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [85, 210, 990, 750]},
        ],
    },
    {
        "file": "Font manual.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [150, 88, 885, 792]},
        ],
    },
    {
        "file": "Manual Backside.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [200, 82, 815, 638]},
        ],
    },
    {
        "file": "Manual Front.jpeg",
        "split": "val",
        "annotations": [
            {"label": "manual", "norm_box": [288, 342, 680, 702]},
        ],
    },
    {
        "file": "Manual.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [35, 28, 950, 855]},
        ],
    },
    {
        "file": "allen key in cover (2).jpeg",
        "split": "train",
        "annotations": [
            {"label": "cable_tie_tag", "norm_box": [485, 42, 532, 488]},
            {"label": "cover_pouch", "norm_box": [212, 355, 825, 862]},
            {"label": "allen_key", "norm_box": [205, 685, 818, 822]},
        ],
    },
    {
        "file": "allen key in cover (3).jpeg",
        "split": "val",
        "annotations": [
            {"label": "cable_tie_tag", "norm_box": [425, 12, 545, 438]},
            {"label": "cover_pouch", "norm_box": [180, 315, 845, 858]},
            {"label": "allen_key", "norm_box": [265, 385, 828, 765]},
        ],
    },
    {
        "file": "allen key in cover (4).jpeg",
        "split": "train",
        "annotations": [
            {"label": "cable_tie_tag", "norm_box": [505, 112, 542, 548]},
            {"label": "cover_pouch", "norm_box": [168, 385, 868, 922]},
            {"label": "allen_key", "norm_box": [188, 638, 852, 855]},
        ],
    },
    # #09 .. #17
    {
        "file": "allen key in cover without tag (2).jpeg",
        "split": "val",
        "annotations": [
            {"label": "cover_pouch", "norm_box": [170, 95, 860, 595]},
            {"label": "allen_key", "norm_box": [182, 338, 850, 578]},
        ],
    },
    {
        "file": "allen key in cover without tag.jpeg",
        "split": "train",
        "annotations": [
            {"label": "cover_pouch", "norm_box": [168, 92, 835, 595]},
            {"label": "allen_key", "norm_box": [168, 378, 822, 542]},
        ],
    },
    {
        "file": "allen key in cover.jpeg",
        "split": "train",
        "annotations": [
            {"label": "cable_tie_tag", "norm_box": [418, 30, 495, 482]},
            {"label": "cover_pouch", "norm_box": [118, 332, 805, 825]},
            {"label": "allen_key", "norm_box": [155, 402, 750, 715]},
        ],
    },
    {
        "file": "back facing full product.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [220, 45, 398, 280]},
            {"label": "flow_detector_box", "norm_box": [305, 390, 702, 730]},
        ],
    },
    {
        "file": "back left side of the full product.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [85, 40, 370, 310]},
            {"label": "flow_detector_box", "norm_box": [225, 490, 935, 895]},
        ],
    },
    {
        "file": "box top left side without plate.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [58, 0, 1000, 678]},
        ],
    },
    {
        "file": "box top veiw without plate.jpeg",
        "split": "val",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [205, 65, 815, 835]},
        ],
    },
    {
        "file": "box with plate far view.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [320, 315, 655, 650]},
            {"label": "rating_plate", "norm_box": [412, 488, 612, 610]},
        ],
    },
    {
        "file": "box with plate front view.jpeg",
        "split": "val",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [155, 20, 750, 642]},
            {"label": "rating_plate", "norm_box": [245, 425, 675, 590]},
        ],
    },
    # #18 .. #26
    {
        "file": "box with plate near view.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [32, 0, 888, 682]},
            {"label": "rating_plate", "norm_box": [118, 368, 795, 595]},
        ],
    },
    {
        "file": "box without plate.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [82, 42, 965, 932]},
        ],
    },
    {
        "file": "flow detector with plate inside cover.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [0, 0, 685, 632]},
            {"label": "rating_plate", "norm_box": [45, 198, 618, 495]},
        ],
    },
    {
        "file": "flow detector with platee.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [25, 0, 1000, 785]},
            {"label": "rating_plate", "norm_box": [302, 232, 1000, 582]},
        ],
    },
    {
        "file": "flowdetector with plate far.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [148, 128, 678, 558]},
            {"label": "rating_plate", "norm_box": [298, 290, 620, 482]},
        ],
    },
    {
        "file": "flowdetector with plate farby.jpeg",
        "split": "val",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [308, 322, 660, 658]},
            {"label": "rating_plate", "norm_box": [488, 488, 648, 608]},
        ],
    },
    {
        "file": "flowdetector with plate lifted.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [18, 178, 868, 808]},
            {"label": "rating_plate", "norm_box": [295, 650, 770, 800]},
        ],
    },
    {
        "file": "flowdetector with plate partial.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [285, 0, 885, 558]},
            {"label": "rating_plate", "norm_box": [332, 0, 648, 342]},
        ],
    },
    {
        "file": "flowdetector with plate side right.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [0, 2, 815, 658]},
            {"label": "rating_plate", "norm_box": [5, 185, 665, 575]},
        ],
    },
    # #27 .. #35
    {
        "file": "flowdetector with plate stright.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [75, 0, 922, 522]},
            {"label": "rating_plate", "norm_box": [160, 128, 855, 438]},
        ],
    },
    {
        "file": "flowdetector with plate top (2).jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [145, 50, 1000, 765]},
            {"label": "rating_plate", "norm_box": [365, 190, 912, 432]},
        ],
    },
    {
        "file": "flowdetector with plate top close by.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [0, 0, 1000, 975]},
            {"label": "rating_plate", "norm_box": [145, 138, 1000, 528]},
        ],
    },
    {
        "file": "flowdetector with plate top left.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [205, 135, 760, 702]},
            {"label": "rating_plate", "norm_box": [582, 452, 745, 650]},
        ],
    },
    {
        "file": "flowdetector with plate top near.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [0, 0, 750, 608]},
            {"label": "rating_plate", "norm_box": [88, 52, 642, 422]},
        ],
    },
    {
        "file": "flowdetector with plate top nearby.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [0, 0, 1000, 1000]},
            {"label": "rating_plate", "norm_box": [155, 212, 945, 682]},
        ],
    },
    {
        "file": "flowdetector with plate top.jpeg",
        "split": "train",
        "annotations": [
            {"label": "flow_detector_box", "norm_box": [218, 185, 658, 602]},
            {"label": "rating_plate", "norm_box": [368, 398, 642, 562]},
        ],
    },
    {
        "file": "left facing full product.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [372, 138, 838, 468]},
            {"label": "cable_tie_tag", "norm_box": [455, 222, 522, 288]},
            {"label": "cover_pouch", "norm_box": [278, 192, 685, 488]},
            {"label": "flow_detector_box", "norm_box": [98, 600, 882, 1000]},
        ],
    },
    {
        "file": "manual far view.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [355, 348, 655, 618]},
        ],
    },
    # #36 .. #44
    {
        "file": "only allen key (2).jpeg",
        "split": "val",
        "annotations": [
            {"label": "allen_key", "norm_box": [222, 368, 812, 472]},
        ],
    },
    {
        "file": "only allen key.jpeg",
        "split": "train",
        "annotations": [
            {"label": "allen_key", "norm_box": [208, 365, 775, 495]},
        ],
    },
    {
        "file": "only cover (2).jpeg",
        "split": "train",
        "annotations": [
            {"label": "cover_pouch", "norm_box": [212, 135, 835, 585]},
        ],
    },
    {
        "file": "only cover.jpeg",
        "split": "train",
        "annotations": [
            {"label": "cover_pouch", "norm_box": [168, 170, 808, 642]},
        ],
    },
    {
        "file": "only tag.jpeg",
        "split": "train",
        "annotations": [
            {"label": "cable_tie_tag", "norm_box": [248, 282, 778, 445]},
        ],
    },
    {
        "file": "right facing full product.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [278, 158, 632, 265]},
            {"label": "cable_tie_tag", "norm_box": [465, 245, 508, 315]},
            {"label": "cover_pouch", "norm_box": [272, 238, 662, 502]},
            {"label": "flow_detector_box", "norm_box": [142, 598, 765, 1000]},
        ],
    },
    {
        "file": "straight facing full product (2).jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [198, 8, 960, 315]},
            {"label": "cable_tie_tag", "norm_box": [502, 148, 535, 248]},
            {"label": "cover_pouch", "norm_box": [145, 112, 872, 455]},
            {"label": "allen_key", "norm_box": [188, 342, 838, 452]},
            {"label": "flow_detector_box", "norm_box": [170, 545, 725, 905]},
        ],
    },
    {
        "file": "straight facing full product.jpeg",
        "split": "val",
        "annotations": [
            {"label": "manual", "norm_box": [362, 220, 818, 455]},
            {"label": "cable_tie_tag", "norm_box": [538, 285, 562, 342]},
            {"label": "cover_pouch", "norm_box": [328, 268, 768, 502]},
            {"label": "flow_detector_box", "norm_box": [288, 590, 708, 1000]},
        ],
    },
    {
        "file": "top angle of full product.jpeg",
        "split": "train",
        "annotations": [
            {"label": "manual", "norm_box": [338, 170, 862, 370]},
            {"label": "cable_tie_tag", "norm_box": [545, 268, 570, 342]},
            {"label": "cover_pouch", "norm_box": [295, 250, 805, 480]},
            {"label": "allen_key", "norm_box": [325, 400, 788, 475]},
            {"label": "flow_detector_box", "norm_box": [310, 542, 708, 792]},
        ],
    },
]


def to_sharegpt_row(item: dict) -> dict:
    cats_str = "</c>".join(PART_CLASSES)
    human_msg = f"Locate all the instances that matches the following description: {cats_str}."
    grouped = {c: [] for c in PART_CLASSES}
    for ann in item["annotations"]:
        grouped[ann["label"]].append(ann["norm_box"])
    parts = []
    for c in PART_CLASSES:
        if grouped[c]:
            parts.append(f"<ref>{c}</ref>")
            for x1, y1, x2, y2 in sorted(grouped[c], key=lambda b: (b[1], b[0])):
                parts.append(f"<box><{x1}><{y1}><{x2}><{y2}></box>")
    gpt_msg = "".join(parts) if parts else "<box>none</box>"
    return {
        "conversations": [
            {"from": "human", "value": human_msg},
            {"from": "gpt", "value": gpt_msg},
        ],
        "image": item["file"],
    }


def main():
    actual_files = sorted(
        f for f in os.listdir(PHOTOS_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    gt_files = sorted(item["file"] for item in RAW_GT)
    assert actual_files == gt_files, f"Mismatch: missing={set(actual_files)-set(gt_files)}"

    # Enrich with pixel dimensions & pixel boxes
    enriched = []
    class_counts = {c: 0 for c in PART_CLASSES}
    for item in RAW_GT:
        fpath = os.path.join(PHOTOS_DIR, item["file"])
        with Image.open(fpath) as im:
            w, h = im.size
        anns = []
        for a in item["annotations"]:
            lbl = a["label"]
            assert lbl in PART_CLASSES, f"Unknown class {lbl}"
            nx1, ny1, nx2, ny2 = a["norm_box"]
            assert 0 <= nx1 < nx2 <= 1000 and 0 <= ny1 < ny2 <= 1000, f"Invalid box in {item['file']}: {a}"
            class_counts[lbl] += 1
            anns.append(
                {
                    "label": lbl,
                    "norm_box": [nx1, ny1, nx2, ny2],
                    "pixel_box": [
                        round(nx1 / 1000.0 * w, 1),
                        round(ny1 / 1000.0 * h, 1),
                        round(nx2 / 1000.0 * w, 1),
                        round(ny2 / 1000.0 * h, 1),
                    ],
                }
            )
        enriched.append(
            {
                "file": item["file"],
                "width": w,
                "height": h,
                "split": item["split"],
                "annotations": anns,
            }
        )

    with open(os.path.join(DATA_DIR, "verified_annotations.json"), "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=2)

    # Export official LocateAnything JSONL files + Recipe JSON
    train_rows = [to_sharegpt_row(x) for x in enriched if x["split"] == "train"]
    val_rows = [to_sharegpt_row(x) for x in enriched if x["split"] == "val"]
    all_rows = [to_sharegpt_row(x) for x in enriched]

    for name, rows in [
        ("locateanything_train.jsonl", train_rows),
        ("locateanything_val.jsonl", val_rows),
        ("locateanything_all.jsonl", all_rows),
    ]:
        with open(os.path.join(DATA_DIR, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    recipe = {
        "wika_fsfd_parts": {
            "annotation": os.path.join(DATA_DIR, "locateanything_train.jsonl"),
            "root": PHOTOS_DIR,
            "repeat_time": 10.0,
            "data_augment": True,
        }
    }
    with open(os.path.join(DATA_DIR, "lam_recipe.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2)

    print(f"Verified dataset created: {len(enriched)} photos ({len(train_rows)} train, {len(val_rows)} val)")
    print("Class instance counts:", json.dumps(class_counts, indent=2))

    # Render verification contact sheets (preserving true aspect ratio!)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        title_font = ImageFont.load_default()

    CELL_W, CELL_H, HEADER_H = 440, 560, 32
    COLS, ROWS = 3, 3
    PER_SHEET = COLS * ROWS

    for sidx in range(math.ceil(len(enriched) / PER_SHEET)):
        chunk = enriched[sidx * PER_SHEET : (sidx + 1) * PER_SHEET]
        sheet = Image.new("RGB", (COLS * CELL_W, ROWS * (CELL_H + HEADER_H)), (20, 22, 28))
        sdraw = ImageDraw.Draw(sheet)

        for i, item in enumerate(chunk):
            gidx = sidx * PER_SHEET + i
            col, row = i % COLS, i // COLS
            ox, oy = col * CELL_W, row * (CELL_H + HEADER_H)

            tag_color = (80, 200, 255) if item["split"] == "val" else (180, 255, 180)
            sdraw.rectangle([ox, oy, ox + CELL_W - 1, oy + HEADER_H], fill=(36, 38, 48))
            sdraw.text(
                (ox + 8, oy + 7),
                f"#{gidx:02d} [{item['split'].upper()}] {item['file'][:34]}",
                fill=tag_color,
                font=title_font,
            )

            im = Image.open(os.path.join(PHOTOS_DIR, item["file"])).convert("RGB")
            vis = render_detections(im, item["annotations"])
            vis.thumbnail((CELL_W - 16, CELL_H - 16), Image.Resampling.BILINEAR)
            px = ox + (CELL_W - vis.size[0]) // 2
            py = oy + HEADER_H + (CELL_H - vis.size[1]) // 2
            sheet.paste(vis, (px, py))

        out_p = os.path.join(GT_SHEETS_DIR, f"gt_sheet_{sidx+1}.jpg")
        sheet.save(out_p, quality=92)
        print("Rendered GT verification sheet:", out_p)


if __name__ == "__main__":
    main()
