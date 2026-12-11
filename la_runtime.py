"""
la_runtime.py - 4-bit / QLoRA runtime for NVIDIA LocateAnything-3B on 6GB GPUs (RTX 3050).
Supports zero-shot inference, fine-tuned QLoRA adapter loading, structured <ref>/<box> parsing,
annotated image rendering, and missing-part quality inspection.
"""
import os
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig


PART_CLASSES = [
    "flow_detector_box",
    "rating_plate",
    "allen_key",
    "cover_pouch",
    "cable_tie_tag",
    "manual",
]

# Natural-language zero-shot aliases so pretrained LocateAnything-3B can also be tested fairly
ZEROSHOT_DESCRIPTIONS = {
    "flow_detector_box": "red flow switch box",
    "rating_plate": "silver metal nameplate sticker on red box",
    "allen_key": "metal L-shaped allen key wrench",
    "cover_pouch": "small clear ziplock bag with yellow caution card",
    "cable_tie_tag": "black plastic zip tie strap",
    "manual": "white paper instruction manual booklet",
}

DESC_TO_CLASS = {v.lower(): k for k, v in ZEROSHOT_DESCRIPTIONS.items()}

CLASS_COLORS = {
    "flow_detector_box": (239, 68, 68),     # Red
    "rating_plate": (59, 130, 246),         # Blue
    "allen_key": (16, 185, 129),            # Emerald
    "cover_pouch": (245, 158, 11),          # Amber
    "cable_tie_tag": (168, 85, 247),        # Purple
    "manual": (6, 182, 212),                # Cyan
}

INSPECTION_PROFILES = {
    "auto": {
        "name": "Auto-Detect Components (No Mandatory Checklist)",
        "required": [],
    },
    "full_kit_front": {
        "name": "Full Product Packaging Kit (Front View)",
        "required": ["flow_detector_box", "cover_pouch", "allen_key", "cable_tie_tag", "manual"],
    },
    "full_kit_all": {
        "name": "Complete 6-Part Product Verification",
        "required": ["flow_detector_box", "rating_plate", "cover_pouch", "allen_key", "cable_tie_tag", "manual"],
    },
    "housing_plate_qc": {
        "name": "Flow Detector Housing + Rating Plate QC",
        "required": ["flow_detector_box", "rating_plate"],
    },
    "allen_pouch_qc": {
        "name": "Allen Key Pouch + Cable Tie Tag QC",
        "required": ["allen_key", "cover_pouch", "cable_tie_tag"],
    },
    "manual_qc": {
        "name": "Operating Manual Presence QC",
        "required": ["manual"],
    },
}


def parse_locateanything_output(
    answer: str,
    image_width: int,
    image_height: int,
    label_map: Optional[Dict[str, str]] = None,
) -> List[Dict]:
    """
    Parse LocateAnything output containing `<ref>label</ref><box><x1><y1><x2><y2></box>`
    (including multiple `<box>...</box>` blocks following a single `<ref>...</ref>`).
    """
    detections: List[Dict] = []
    if not answer or "<box>none</box>" in answer.strip().lower() and "<ref>" not in answer:
        return detections

    token_pattern = re.compile(
        r"<ref>(.*?)</ref>|<box><(\d+)><(\d+)><(\d+)><(\d+)></box>",
        re.DOTALL,
    )
    current_label = "object"
    for match in token_pattern.finditer(answer):
        ref_text = match.group(1)
        if ref_text is not None:
            raw_lbl = ref_text.strip()
            low_lbl = raw_lbl.lower()
            if label_map and low_lbl in label_map:
                current_label = label_map[low_lbl]
            elif label_map:
                # Handle rare MTP 6-token parallel <ref> blends (e.g. 'manual_detector_box' -> 'manual')
                matched = None
                for k, canon in label_map.items():
                    if low_lbl.startswith(k.split("_")[0]) and k.split("_")[0] in ("manual", "rating", "cable", "cover"):
                        matched = canon
                        break
                if matched is None and "pouch" in low_lbl and "cover_pouch" in label_map:
                    matched = label_map["cover_pouch"]
                current_label = matched if matched is not None else raw_lbl
            else:
                current_label = raw_lbl
        else:
            nx1, ny1, nx2, ny2 = [int(match.group(i)) for i in range(2, 6)]
            nx1, nx2 = sorted((max(0, min(1000, nx1)), max(0, min(1000, nx2))))
            ny1, ny2 = sorted((max(0, min(1000, ny1)), max(0, min(1000, ny2))))
            if nx2 <= nx1 or ny2 <= ny1:
                continue
            detections.append(
                {
                    "label": current_label,
                    "norm_box": [nx1, ny1, nx2, ny2],
                    "pixel_box": [
                        round(nx1 / 1000.0 * image_width, 1),
                        round(ny1 / 1000.0 * image_height, 1),
                        round(nx2 / 1000.0 * image_width, 1),
                        round(ny2 / 1000.0 * image_height, 1),
                    ],
                }
            )
    return detections


def render_detections(image: Image.Image, detections: List[Dict]) -> Image.Image:
    """Draw color-coded bounding boxes and crisp labels onto a copy of `image`."""
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    line_w = max(3, int(round(min(w, h) * 0.004)))
    font_size = max(16, int(round(min(w, h) * 0.022)))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    for idx, det in enumerate(detections):
        lbl = det["label"]
        color = CLASS_COLORS.get(lbl, (34, 197, 94))
        x1, y1, x2, y2 = det["pixel_box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        caption = f"{lbl}"
        bbox = draw.textbbox((0, 0), caption, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad = max(4, line_w)
        ty1 = max(0, y1 - th - pad * 2)
        ty2 = ty1 + th + pad * 2
        tx2 = min(w, x1 + tw + pad * 2)
        draw.rectangle([x1, ty1, tx2, ty2], fill=color)
        draw.text((x1 + pad, ty1 + pad - 1), caption, fill=(255, 255, 255), font=font)

    return vis


def evaluate_checklist(detections: List[Dict], required_parts: Sequence[str]) -> Dict:
    found_counts: Dict[str, int] = {}
    for d in detections:
        lbl = d["label"]
        found_counts[lbl] = found_counts.get(lbl, 0) + 1

    missing = [p for p in required_parts if found_counts.get(p, 0) == 0]
    status = "PASS" if not missing else "FAIL_MISSING_PARTS"
    return {
        "status": status,
        "found_counts": found_counts,
        "required_parts": list(required_parts),
        "missing_parts": missing,
    }


class LocateAnything4BitEngine:
    """Memory-efficient 4-bit LocateAnything-3B inference engine for 6GB VRAM GPUs."""

    def __init__(
        self,
        model_path: str = "/home/adminstrator/models/LocateAnything-3B",
        adapter_dir: Optional[str] = None,
        in_token_limit: int = 3072,
        device: str = "cuda:0",
    ):
        self.model_path = model_path
        self.adapter_dir = adapter_dir
        self.device = device
        self.dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.processor.image_processor.in_token_limit = in_token_limit

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        cfg._attn_implementation = "sdpa"
        cfg.text_config._attn_implementation = "sdpa"
        cfg.vision_config._attn_implementation = "sdpa"

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=self.dtype,
            llm_int8_skip_modules=["vision_model", "mlp1", "lm_head"],
        )

        self.model = AutoModel.from_pretrained(
            model_path,
            config=cfg,
            quantization_config=bnb_config,
            torch_dtype=self.dtype,
            device_map={"": device},
            trust_remote_code=True,
        )

        if adapter_dir and os.path.exists(adapter_dir):
            self.load_adapter(adapter_dir)

        self.model.eval()

    def load_adapter(self, adapter_dir: str) -> None:
        from peft import PeftModel

        llm_lora_path = os.path.join(adapter_dir, "llm_lora")
        mlp_path = os.path.join(adapter_dir, "mlp1.pt")

        if os.path.exists(llm_lora_path):
            peft_llm = PeftModel.from_pretrained(
                self.model.language_model,
                llm_lora_path,
                is_trainable=False,
            )
            # Unwrap to the underlying Qwen2ForCausalLM while keeping injected LoRA Linear modules active
            # so LocateAnything's custom positional prepare_inputs_for_generation & visual_features work natively.
            self.model.language_model = peft_llm.base_model.model
            self.model.use_llm_lora = True

        if os.path.exists(mlp_path):
            state = torch.load(mlp_path, map_location=self.device, weights_only=True)
            self.model.mlp1.load_state_dict(state)
            self.model.mlp1.to(device=self.device, dtype=self.dtype)

        self.adapter_dir = adapter_dir
        self.model.eval()

    @torch.no_grad()
    def detect(
        self,
        image: Image.Image,
        categories: Sequence[str] = PART_CLASSES,
        use_zeroshot_aliases: bool = False,
        generation_mode: str = "hybrid",
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        in_token_limit: Optional[int] = None,
    ) -> Dict:
        t0 = time.time()
        rgb = image.convert("RGB")
        w, h = rgb.size

        prev_limit = self.processor.image_processor.in_token_limit
        if in_token_limit is not None and in_token_limit > 0:
            self.processor.image_processor.in_token_limit = int(in_token_limit)

        try:
            if use_zeroshot_aliases:
                query_cats = [ZEROSHOT_DESCRIPTIONS.get(c, c) for c in categories]
                label_map = DESC_TO_CLASS
            else:
                query_cats = list(categories)
                label_map = {c.lower(): c for c in categories}

            cats_str = "</c>".join(query_cats)
            prompt = f"Locate all the instances that matches the following description: {cats_str}."

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self.processor.py_apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            images, videos = self.processor.process_vision_info(messages)
            inputs = self.processor(
                text=[text], images=images, videos=videos, return_tensors="pt"
            )
        finally:
            self.processor.image_processor.in_token_limit = prev_limit

        pixel_values = inputs["pixel_values"].to(self.device, dtype=self.dtype)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        image_grid_hws = inputs.get("image_grid_hws", None)

        do_sample = temperature > 0.0
        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_hws=image_grid_hws,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            generation_mode=generation_mode,
            temperature=max(temperature, 1e-5),
            do_sample=do_sample,
            top_p=0.9 if do_sample else 1.0,
            top_k=None,
            repetition_penalty=1.05,
            verbose=True,
        )

        raw_answer = response[0] if isinstance(response, tuple) else response
        stats = response[2] if (isinstance(response, tuple) and len(response) >= 3) else {}
        detections = parse_locateanything_output(raw_answer, w, h, label_map=label_map)
        elapsed = round(time.time() - t0, 3)

        return {
            "prompt": prompt,
            "raw_answer": raw_answer,
            "detections": detections,
            "latency_sec": elapsed,
            "stats": stats,
            "image_size": [w, h],
        }
