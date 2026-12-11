"""
train_qlora.py - 4-bit QLoRA + Parallel Box Decoding (MTP block_size=6) fine-tuning
for nvidia/LocateAnything-3B on a 6GB VRAM GPU (NVIDIA GeForce RTX 3050 Laptop GPU).

Key features:
- 4-bit NF4 base Qwen2.5-3B LLM + BF16 MoonViT + trainable BF16 MLP1 projector + LoRA (r=16, alpha=32)
- Official LocateAnything MTP + NTP dual supervision (block_size=6, <text_mask> & <null> alignment)
- Subset & negative-category prompt augmentation so missing parts (e.g. missing rating_plate or cable_tie_tag)
  are accurately rejected (<box>none</box>) without false-positive hallucinations
- Geometry-preserving bbox crop/jitter augmentation
"""
import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)

from la_runtime import PART_CLASSES

IGNORE_TOKEN_ID = -100


def format_boxes_response(annotations: List[Dict], active_categories: List[str]) -> str:
    """Format ground-truth boxes in LocateAnything's official `<ref>cat</ref><box><x1><y1><x2><y2></box>` syntax."""
    grouped: Dict[str, List[List[int]]] = {c: [] for c in active_categories}
    for ann in annotations:
        lbl = ann["label"]
        if lbl in grouped:
            grouped[lbl].append(ann["norm_box"])

    parts = []
    for cat in active_categories:
        boxes = grouped.get(cat, [])
        if not boxes:
            continue
        # Sort top-to-bottom, left-to-right as LocateAnything expects
        boxes_sorted = sorted(boxes, key=lambda b: (b[1], b[0]))
        parts.append(f"<ref>{cat}</ref>")
        for x1, y1, x2, y2 in boxes_sorted:
            parts.append(f"<box><{x1}><{y1}><{x2}><{y2}></box>")

    if not parts:
        return "<box>none</box>"
    return "".join(parts)


def augment_image_and_boxes(
    img: Image.Image,
    annotations: List[Dict],
    rng: random.Random,
) -> Tuple[Image.Image, List[Dict]]:
    """Apply mild photometric + safe bounding-box-preserving crop augmentation."""
    out = img.copy()
    w, h = out.size

    # Photometric jitter
    if rng.random() < 0.7:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.7:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.5:
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.9, 1.1))

    # Safe random margin crop that never cuts off any ground-truth box
    if annotations and rng.random() < 0.65:
        min_nx1 = min(a["norm_box"][0] for a in annotations)
        min_ny1 = min(a["norm_box"][1] for a in annotations)
        max_nx2 = max(a["norm_box"][2] for a in annotations)
        max_ny2 = max(a["norm_box"][3] for a in annotations)

        max_left_crop = min(int(min_nx1 * 0.6), 100)
        max_top_crop = min(int(min_ny1 * 0.6), 100)
        max_right_crop = min(int((1000 - max_nx2) * 0.6), 100)
        max_bot_crop = min(int((1000 - max_ny2) * 0.6), 100)

        cl = rng.randint(0, max(0, max_left_crop))
        ct = rng.randint(0, max(0, max_top_crop))
        cr = 1000 - rng.randint(0, max(0, max_right_crop))
        cb = 1000 - rng.randint(0, max(0, max_bot_crop))

        if cr - cl >= 700 and cb - ct >= 700:
            px1 = int(round(cl / 1000.0 * w))
            py1 = int(round(ct / 1000.0 * h))
            px2 = int(round(cr / 1000.0 * w))
            py2 = int(round(cb / 1000.0 * h))
            out = out.crop((px1, py1, px2, py2))
            span_x = cr - cl
            span_y = cb - ct
            new_anns = []
            for a in annotations:
                bx1, by1, bx2, by2 = a["norm_box"]
                nbx1 = max(0, min(1000, int(round((bx1 - cl) * 1000.0 / span_x))))
                nby1 = max(0, min(1000, int(round((by1 - ct) * 1000.0 / span_y))))
                nbx2 = max(0, min(1000, int(round((bx2 - cl) * 1000.0 / span_x))))
                nby2 = max(0, min(1000, int(round((by2 - ct) * 1000.0 / span_y))))
                if nbx2 > nbx1 and nby2 > nby1:
                    new_anns.append({"label": a["label"], "norm_box": [nbx1, nby1, nbx2, nby2]})
            return out, new_anns

    # Horizontal flip augmentation (valid because box labels are view-invariant parts)
    if rng.random() < 0.4:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        flipped_anns = []
        for a in annotations:
            bx1, by1, bx2, by2 = a["norm_box"]
            flipped_anns.append(
                {"label": a["label"], "norm_box": [1000 - bx2, by1, 1000 - bx1, by2]}
            )
        return out, flipped_anns

    return out, annotations


def build_mtp_targets(input_ids: torch.Tensor, tokenizer, block_size: int = 6) -> Dict[str, torch.Tensor]:
    """
    Exact MTP + NTP target & position_id builder adapted from LocateAnything's
    `LazySupervisedDatasetMTP.get_targets_flag_with_mtp`.
    """
    targets_flag = torch.zeros_like(input_ids)

    box_end_id = tokenizer.convert_tokens_to_ids("</box>")
    ref_end_id = tokenizer.convert_tokens_to_ids("</ref>")
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    null_id = tokenizer.convert_tokens_to_ids("<null>")
    mask_id = tokenizer.convert_tokens_to_ids("<text_mask>")
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    assistant_id = tokenizer.convert_tokens_to_ids("assistant")

    start_header_idxs = torch.where(input_ids == im_start_id)[0]
    assistant_idxs = torch.where(input_ids == assistant_id)[0]
    eot_idxs = torch.where(input_ids == eos_id)[0]

    resp_start_position_ids = []
    resp_end_position_ids = []

    valid_starts = set((start_header_idxs + 1).tolist())
    for assistant_idx in assistant_idxs:
        if assistant_idx.item() in valid_starts:
            st = assistant_idx + 1
            for eot_idx in eot_idxs:
                if eot_idx > st:
                    targets_flag[st + 1 : eot_idx + 1] = 1
                    resp_start_position_ids.append(st.item())
                    resp_end_position_ids.append((eot_idx + 1).item())
                    break

    targets = input_ids.clone()
    assert targets_flag.sum() > 0, "No assistant response tokens found in sample!"
    targets[targets_flag == 0] = IGNORE_TOKEN_ID

    input_ids_np = input_ids.cpu().numpy()
    targets_np = targets.cpu().numpy()
    len_input_ids = len(input_ids_np)

    all_mask_input_ids = []
    all_mask_targets = []
    all_mask_positions = []

    for start, end in zip(resp_start_position_ids, resp_end_position_ids):
        curr = start
        while curr < end:
            anchor_token = input_ids_np[curr]
            if anchor_token == eos_id:
                break
            pred_start = curr + 1
            if pred_start > end:
                break
            candidates = input_ids_np[pred_start : min(pred_start + block_size, end + 1)]
            if len(candidates) == 0:
                break

            valid_len = len(candidates)
            eos_indices = np.where(candidates == eos_id)[0]
            if len(eos_indices) > 0:
                first_eos_idx = eos_indices[0]
                valid_len = 1 if first_eos_idx == 0 else first_eos_idx

            if valid_len > 1 or (len(eos_indices) > 0 and eos_indices[0] != 0):
                ref_indices = np.where(candidates[:valid_len] == ref_end_id)[0]
                if len(ref_indices) > 0:
                    valid_len = min(valid_len, ref_indices[0] + 1)
                box_indices = np.where(candidates[:valid_len] == box_end_id)[0]
                if len(box_indices) > 0:
                    valid_len = min(valid_len, box_indices[0] + 1)

            target_block = np.full(block_size, null_id, dtype=input_ids_np.dtype)
            target_block[:valid_len] = candidates[:valid_len]

            mask_input_block = np.full(block_size, mask_id, dtype=input_ids_np.dtype)
            mask_input_block[0] = anchor_token

            pos_block = np.arange(curr, curr + block_size, dtype=np.int32)

            all_mask_input_ids.append(mask_input_block)
            all_mask_targets.append(target_block)
            all_mask_positions.append(pos_block)

            curr += valid_len

    if len(all_mask_input_ids) > 0:
        final_mask_ids = np.concatenate(all_mask_input_ids)
        final_mask_targets = np.concatenate(all_mask_targets)
        final_mask_positions = np.concatenate(all_mask_positions)

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
        bridge_ignore = np.array([IGNORE_TOKEN_ID], dtype=targets_np.dtype)
        pad_token = np.array([pad_id], dtype=input_ids_np.dtype)

        input_ids_out = np.concatenate([input_ids_np, final_mask_ids, pad_token])
        targets_out = np.concatenate([targets_np, bridge_ignore, final_mask_targets])

        orig_pos = np.arange(len_input_ids, dtype=np.int32)
        pad_pos = np.array([final_mask_positions[-1] + 1], dtype=np.int32)
        position_ids_out = np.concatenate([orig_pos, final_mask_positions, pad_pos])
    else:
        input_ids_out = input_ids_np
        targets_out = targets_np
        position_ids_out = np.arange(len_input_ids, dtype=np.int32)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    input_t = torch.tensor(input_ids_out, dtype=torch.long)
    return {
        "input_ids": input_t.unsqueeze(0),
        "labels": torch.tensor(targets_out, dtype=torch.long).unsqueeze(0),
        "attention_mask": input_t.ne(pad_id).unsqueeze(0),
        "position_ids": torch.tensor(position_ids_out, dtype=torch.long).unsqueeze(0),
    }


def sample_prompt_categories(annotations: List[Dict], rng: random.Random) -> List[str]:
    """
    Mix full 6-class detection queries, inspection-pair queries (e.g. box + plate, pouch + key + tag),
    and targeted negative queries so the model learns both positive localization and missing-part rejection.
    """
    r = rng.random()
    if r < 0.50:
        cats = list(PART_CLASSES)
        if rng.random() < 0.3:
            rng.shuffle(cats)
        return cats
    elif r < 0.80:
        # Inspection-relevant subsets
        presets = [
            ["flow_detector_box", "rating_plate"],
            ["allen_key", "cover_pouch", "cable_tie_tag"],
            ["flow_detector_box", "cover_pouch", "allen_key", "cable_tie_tag", "manual"],
            ["manual"],
            ["rating_plate"],
            ["cable_tie_tag"],
        ]
        return list(rng.choice(presets))
    else:
        k = rng.randint(1, len(PART_CLASSES))
        return rng.sample(PART_CLASSES, k)


def forward_qlora_loss(
    model,
    pixel_values: torch.Tensor,
    image_grid_hws,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Memory-safe forward pass with frozen MoonViT, trainable MLP1, and QLoRA Qwen2.5."""
    device = input_ids.device
    dtype = torch.bfloat16

    if isinstance(image_grid_hws, np.ndarray):
        image_grid_hws = torch.from_numpy(image_grid_hws).to(device, dtype=torch.int32)

    with torch.no_grad():
        vit_embeds_list = model.extract_feature(pixel_values.to(device, dtype=dtype), image_grid_hws)
        vit_concat = torch.cat(vit_embeds_list, dim=0).detach()

    projected_vit = model.mlp1(vit_concat.to(dtype))

    raw_embeds = model.language_model.get_input_embeddings()(input_ids)
    bsz, seq_len, hidden = raw_embeds.shape
    flat_embeds = raw_embeds.reshape(bsz * seq_len, hidden).clone()
    flat_ids = input_ids.reshape(bsz * seq_len)
    selected = flat_ids == model.image_token_index
    n_sel = int(selected.sum().item())
    assert n_sel == projected_vit.shape[0], f"Image token mismatch: {n_sel} vs {projected_vit.shape[0]}"

    flat_embeds[selected] = projected_vit.to(flat_embeds.dtype)
    inputs_embeds = flat_embeds.reshape(bsz, seq_len, hidden)

    # Call inner Qwen2Model backbone directly (avoiding Qwen2ForCausalLM.forward's pos_loss_list bug)
    qwen_causal_lm = model.language_model.base_model.model
    backbone_outputs = qwen_causal_lm.model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        return_dict=True,
    )
    hidden_states = backbone_outputs.last_hidden_state
    shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
    shift_labels = labels[..., 1:].reshape(-1).to(shift_hidden.device)
    valid_mask = shift_labels.ne(IGNORE_TOKEN_ID)
    valid_hidden = shift_hidden[valid_mask]
    valid_labels = shift_labels[valid_mask]
    valid_logits = qwen_causal_lm.lm_head(valid_hidden)
    return nn.functional.cross_entropy(valid_logits.float(), valid_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/home/adminstrator/models/LocateAnything-3B")
    parser.add_argument(
        "--annotations_json",
        default=os.path.join(PROJECT_DIR, "data", "verified_annotations.json"),
    )
    parser.add_argument("--photos_dir", default="/mnt/c/Users/Administrator/Downloads/photos")
    parser.add_argument(
        "--output_dir",
        default=os.path.join(PROJECT_DIR, "checkpoints", "wika_fsfd_qlora"),
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--in_token_limit", type=int, default=2304)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.annotations_json, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    train_items = [d for d in dataset if d.get("split", "train") == "train"]
    val_items = [d for d in dataset if d.get("split") == "val"]
    print(f"Dataset loaded: {len(train_items)} train photos, {len(val_items)} val photos (total={len(dataset)})", flush=True)

    device = "cuda:0"
    dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    processor.image_processor.in_token_limit = args.in_token_limit

    cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    cfg._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    cfg.text_config.causal_attn = False  # Enable Parallel Box Decoding MTP block attention

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=["vision_model", "mlp1", "lm_head"],
    )

    print("Loading 4-bit LocateAnything-3B for QLoRA fine-tuning...", flush=True)
    model = AutoModel.from_pretrained(
        args.model_path,
        config=cfg,
        quantization_config=bnb_config,
        torch_dtype=dtype,
        device_map={"": device},
        trust_remote_code=True,
    )

    # Freeze vision backbone & base LLM, enable LoRA + trainable MLP1
    for p in model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=[
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model.language_model = get_peft_model(model.language_model, lora_cfg)
    model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.language_model.enable_input_require_grads()
    model.use_llm_lora = True

    for p in model.mlp1.parameters():
        p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable parameters (LoRA + MLP1): {n_trainable:,}", flush=True)

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(
        [
            {"params": [p for p in model.language_model.parameters() if p.requires_grad], "lr": args.lr},
            {"params": list(model.mlp1.parameters()), "lr": args.lr * 0.25},
        ],
        weight_decay=0.01,
    )

    # Each epoch runs 2 prompt views per training photo (1 full 6-class + 1 subset/negative inspection view)
    samples_per_epoch = len(train_items) * 2
    total_opt_steps = math.ceil((samples_per_epoch * args.epochs) / args.grad_accum)
    warmup_steps = max(4, int(total_opt_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    rng = random.Random(args.seed)
    history = []
    opt_step = 0
    micro_step = 0
    t_start = time.time()

    # Pre-cache PIL images in RAM (only 45 images, saves WSL /mnt/c I/O every epoch!)
    image_cache: Dict[str, Image.Image] = {}
    for item in dataset:
        p = os.path.join(args.photos_dir, item["file"])
        im = Image.open(p).convert("RGB")
        # Cap huge 3024x4032 images to 1280 long edge in RAM cache
        if max(im.size) > 1280:
            scale = 1280.0 / max(im.size)
            im = im.resize((int(im.size[0] * scale), int(im.size[1] * scale)), Image.Resampling.BICUBIC)
        image_cache[item["file"]] = im

    model.train()
    model.vision_model.eval()
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        epoch_samples = []
        for item in train_items:
            epoch_samples.append((item, "full"))
            epoch_samples.append((item, "subset"))
        rng.shuffle(epoch_samples)

        epoch_losses = []
        for item, mode in epoch_samples:
            micro_step += 1
            base_img = image_cache[item["file"]]
            aug_img, aug_anns = augment_image_and_boxes(base_img, item["annotations"], rng)

            if mode == "full":
                cats = list(PART_CLASSES)
                if rng.random() < 0.25:
                    rng.shuffle(cats)
            else:
                cats = sample_prompt_categories(aug_anns, rng)

            cats_str = "</c>".join(cats)
            user_prompt = f"Locate all the instances that matches the following description: {cats_str}."
            assistant_resp = format_boxes_response(aug_anns, cats)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": aug_img},
                        {"type": "text", "text": user_prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_resp}],
                },
            ]

            text = processor.py_apply_chat_template(messages, tokenize=False)
            img_inputs, vid_inputs = processor.process_vision_info(messages)
            proc = processor(
                text=text, images=img_inputs, videos=vid_inputs, return_tensors="pt", padding=False
            )

            mtp = build_mtp_targets(proc["input_ids"][0], tokenizer, block_size=6)

            loss = forward_qlora_loss(
                model=model,
                pixel_values=proc["pixel_values"],
                image_grid_hws=proc["image_grid_hws"],
                input_ids=mtp["input_ids"].to(device),
                attention_mask=mtp["attention_mask"].to(device),
                position_ids=mtp["position_ids"].to(device),
                labels=mtp["labels"].to(device),
            )

            loss_val = float(loss.detach().cpu().item())
            epoch_losses.append(loss_val)

            (loss / args.grad_accum).backward()

            if micro_step % args.grad_accum == 0 or micro_step == samples_per_epoch * args.epochs:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 6 == 0:
                    cur_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                    print(
                        f"  step {opt_step:03d}/{total_opt_steps:03d} | recent_loss={np.mean(epoch_losses[-8:]):.4f} | "
                        f"vram={cur_gb:.2f}GB | {time.time()-t_start:.1f}s",
                        flush=True,
                    )

        # Compute validation loss at end of each epoch
        # Note: keep qwen_causal_lm.model in training=True under torch.no_grad() (attention_dropout=0.0)
        # so LocateAnything's Qwen2Model uses _prepare_block_mask_for_training() for MTP position_ids!
        val_losses = []
        if val_items:
            with torch.no_grad():
                for vitem in val_items:
                    vimg = image_cache[vitem["file"]]
                    cats = list(PART_CLASSES)
                    cats_str = "</c>".join(cats)
                    up = f"Locate all the instances that matches the following description: {cats_str}."
                    ar = format_boxes_response(vitem["annotations"], cats)
                    msgs = [
                        {"role": "user", "content": [{"type": "image", "image": vimg}, {"type": "text", "text": up}]},
                        {"role": "assistant", "content": [{"type": "text", "text": ar}]},
                    ]
                    txt = processor.py_apply_chat_template(msgs, tokenize=False)
                    ii, vi = processor.process_vision_info(msgs)
                    pr = processor(text=txt, images=ii, videos=vi, return_tensors="pt", padding=False)
                    mtp = build_mtp_targets(pr["input_ids"][0], tokenizer, block_size=6)
                    vl = forward_qlora_loss(
                        model=model,
                        pixel_values=pr["pixel_values"],
                        image_grid_hws=pr["image_grid_hws"],
                        input_ids=mtp["input_ids"].to(device),
                        attention_mask=mtp["attention_mask"].to(device),
                        position_ids=mtp["position_ids"].to(device),
                        labels=mtp["labels"].to(device),
                    )
                    val_losses.append(float(vl.cpu().item()))

        mean_train = float(np.mean(epoch_losses))
        mean_val = float(np.mean(val_losses)) if val_losses else 0.0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        cur_lr = scheduler.get_last_lr()[0]
        rec = {
            "epoch": epoch,
            "opt_step": opt_step,
            "train_loss": round(mean_train, 4),
            "val_loss": round(mean_val, 4),
            "lr": round(cur_lr, 7),
            "peak_vram_gb": round(peak_gb, 2),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        history.append(rec)
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] train_loss={mean_train:.4f} | val_loss={mean_val:.4f} | "
            f"lr={cur_lr:.6f} | peak_vram={peak_gb:.2f}GB | elapsed={rec['elapsed_sec']}s",
            flush=True,
        )
        # Save checkpoint incrementally after every epoch
        llm_lora_dir = os.path.join(args.output_dir, "llm_lora")
        model.language_model.save_pretrained(llm_lora_dir)
        torch.save(model.mlp1.state_dict(), os.path.join(args.output_dir, "mlp1.pt"))
        with open(os.path.join(args.output_dir, "training_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    # Save LoRA adapter + MLP1 weights + training log
    llm_lora_dir = os.path.join(args.output_dir, "llm_lora")
    model.language_model.save_pretrained(llm_lora_dir)
    torch.save(model.mlp1.state_dict(), os.path.join(args.output_dir, "mlp1.pt"))
    with open(os.path.join(args.output_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Saved fine-tuned QLoRA adapter & MLP1 weights to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
