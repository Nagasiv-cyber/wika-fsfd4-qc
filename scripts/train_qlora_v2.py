"""
train_qlora_v2.py - Continues QLoRA fine-tuning of LocateAnything-3B (v2) from checkpoints/wika_fsfd_qlora
using overhead 16:9 multi-scale/rotated multi-object webcam scenes + empty-desk <box>none</box> hard negatives
so LocateAnything-3B ALSO handles overhead camera views and empty tables cleanly.
"""
import json
import math
import os
import random
import sys
import time
from typing import Dict

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from peft import PeftModel
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "scripts"))

from la_runtime import PART_CLASSES
from train_qlora import (
    IGNORE_TOKEN_ID,
    build_mtp_targets,
    format_boxes_response,
    forward_qlora_loss,
    sample_prompt_categories,
)

V2_JSON = os.path.join(PROJECT_DIR, "data", "overhead_v2_annotations.json")
V1_ADAPTER = os.path.join(PROJECT_DIR, "checkpoints", "wika_fsfd_qlora")
V2_ADAPTER = os.path.join(PROJECT_DIR, "checkpoints", "wika_fsfd_qlora_v2")


def main():
    rng = random.Random(108)
    np.random.seed(108)
    torch.manual_seed(108)
    os.makedirs(V2_ADAPTER, exist_ok=True)

    with open(V2_JSON, "r", encoding="utf-8") as f:
        all_rows = json.load(f)

    orig_train = [r for r in all_rows if r["split"] == "train" and r["file"].startswith("orig_")]
    syn_train = [r for r in all_rows if r["split"] == "train" and r["file"].startswith("webcam_syn_")]
    emp_train = [r for r in all_rows if r["split"] == "train" and r["file"].startswith("empty_desk_")]
    val_rows = [r for r in all_rows if r["split"] == "val"][:18]

    # Balanced compact v2 curriculum: 36 original + 54 overhead rotated multi-object + 16 empty-desk negatives = 106 samples
    train_pool = orig_train + rng.sample(syn_train, min(54, len(syn_train))) + rng.sample(emp_train, min(16, len(emp_train)))
    print(f"QLoRA v2 training pool: {len(train_pool)} samples ({len(orig_train)} orig, 54 overhead_syn, 16 empty_desk)", flush=True)

    device = "cuda:0"
    dtype = torch.bfloat16
    model_path = "/home/adminstrator/models/LocateAnything-3B"

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    processor.image_processor.in_token_limit = 1280

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    cfg._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    cfg.text_config.causal_attn = False

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=["vision_model", "mlp1", "lm_head"],
    )

    model = AutoModel.from_pretrained(
        model_path,
        config=cfg,
        quantization_config=bnb_config,
        torch_dtype=dtype,
        device_map={"": device},
        trust_remote_code=True,
    )
    for p in model.parameters():
        p.requires_grad = False

    # Resume from v1 LoRA + MLP1 weights
    model.language_model = PeftModel.from_pretrained(
        model.language_model,
        os.path.join(V1_ADAPTER, "llm_lora"),
        is_trainable=True,
    )
    model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.language_model.enable_input_require_grads()
    model.use_llm_lora = True

    mlp_v1 = os.path.join(V1_ADAPTER, "mlp1.pt")
    if os.path.exists(mlp_v1):
        model.mlp1.load_state_dict(torch.load(mlp_v1, map_location=device, weights_only=True))
    for p in model.mlp1.parameters():
        p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(
        [
            {"params": [p for p in model.language_model.parameters() if p.requires_grad], "lr": 1.2e-4},
            {"params": list(model.mlp1.parameters()), "lr": 3e-5},
        ],
        weight_decay=0.01,
    )

    epochs = 2
    grad_accum = 4
    total_opt_steps = math.ceil((len(train_pool) * epochs) / grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=1.5e-5)

    image_cache: Dict[str, Image.Image] = {}
    for item in train_pool + val_rows:
        image_cache[item["file_abs"]] = Image.open(item["file_abs"]).convert("RGB")

    model.train()
    model.vision_model.eval()
    optimizer.zero_grad(set_to_none=True)

    history = []
    micro_step = 0
    opt_step = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        rng.shuffle(train_pool)
        losses = []
        for item in train_pool:
            micro_step += 1
            im = image_cache[item["file_abs"]]
            anns = item["annotations"]
            cats = list(PART_CLASSES) if rng.random() < 0.65 else sample_prompt_categories(anns, rng)
            cats_str = "</c>".join(cats)
            up = f"Locate all the instances that matches the following description: {cats_str}."
            ar = format_boxes_response(anns, cats)

            msgs = [
                {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": up}]},
                {"role": "assistant", "content": [{"type": "text", "text": ar}]},
            ]
            txt = processor.py_apply_chat_template(msgs, tokenize=False)
            ii, vi = processor.process_vision_info(msgs)
            pr = processor(text=txt, images=ii, videos=vi, return_tensors="pt", padding=False)
            mtp = build_mtp_targets(pr["input_ids"][0], tokenizer, block_size=6)

            loss = forward_qlora_loss(
                model=model,
                pixel_values=pr["pixel_values"],
                image_grid_hws=pr["image_grid_hws"],
                input_ids=mtp["input_ids"].to(device),
                attention_mask=mtp["attention_mask"].to(device),
                position_ids=mtp["position_ids"].to(device),
                labels=mtp["labels"].to(device),
            )
            losses.append(float(loss.detach().cpu().item()))
            (loss / grad_accum).backward()

            if micro_step % grad_accum == 0 or micro_step == len(train_pool) * epochs:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 10 == 0:
                    print(f"  v2 step {opt_step:03d}/{total_opt_steps:03d} | loss={np.mean(losses[-8:]):.4f} | {time.time()-t0:.1f}s", flush=True)

        rec = {"epoch": ep, "train_loss": round(float(np.mean(losses)), 4), "elapsed_sec": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"[QLoRA v2 Epoch {ep}/{epochs}] train_loss={rec['train_loss']:.4f} | elapsed={rec['elapsed_sec']}s", flush=True)

        model.language_model.save_pretrained(os.path.join(V2_ADAPTER, "llm_lora"))
        torch.save(model.mlp1.state_dict(), os.path.join(V2_ADAPTER, "mlp1.pt"))
        with open(os.path.join(V2_ADAPTER, "training_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    print("Saved QLoRA v2 adapter to", V2_ADAPTER, flush=True)


if __name__ == "__main__":
    main()
