import os

TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"
for fname in ["modeling_locateanything.py", "modeling_vit.py", "modeling_qwen2.py"]:
    p = os.path.join(TARGET_DIR, fname)
    with open(p, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"=== {fname} ({len(lines)} lines) ===")
    for idx, line in enumerate(lines, 1):
        if any(k in line for k in ["attn", "magi", "sdpa", "flash", "quant", "dtype", "generate", "mlp1", "vision_model", "tie_weights"]):
            print(f"{idx}: {line.rstrip()}")
