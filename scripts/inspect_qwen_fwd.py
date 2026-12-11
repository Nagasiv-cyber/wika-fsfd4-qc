import os
TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"

print("=== modeling_qwen2.py 1485..1550 ===")
with open(os.path.join(TARGET_DIR, "modeling_qwen2.py"), "r", encoding="utf-8") as f:
    qlines = f.readlines()
print("".join(f"{i+1}: {l}" for i, l in enumerate(qlines[1484:1550], 1484)))

print("=== modeling_locateanything.py 455..537 ===")
with open(os.path.join(TARGET_DIR, "modeling_locateanything.py"), "r", encoding="utf-8") as f:
    mlines = f.readlines()
print("".join(f"{i+1}: {l}" for i, l in enumerate(mlines[454:537], 454)))
