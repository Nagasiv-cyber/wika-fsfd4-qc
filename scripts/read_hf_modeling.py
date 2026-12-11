import os

TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"
with open(os.path.join(TARGET_DIR, "modeling_locateanything.py"), "r", encoding="utf-8") as f:
    lines = f.readlines()
print("".join(f"{i+1}: {l}" for i, l in enumerate(lines[85:370], 85)))
