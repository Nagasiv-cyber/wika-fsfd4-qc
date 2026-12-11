import os

TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"
with open(os.path.join(TARGET_DIR, "mask_sdpa_utils.py"), "r", encoding="utf-8") as f:
    print(f.read())
