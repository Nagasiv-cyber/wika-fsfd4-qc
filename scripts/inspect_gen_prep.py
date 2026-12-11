import os
TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"
with open(os.path.join(TARGET_DIR, "modeling_locateanything.py"), "r", encoding="utf-8") as f:
    mlines = f.readlines()
print("".join(f"{i+1}: {l}" for i, l in enumerate(mlines[370:415], 370)))
