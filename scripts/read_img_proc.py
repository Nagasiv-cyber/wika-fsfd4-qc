import os
TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"
for fn in ["preprocessor_config.json", "processor_config.json", "image_processing_locateanything.py"]:
    print("===", fn, "===")
    with open(os.path.join(TARGET_DIR, fn), "r", encoding="utf-8") as f:
        print(f.read())
