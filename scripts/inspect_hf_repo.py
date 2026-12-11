import os
from huggingface_hub import snapshot_download

TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"
os.makedirs(TARGET_DIR, exist_ok=True)

print("Downloading code & config files first...")
snapshot_download(
    repo_id="nvidia/LocateAnything-3B",
    local_dir=TARGET_DIR,
    ignore_patterns=["*.safetensors", "assets/*", "training_args.bin", "trainer_state.json"],
)

with open(os.path.join(TARGET_DIR, "config.json"), "r", encoding="utf-8") as f:
    print("=== config.json ===")
    print(f.read())
