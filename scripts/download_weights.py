import os
import time
from huggingface_hub import snapshot_download

TARGET_DIR = "/home/adminstrator/models/LocateAnything-3B"
t0 = time.time()
print("Starting download of LocateAnything-3B weights to", TARGET_DIR, flush=True)
snapshot_download(
    repo_id="nvidia/LocateAnything-3B",
    local_dir=TARGET_DIR,
    ignore_patterns=["assets/*", "trainer_state.json", "training_args.bin"],
)
print(f"Download completed in {time.time() - t0:.1f}s!", flush=True)
