import sys
import torch
from PIL import Image

PROJECT_DIR = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
sys.path.insert(0, PROJECT_DIR)
from la_runtime import LocateAnything4BitEngine, PART_CLASSES

print("Initializing 4-bit LocateAnything4BitEngine...", flush=True)
engine = LocateAnything4BitEngine(
    model_path="/home/adminstrator/models/LocateAnything-3B",
    in_token_limit=3072,
)
print(
    f"4-bit Load OK! Allocated VRAM: {torch.cuda.memory_allocated()/(1024**3):.2f} GB | "
    f"Reserved VRAM: {torch.cuda.memory_reserved()/(1024**3):.2f} GB",
    flush=True,
)

img = Image.open("/mnt/c/Users/Administrator/Downloads/photos/straight facing full product.jpeg").convert("RGB")
res = engine.detect(img, categories=PART_CLASSES, use_zeroshot_aliases=True, generation_mode="hybrid")
print("Smoke test latency:", res["latency_sec"], "s")
print("Raw answer:", res["raw_answer"])
print("Parsed detections:", res["detections"])
