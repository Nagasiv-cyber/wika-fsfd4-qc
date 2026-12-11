import os
from transformers.dynamic_module_utils import get_imports

MODEL_DIR = "/home/adminstrator/models/LocateAnything-3B"
missing = set()
for fn in sorted(os.listdir(MODEL_DIR)):
    if fn.endswith(".py"):
        imps = get_imports(os.path.join(MODEL_DIR, fn))
        for imp in imps:
            try:
                __import__(imp)
            except ImportError:
                missing.add(imp)
        print(f"{fn}: imports={imps}")
print("MISSING IMPORTS:", sorted(missing))
