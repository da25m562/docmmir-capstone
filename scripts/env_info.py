"""Print hardware/software details for the 'Experimental setup' section."""
import os
import platform
from importlib import metadata

print("Python:", platform.python_version(), "|", platform.platform())
print("CPU cores:", os.cpu_count())
try:
    import psutil
    print(f"RAM: {psutil.virtual_memory().total / 2**30:.1f} GiB")
except ImportError:
    print("RAM: (pip install psutil to print it)")
for pkg in ("torch", "transformers", "sentence-transformers", "bm25s", "chromadb", "numpy", "pandas", "huggingface_hub"):
    try:
        print(f"{pkg}: {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"{pkg}: not installed")
try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB")
except ImportError:
    pass