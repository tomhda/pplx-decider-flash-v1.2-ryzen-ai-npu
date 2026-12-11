"""Check all pinned conversion dependencies without changing an environment."""
import importlib.metadata as metadata
from pathlib import Path
import sys

if sys.version_info[:2] != (3, 12): raise RuntimeError("Python 3.12 is required")
lines = (Path(__file__).resolve().parents[1] / "environments/convert.txt").read_text().splitlines()
for line in ["torch==2.15.0", "torchvision==0.29.2", *lines]:
    if not line or line.startswith("#"): continue
    name, expected = line.split("==")
    actual = metadata.version(name)
    if actual.split("+")[0] != expected: raise RuntimeError(f"{name}: {actual} != {expected}")
    print(f"{name}=={actual}")
