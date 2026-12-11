"""Import the checkpoint protocol without importing its torch backbone."""
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
import types

def protocol(checkpoint):
    folder = Path(checkpoint).resolve() / "source" / "src" / "pplx_decider"
    name = "_pplx_npu_official_" + hashlib.sha256(str(folder).encode()).hexdigest()[:16]
    # Reuse an already imported official protocol, preserving exception identity.
    existing = sys.modules.get("pplx_decider.protocol")
    if existing and Path(existing.__file__).resolve() == folder / "protocol.py":
        return existing
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        package.__package__ = name
        package.__spec__ = importlib.util.spec_from_file_location(
            name, folder / "__init__.py", submodule_search_locations=package.__path__)
        sys.modules[name] = package
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        return importlib.import_module(name + ".protocol")
    finally:
        sys.dont_write_bytecode = previous
