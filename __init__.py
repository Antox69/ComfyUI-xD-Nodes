"""xD Nodes: loads every file in the nodes folder."""
import importlib
import os
import pkgutil
import traceback

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for info in pkgutil.iter_modules([os.path.join(__path__[0], "nodes")]):
    try:
        module = importlib.import_module(f".nodes.{info.name}", __name__)
    except Exception:
        print(f"[xD] failed to load {info.name}")
        traceback.print_exc()
        continue
    NODE_CLASS_MAPPINGS.update(getattr(module, "NODE_CLASS_MAPPINGS", {}))
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(module, "NODE_DISPLAY_NAME_MAPPINGS", {}))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
