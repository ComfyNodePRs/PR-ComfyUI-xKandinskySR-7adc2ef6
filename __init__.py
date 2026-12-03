"""xKandinskySR -- fully local Kandinsky ImageSR 2.0 nodes for ComfyUI.

Zero global side effects: this package does not modify sys.path, sys.modules,
or Diffusers' registries. All modules use unique xk_* names so nothing can
collide with ComfyUI core or the official kandinsky-imagesr node.
"""

from .xk_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
