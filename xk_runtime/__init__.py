"""Kandinsky ImageSR 2.0 pipeline core (vendored, isolated under xk_runtime).

Vendored from ``kandinsky-image-sr`` v1.1.1, Copyright (c) 2026 gen-ai-team
(Kandinsky Lab), MIT License. See the LICENSE file at the repository root for
the full copyright notice, which is retained as required by the MIT terms.

Local modifications: repackaged under this namespace, interrupt checks added to
the tile loops, and no dependency on remote repo-id resolution.

This is a private copy. It deliberately does NOT register itself in Diffusers'
global LOADABLE_CLASSES table and does NOT touch sys.modules -- pipelines are
assembled manually in xk_loader.py to avoid any global side effects.
"""

from .baked_transformer import KandinskyImageSRBakedTransformer3DModel
from .pipeline import KandinskyImageSROutput, KandinskyImageSRPipeline

__all__ = [
    "KandinskyImageSRBakedTransformer3DModel",
    "KandinskyImageSROutput",
    "KandinskyImageSRPipeline",
]
__version__ = "1.1.2-xk"
