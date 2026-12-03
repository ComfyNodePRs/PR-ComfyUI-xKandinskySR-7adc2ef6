"""ComfyUI nodes for xKandinskySR -- fully local Kandinsky ImageSR 2.0.

Four nodes: load one image, load a folder of images, load a local model, upscale.
No Hugging Face Hub lookup at any point. Zero global side effects.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
import folder_paths
import comfy.model_management as model_management

from .xk_loader import load_local_pipeline

MODEL_TYPE = "XKANDINSKY_IMAGE_SR_MODEL"
ALPHA_MODES = ["discard", "white", "black"]  # list, not tuple: ComfyUI requires list for dropdowns
SCALES = ["x1", "x2", "x4"]
VALID_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# Register a dedicated model folder so bundles show up in ComfyUI's model browser.
MODEL_FOLDER = "xkandinsky_sr"
folder_paths.add_model_folder_path(MODEL_FOLDER, str(Path(folder_paths.models_dir) / MODEL_FOLDER))


def _list_model_bundles():
    """List bundle folders (dirs with model_index.json) under the model folder."""
    names = set()
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        folder = Path(root)
        if not folder.is_dir():
            continue
        for child in folder.iterdir():
            if child.is_dir() and (child / "model_index.json").is_file():
                names.add(child.name)
    return sorted(names) if names else ["(无模型，请复制 bundle 到 models/xkandinsky_sr/)"]


def _detect_model_type(bundle: Path) -> str:
    """Infer BF16 vs GGUF from bundle contents -- no separate user choice."""
    if any(bundle.glob("*.gguf")):
        return "gguf"
    return "bf16"


def _list_input_images():
    """List images in ComfyUI's input dir for the upload widget."""
    input_dir = folder_paths.get_input_directory()
    files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    files = folder_paths.filter_files_content_types(files, ["image"])
    return sorted(files)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL -> ComfyUI IMAGE tensor `(1, H, W, 3)` float 0..1."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    array = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _load_one(path: str | Path) -> torch.Tensor:
    with Image.open(path) as img:
        return _pil_to_tensor(img)


class LoadImageLocal:
    """Load a single image from ComfyUI's input folder (native upload widget)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": (_list_input_images(), {"image_upload": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "xKandinskySR"

    def load(self, image: str):
        if not image:
            raise ValueError("image is empty; use the upload widget to pick a file")
        return (_load_one(folder_paths.get_annotated_filepath(image)),)


class LoadImageFolderLocal:
    """Load images from a folder as a LIST -- each keeps its original size."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "directory": ("STRING", {"default": ""}),
            },
            "optional": {
                "image_load_cap": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1}),
                "start_index": ("INT", {"default": 0, "min": 0, "step": 1}),
                "load_always": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    OUTPUT_IS_LIST = (True,)  # each image flows through downstream nodes separately
    FUNCTION = "load"
    CATEGORY = "xKandinskySR"

    @classmethod
    def IS_CHANGED(cls, directory, image_load_cap=0, start_index=0, load_always=False):
        if load_always:
            return float("nan")
        folder = Path(directory)
        if not folder.is_dir():
            return repr(directory)
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in VALID_EXTS)
        state = (
            directory, start_index, image_load_cap, len(files),
            files[0].name if files else "", files[-1].name if files else "",
        )
        return repr(state)

    def load(self, directory, image_load_cap=0, start_index=0, load_always=False):
        folder = Path(directory)
        if not folder.is_dir():
            raise FileNotFoundError(f"not a directory: {directory}")
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in VALID_EXTS)
        if not files:
            raise FileNotFoundError(f"no supported images in: {directory}")
        files = files[start_index:]
        if image_load_cap > 0:
            files = files[:image_load_cap]
        # Return a LIST of (1,H,W,3) tensors, each at its native resolution.
        # No resize: OUTPUT_IS_LIST lets ComfyUI execute downstream nodes per item.
        return ([_load_one(f) for f in files],)


class LoadModelLocal:
    """Load a local bundle; model type is auto-detected from bundle contents."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (_list_model_bundles(),),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
            }
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "xKandinskySR"

    def load(self, model_name, device):
        if model_name.startswith("(无模型"):
            raise ValueError("no model bundle found; copy a bundle into models/xkandinsky_sr/ and restart ComfyUI")
        roots = folder_paths.get_folder_paths(MODEL_FOLDER)
        model_path = None
        for root in roots:
            candidate = Path(root) / model_name
            if candidate.is_dir():
                model_path = candidate
                break
        if model_path is None:
            raise FileNotFoundError(f"model bundle not found: {model_name}")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; choose cpu")
        device_obj = torch.device(device)
        if device_obj.type == "cuda":
            # Free space for the new transformer + VAE, matching the official node.
            model_management.free_memory(12 << 30, device_obj)
        model_type = _detect_model_type(model_path)
        pipe = load_local_pipeline(model_type, str(model_path), device)
        if model_type == "bf16":
            pipe.transformer.to(torch.device(device))
        # No configure_attention() call: default SDPA is enough and avoids
        # Diffusers' "Attention backends are experimental" warning.
        return ({"pipe": pipe, "device": device},)


class UpscaleLocal:
    """Upscale an IMAGE (single or from a LIST) with a locally loaded pipeline."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "image": ("IMAGE",),
                "scale": (SCALES, {"default": "x4"}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "step": 1}),
                "alpha_mode": (
                    ALPHA_MODES,
                    {
                        "default": "discard",
                        "tooltip": "仅在输入为 4 通道(RGBA)时生效。本包的加载节点会先转 RGB，"
                        "所以在自带链路里此选项无效果；接核心 LoadImage 加载透明 PNG 时才会触发。"
                        "纯 RGB 图保持 discard 即可。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "xKandinskySR"

    @torch.no_grad()
    def upscale(self, model, image, scale, creativity, alpha_mode):
        pipe = model["pipe"]
        factor = {"x1": 1, "x2": 2, "x4": 4}[scale]
        results = []
        for item in image.unbind(0):
            model_management.throw_exception_if_processing_interrupted()
            tensor = item.movedim(-1, 0)  # (H,W,C) -> (C,H,W)
            output = pipe(
                tensor,
                upscale_factor=factor,
                creativity=creativity,
                output_type="pt",
                return_dict=True,
                alpha_mode=alpha_mode,
            )
            results.append(output.images.movedim(1, -1))  # (1,H',W',3)
        return (torch.cat(results, dim=0),)


NODE_CLASS_MAPPINGS = {
    "XKandinskyLoadImage": LoadImageLocal,
    "XKandinskyLoadImageFolder": LoadImageFolderLocal,
    "XKandinskyLoadModel": LoadModelLocal,
    "XKandinskyUpscale": UpscaleLocal,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XKandinskyLoadImage": "xKandinskySR · 加载图像",
    "XKandinskyLoadImageFolder": "xKandinskySR · 加载文件夹",
    "XKandinskyLoadModel": "xKandinskySR · 加载模型(本地)",
    "XKandinskyUpscale": "xKandinskySR · Upscale",
}
