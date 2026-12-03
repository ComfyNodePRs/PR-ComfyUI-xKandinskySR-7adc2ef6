"""Load Kandinsky ImageSR 2.0 pipelines from local files only, with zero global side effects.

Pipelines are assembled component-by-component instead of via
``DiffusionPipeline.from_pretrained``. That method reads ``model_index.json`` and
imports the component library by name (``kandinsky_image_sr``), which would either
collide with the official node or require mutating ``sys.modules``. By assembling
manually we never touch sys.modules, sys.path, or Diffusers' global registries.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import comfy.model_management as model_management
from diffusers import AutoencoderKL

from .xk_runtime.baked_transformer import KandinskyImageSRBakedTransformer3DModel
from .xk_runtime.pipeline import KandinskyImageSRPipeline
from .xk_runtime.quantization import _load_gguf_transformer

MODEL_TYPES = ("bf16", "gguf")


def validate_bundle(bundle: str | Path) -> Path:
    """Check a local Diffusers bundle has the files ImageSR needs."""
    bundle = Path(bundle)
    if not bundle.is_dir():
        raise FileNotFoundError(f"model bundle is not a directory: {bundle}")
    required = [
        bundle / "model_index.json",
        bundle / "transformer" / "config.json",
        bundle / "vae" / "config.json",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("model bundle missing: " + ", ".join(missing))
    return bundle


def validate_gguf(weights: str | Path) -> Path:
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"GGUF weights file not found: {weights}")
    if weights.suffix.lower() != ".gguf":
        raise ValueError(f"expected a .gguf file, got {weights.suffix}")
    return weights


def _assemble_pipeline(
    bundle: Path,
    transformer: torch.nn.Module,
    device: torch.device,
) -> KandinskyImageSRPipeline:
    """Build a pipeline from a locally loaded transformer + the bundle's VAE and config."""
    index = json.loads((bundle / "model_index.json").read_text(encoding="utf-8"))
    model_management.throw_exception_if_processing_interrupted()
    vae = AutoencoderKL.from_pretrained(
        str(bundle / "vae"), dtype=torch.bfloat16, local_files_only=True
    )
    model_management.throw_exception_if_processing_interrupted()
    pipe = KandinskyImageSRPipeline(
        transformer=transformer,
        vae=vae,
        upscale_factors=index.get("upscale_factors", (1, 2, 4)),
        one_step_t_by_factor=index.get("one_step_t_by_factor"),
        tile_size=int(index.get("tile_size", 1024)),
        overlap=float(index.get("overlap", 0.25)),
        text_sequence_length=int(index.get("text_sequence_length", 4)),
        scale_factor=index.get("scale_factor", (1.0, 1.0, 1.0)),
    )
    pipe.vae.to(device)
    return pipe


def load_local_pipeline(
    model_type: str,
    model_path: str,
    device: str = "cuda",
) -> KandinskyImageSRPipeline:
    """Build a pipeline from a local BF16 bundle or a local GGUF file, offline."""
    model_type = model_type.lower()
    device = torch.device(device)
    model_management.throw_exception_if_processing_interrupted()

    if model_type == "bf16":
        bundle = validate_bundle(model_path)
        transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
            str(bundle / "transformer"), dtype=torch.bfloat16, local_files_only=True
        )
        model_management.throw_exception_if_processing_interrupted()
        return _assemble_pipeline(bundle, transformer, device)

    if model_type == "gguf":
        path = Path(model_path)
        if path.is_dir():
            bundle = validate_bundle(path)
            ggufs = sorted(bundle.glob("*.gguf"))
            if not ggufs:
                raise FileNotFoundError(f"no .gguf file found in bundle directory: {bundle}")
            weights = ggufs[0]
        else:
            weights = validate_gguf(path)
            bundle = validate_bundle(weights.parent)
        model_management.throw_exception_if_processing_interrupted()
        transformer = _load_gguf_transformer(str(bundle), weights, device, local_files_only=True)
        model_management.throw_exception_if_processing_interrupted()
        return _assemble_pipeline(bundle, transformer, device)

    raise ValueError(f"unknown model_type {model_type!r}; expected one of {MODEL_TYPES}")
