#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FGDPA9B adapter for the unchanged A2/benchmark.py.

Place this file in /home/yyl/CV1/A/FGDPA9B/.

Default: FGDPA9Net (original), matching eval_fgdpa_native.py.  Use
--adapter-kwargs '{"model_form":"slim"}' together with the corresponding
*_slim.pkl checkpoint to measure FGDPA9NetS instead. No automatic conversion
or switching of model forms is performed.

The checkpoint's experiment config.yaml is preferred. An explicit config
path can be passed through --adapter-kwargs '{"config":"..."}'.
No training code, data loaders, metrics, or losses are imported.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
import yaml


ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / (
    "experiments/2026-10-20 13-53-56 "
    "train_FGDPA9B_UIEB_RGB_NCM_BOUND005/models/model_best_psnr.pkl"
)
DEFAULT_CONFIG = ROOT / "config/uieb_ncm_bound005_metrics.yaml"
_LAST_NOTES = ""


def _path(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _load_state(path):
    # The project's BestModels saves plain state_dicts. The native evaluator
    # additionally accepts a {"state_dict": ...} container.
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = True
    state = torch.load(str(path), **load_kwargs)
    if isinstance(state, Mapping) and isinstance(state.get("state_dict"), Mapping):
        state = state["state_dict"]
    if not isinstance(state, Mapping) or not state:
        raise TypeError(f"Checkpoint is not a nonempty state_dict: {path}")
    if any(not isinstance(k, str) or not torch.is_tensor(v) for k, v in state.items()):
        raise TypeError(f"Checkpoint must contain only named tensors: {path}")
    return state


def build_model(
    device, ckpt=None, dtype=torch.float32, config=None,
    model_form="original", **kwargs,
) -> nn.Module:
    """Build the configured model and strictly load a matching checkpoint.

    original -> FGDPA9Net + model_best_*.pkl
    slim     -> FGDPA9NetS + model_best_*_slim.pkl

    Parameter flags and registered submodules are preserved. In original
    form, the benchmark's total Params therefore also includes tail_warm,
    which exists in the source model but is not called by normal forward.
    """
    global _LAST_NOTES
    _LAST_NOTES = ""
    if kwargs:
        raise TypeError(f"Unknown FGDPA9B adapter options: {sorted(kwargs)}")
    if model_form not in ("original", "slim"):
        raise ValueError("model_form must be 'original' or 'slim'.")
    if dtype != torch.float32:
        raise ValueError("This unified FGDPA9B adapter requires FP32.")

    checkpoint = _path(ckpt) if ckpt else DEFAULT_CKPT
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Pass --ckpt explicitly; "
            "randomly initialized weights will not be benchmarked."
        )
    experiment_config = checkpoint.parent.parent / "config.yaml"
    if config:
        config_path = _path(config)
    elif experiment_config.is_file():
        config_path = experiment_config
    else:
        config_path = DEFAULT_CONFIG
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("model"), dict):
        raise TypeError(f"Config must contain a model mapping: {config_path}")
    cfg = deepcopy(cfg)
    model_cfg = cfg["model"]
    if model_cfg.get("variant") != "uie_smfa_rela_ncm":
        raise ValueError("Expected the complete FGDPA9B variant uie_smfa_rela_ncm.")
    if model_cfg.get("rela_position", "post_attention") != "post_attention":
        raise ValueError("FGDPA9B requires post_attention RELA.")

    # Use the project's actual factory. Load the requested weight ourselves,
    # without following a possibly stale pretrained entry or fusing layers.
    model_cfg.update(
        type="original" if model_form == "original" else "re-parameterized",
        pretrained=False, need_slim=False,
    )
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import model as model_module

    expected_factory = (ROOT / "model/__init__.py").resolve()
    if Path(model_module.__file__).resolve() != expected_factory:
        raise ImportError(
            f"Wrong 'model' module imported: {model_module.__file__}; "
            f"expected {expected_factory}. Run in the FGDPA9B project."
        )

    state = _load_state(checkpoint)
    anchor = (
        "head.block1.0.conv.weight" if model_form == "original"
        else "head.block1.0.weight"
    )
    if anchor not in state:
        raise ValueError(
            f"Checkpoint does not match model_form={model_form!r}: {checkpoint}. "
            "original requires the unsuffixed checkpoint; slim requires "
            "the corresponding *_slim.pkl checkpoint. No weights were skipped."
        )
    model = model_module.import_model(
        SimpleNamespace(config=cfg, device=torch.device("cpu"), model_task="uie")
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    model = model.to(device=device, dtype=dtype)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[FGDPA9B] {type(model).__name__}; form={model_form}; strict load PASS; "
        f"Params={total:,}; trainable={trainable:,}", flush=True,
    )
    print(f"[FGDPA9B] config={config_path}", flush=True)
    original_note = (
        " Original total Params includes registered tail_warm; normal forward "
        "does not execute tail_warm or DropBlock."
        if model_form == "original" else " Stored slim weights; no conversion."
    )
    _LAST_NOTES = (
        f"FGDPA9B {type(model).__name__}; form={model_form}; "
        f"channels={model_cfg['channels']}; rep_scale={model_cfg.get('rep_scale', 4)}; "
        f"ncm_embed_dim={model_cfg.get('ncm_embed_dim', 8)}; "
        f"fft_size={model_cfg.get('fft_size', 32)}; "
        f"context_stride={model_cfg.get('context_stride', 8)}; "
        f"config={config_path}; checkpoint={checkpoint}; strict load. "
        "FP32 RGB [0,1] -> model(image).clamp(0,1); no external normalization, "
        "padding, resizing, TTA, I/O, PNG encoding or metrics. "
        "Params uses all registered parameters, including frozen DCT weights "
        "when present; requires_grad flags unchanged. "
        "THOP default hooks only (custom_ops={}); MACs reported without x2. "
        "FFT, functional bmm (RELA/NCM), functional pooling/reductions, FST "
        "and elementwise operations may be omitted by THOP; complete forward "
        "is still executed for timing."
        + original_note
    )
    return model


def make_inputs(batch_size, height, width, device, dtype, **kwargs):
    """Return one RGB tensor in [0,1], with the benchmark-requested shape."""
    if dtype != torch.float32:
        raise ValueError("This unified FGDPA9B adapter requires FP32.")
    if min(batch_size, height, width) <= 0:
        raise ValueError("batch_size, height and width must be positive.")
    image = torch.rand(batch_size, 3, height, width, device=device, dtype=dtype)
    return (image,)


def forward_model(model, image):
    """Match eval_fgdpa_native.py up to the floating-point enhanced image."""
    return model(image).clamp(0.0, 1.0)


def custom_ops(**kwargs):
    """Keep the same THOP approximation used by the existing comparisons."""
    return {}


def get_notes(**kwargs):
    return _LAST_NOTES or "FGDPA9B: build_model() has not been called."
