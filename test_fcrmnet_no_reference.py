#!/usr/bin/env python3
"""Native-resolution U45 / CH60 inference using the original FGDPA9B model.

Copy this file into /home/yyl/CV1/A/FGDPA9B before running it.
This script does not need GT images and does not calculate reference metrics.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_paths(folder):
    if not folder.is_dir():
        raise NotADirectoryError(str(folder))
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not files:
        raise RuntimeError(f"No input images: {folder}")
    if len({p.stem.casefold() for p in files}) != len(files):
        raise RuntimeError("Duplicate output PNG names in the input directory")
    return files


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("U45", "CH60"), required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    project = Path(__file__).resolve().parent
    if not (project / "model" / "uie_ncm.py").is_file():
        raise RuntimeError("Place this script in the FGDPA9B project root")
    checkpoint = args.ckpt.expanduser().resolve(strict=True)
    config_path = checkpoint.parent.parent / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing experiment configuration: {config_path}")
    input_dir = args.input_dir.expanduser().resolve(strict=True)
    output_dir = args.output_dir.expanduser().resolve()
    if input_dir == output_dir:
        raise RuntimeError("Input and output directories must differ")
    files = image_paths(input_dir)
    expected = {"U45": 45, "CH60": 60}[args.dataset]
    if len(files) != expected:
        raise RuntimeError(f"{args.dataset}: expected {expected} images, got {len(files)}")

    names = {p.stem + ".png" for p in files}
    existing = {
        p.name for p in output_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    } if output_dir.is_dir() else set()
    if existing - names:
        raise RuntimeError(f"Unexpected old output images: {sorted(existing - names)[:10]}")
    if existing and not args.overwrite:
        raise RuntimeError("Output images exist; use --overwrite to regenerate them")

    # Set this before importing torch / initializing CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    import random
    import numpy as np
    from PIL import Image
    import torch
    import yaml
    from tqdm import tqdm

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config = config.get("model", {})
    if model_config.get("variant") != "uie_smfa_rela_ncm":
        raise RuntimeError("Expected the complete FGDPA9B model, not a removal ablation")
    if "UIEB" not in str(config.get("exp_name", "")).upper():
        raise RuntimeError("Use the validation-selected UIEB checkpoint for U45 / CH60")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate FGDPA or explicitly use --device cpu")

    seed = int(config.get("train", {}).get("seed", 3407))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    # Resolve model imports from the script's FGDPA9B project, not another repo.
    sys.path.insert(0, str(project))
    from model import import_model
    cfg = deepcopy(config)
    cfg["model"].update(type="original", pretrained=False, need_slim=False)
    net = import_model(SimpleNamespace(config=cfg, device=device, model_task="uie"))
    state = torch.load(checkpoint, map_location="cpu")
    net.load_state_dict(state, strict=True)
    del state
    net.eval()
    checkpoint_hash = sha256(checkpoint)
    config_hash = sha256(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {args.dataset}; images: {len(files)}", flush=True)
    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Input: {input_dir}\nOutput: {output_dir}", flush=True)
    print("Protocol: original model; strict loading; FP32; native resolution; no padding / tiling / TTA", flush=True)
    records = []
    with torch.inference_mode():
        for path in tqdm(files, desc=args.dataset, ncols=90):
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                array = np.array(rgb, dtype=np.float32) / 255.0
            inp = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            out = net(inp)
            if out.shape != inp.shape:
                raise RuntimeError(f"Output size differs for {path.name}: {tuple(out.shape)} vs {tuple(inp.shape)}")
            if not torch.isfinite(out).all().item():
                raise RuntimeError(f"Non-finite output: {path.name}")
            pixels = out.clamp(0, 1)[0].mul(255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            target = output_dir / (path.stem + ".png")
            Image.fromarray(pixels).save(target)
            records.append({"input": path.name, "output": target.name, "width": width, "height": height})
            del inp, out, pixels, array

    if sha256(checkpoint) != checkpoint_hash or sha256(config_path) != config_hash:
        raise RuntimeError("Checkpoint or configuration changed during inference")
    for item in records:
        with Image.open(output_dir / item["output"]) as image:
            if image.size != (item["width"], item["height"]) or image.format != "PNG":
                raise RuntimeError(f"Saved image check failed: {item['output']}")
    report = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset, "model": "FCRMNet (FGDPA9B)",
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
        "config": str(config_path), "config_sha256": config_hash,
        "input_dir": str(input_dir), "output_dir": str(output_dir),
        "protocol": "RGB native; original FP32 model; eval; no TTA; clamp[0,1]; multiply255; uint8 truncation; PNG",
        "device": str(device), "count": len(records), "images": records,
    }
    (output_dir / "inference_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"PASS: saved {len(records)} PNG images; all native dimensions preserved", flush=True)
    print("No GT required; no PSNR / SSIM / LPIPS calculated", flush=True)


if __name__ == "__main__":
    main()
