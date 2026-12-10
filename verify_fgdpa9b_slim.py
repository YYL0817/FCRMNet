#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare trained original/slim FGDPA9B on the native-resolution PNG protocol.

Place in the FGDPA9B project root. Default: strictly load the current UIEB
original checkpoint, convert that exact model with eval().slim(), and test
every paired test image. No training or checkpoint selection is performed.

Metrics use the project's unchanged multi_metrics_train.PairedMetrics.
Both predictions are clamped, saved with uint8 truncation, and reloaded
from PNG before metrics, matching eval_fgdpa_native.py.

Optional --slim-ckpt also checks a previously saved slim checkpoint against
the conversion, then evaluates that saved checkpoint. --outputs-only skips
PSNR/SSIM/LPIPS and is intended only for numerical/PNG checks.
"""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import argparse
from collections.abc import Mapping
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
import yaml


ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / (
    "experiments/2026-10-20 13-53-56 "
    "train_FGDPA9B_UIEB_RGB_NCM_BOUND005/models/model_best_psnr.pkl"
)
METRICS = ("psnr", "ssim", "lpips")


def resolve_path(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state(path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    state = torch.load(str(path), **kwargs)
    if isinstance(state, Mapping) and isinstance(state.get("state_dict"), Mapping):
        state = state["state_dict"]
    if not isinstance(state, Mapping) or not state:
        raise TypeError(f"Not a nonempty state_dict: {path}")
    if any(not isinstance(k, str) or not torch.is_tensor(v) for k, v in state.items()):
        raise TypeError(f"Expected only named tensors in state_dict: {path}")
    return state


def load_image(path, device):
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)


def to_png_pixels(prediction):
    # Preserve the previous evaluator's truncation; do not replace by rounding.
    return (
        prediction.clamp(0, 1)[0].mul(255.0).permute(1, 2, 0)
        .cpu().numpy().astype(np.uint8)
    )


def metric_row(metrics, prediction, target):
    rows = list(metrics.batch(prediction, target))
    if len(rows) != 1 or not isinstance(rows[0], Mapping):
        raise TypeError("PairedMetrics.batch must yield one mapping per image.")
    row = {key: float(rows[0][key]) for key in METRICS}
    if not all(np.isfinite(value) for value in row.values()):
        raise ValueError(f"Nonfinite quality metrics: {row}")
    return row


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Original checkpoint.")
    p.add_argument("--config", default="", help="Default: the checkpoint's experiment config.yaml.")
    p.add_argument("--slim-ckpt", default="", help="Optional existing slim checkpoint to verify.")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--input-dir", default="")
    p.add_argument("--gt-dir", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-root", default=str(ROOT / "slim_verification"))
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--rtol", type=float, default=3e-4)
    p.add_argument("--atol", type=float, default=3e-5)
    p.add_argument("--report-digits", type=int, default=4)
    p.add_argument("--outputs-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.atol <= 0 or args.rtol < 0 or not 0 <= args.report_digits <= 10:
        raise ValueError("Require atol > 0, rtol >= 0, and report-digits in [0,10].")
    checkpoint = resolve_path(args.ckpt)
    config_path = resolve_path(args.config) if args.config else checkpoint.parent.parent / "config.yaml"
    if not checkpoint.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Check checkpoint/config paths: {checkpoint}; {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("model", {}).get("variant") != "uie_smfa_rela_ncm":
        raise ValueError("Expected the complete FGDPA9B variant uie_smfa_rela_ncm.")
    original_sha = sha256(checkpoint)
    saved_path = resolve_path(args.slim_ckpt) if args.slim_ckpt else None
    saved_sha = sha256(saved_path) if saved_path else None

    section = cfg["test"] if args.split == "test" else cfg["train"]
    input_key, gt_key = ("test_inp", "test_gt") if args.split == "test" else ("valid_inp", "valid_gt")
    input_dir = resolve_path(args.input_dir or section[input_key])
    gt_dir = resolve_path(args.gt_dir or section[gt_key])
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not files or len({p.stem for p in files}) != len(files):
        raise RuntimeError("Image list is empty or has duplicate filename stems.")
    if not args.outputs_only:
        for path in files:
            if not (gt_dir / path.name).is_file():
                raise FileNotFoundError(f"Missing paired GT: {gt_dir / path.name}")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; activate the FGDPA environment.")
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Supported devices: CPU or CUDA.")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    sys.path.insert(0, str(ROOT))
    import model as model_module
    if Path(model_module.__file__).resolve() != ROOT / "model/__init__.py":
        raise ImportError("Place this script in the FGDPA9B project root.")
    config_original = deepcopy(cfg)
    config_original["model"].update(type="original", pretrained=False, need_slim=False)
    original = model_module.import_model(
        SimpleNamespace(config=config_original, device=torch.device("cpu"), model_task="uie")
    )
    original.load_state_dict(load_state(checkpoint), strict=True)
    original.eval()
    # Convert this exact checkpoint on CPU, before any device transfer.
    with torch.no_grad():
        slim = original.slim().eval()
    saved_weight_check = None
    if saved_path:
        state = load_state(saved_path)
        expected = slim.state_dict()
        if set(state) != set(expected):
            raise RuntimeError("Saved slim checkpoint has different state_dict keys.")
        maximum = 0.0
        for key, reference in expected.items():
            actual = state[key]
            torch.testing.assert_close(actual, reference, rtol=args.rtol, atol=args.atol, msg=key)
            maximum = max(maximum, float((actual.double() - reference.double()).abs().max()))
        saved_weight_check = {"pass": True, "max_abs_error": maximum}
        slim.load_state_dict(state, strict=True)
    counts = {
        "original": sum(p.numel() for p in original.parameters()),
        "slim": sum(p.numel() for p in slim.parameters()),
    }
    original = original.to(device=device, dtype=torch.float32).eval()
    slim = slim.to(device=device, dtype=torch.float32).eval()
    metrics = None
    metric_source = None
    if not args.outputs_only:
        from multi_metrics_train import PairedMetrics
        metric_source = Path(inspect.getfile(PairedMetrics)).resolve()
        metrics = PairedMetrics(device=device)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = resolve_path(args.output_root) / f"{args.split}_{checkpoint.stem}_{stamp}"
    (output / "original_png").mkdir(parents=True, exist_ok=False)
    (output / "slim_png").mkdir(exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    print(f"Checkpoint: {checkpoint}\nImages: {len(files)} ({args.split}, native resolution)\nOutput: {output}", flush=True)
    print(f"Params: original={counts['original']:,}; slim={counts['slim']:,}", flush=True)
    print("Quality metrics: " + ("SKIPPED (--outputs-only)" if metrics is None else "PNG save/reload, original PairedMetrics"), flush=True)

    rows = []
    for path in tqdm(files, desc="original vs slim", ncols=90):
        image = load_image(path, device)
        with torch.inference_mode():
            a = original(image)
            b = slim(image)
            if a.shape != image.shape or b.shape != image.shape:
                raise RuntimeError(f"Unexpected output shape for {path.name}")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise RuntimeError(f"Nonfinite prediction for {path.name}")
            error = (b - a).abs()
            row = {
                "image": path.name, "height": image.shape[-2], "width": image.shape[-1],
                "elements": a.numel(), "raw_max_abs": error.max().item(),
                "raw_mean_abs": error.double().mean().item(),
                "raw_close": bool(torch.isclose(b, a, rtol=args.rtol, atol=args.atol).all().item()),
                "clamped_max_abs": (b.clamp(0, 1) - a.clamp(0, 1)).abs().max().item(),
            }
            pa, pb = to_png_pixels(a), to_png_pixels(b)
        png_error = np.abs(pb.astype(np.int16) - pa.astype(np.int16))
        row.update(
            png_equal=bool(np.array_equal(pa, pb)),
            png_max_difference_lsb=int(png_error.max()),
            png_changed_channels=int(np.count_nonzero(png_error)),
            png_changed_pixels=int(np.count_nonzero(np.any(png_error, axis=2))),
        )
        original_png = output / "original_png" / (path.stem + ".png")
        slim_png = output / "slim_png" / (path.stem + ".png")
        Image.fromarray(pa).save(original_png)
        Image.fromarray(pb).save(slim_png)
        if metrics is not None:
            gt = load_image(gt_dir / path.name, device)
            if image.shape != gt.shape:
                raise RuntimeError(f"Native input/GT shape mismatch: {path.name}")
            scores_a = metric_row(metrics, load_image(original_png, device), gt)
            scores_b = metric_row(metrics, load_image(slim_png, device), gt)
            for key in METRICS:
                row[f"original_{key}"] = scores_a[key]
                row[f"slim_{key}"] = scores_b[key]
                row[f"delta_{key}"] = scores_b[key] - scores_a[key]
        rows.append(row)
        del image, a, b, error

    with (output / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total_elements = sum(row["elements"] for row in rows)
    raw_pass = all(row["raw_close"] for row in rows)
    summary = {
        "images": len(rows), "raw_close_pass": raw_pass,
        "rtol": args.rtol, "atol": args.atol,
        "raw_max_abs": max(row["raw_max_abs"] for row in rows),
        "raw_mean_abs": sum(row["raw_mean_abs"] * row["elements"] for row in rows) / total_elements,
        "raw_failed_images": [row["image"] for row in rows if not row["raw_close"]],
        "png_identical_images": sum(row["png_equal"] for row in rows),
        "png_max_difference_lsb": max(row["png_max_difference_lsb"] for row in rows),
        "png_changed_channels": sum(row["png_changed_channels"] for row in rows),
        "png_changed_channel_fraction": sum(row["png_changed_channels"] for row in rows) / total_elements,
        "quality_metrics_computed": metrics is not None,
    }
    if metrics is not None:
        averages = {
            form: {key: float(np.mean([row[f"{form}_{key}"] for row in rows])) for key in METRICS}
            for form in ("original", "slim")
        }
        summary["metrics"] = averages
        summary["metric_deltas_slim_minus_original"] = {
            key: averages["slim"][key] - averages["original"][key] for key in METRICS
        }
        summary["report_digits"] = args.report_digits
        summary["metrics_equal_at_report_precision"] = {
            key: round(averages["original"][key], args.report_digits) == round(averages["slim"][key], args.report_digits)
            for key in METRICS
        }
    # Detect an accidentally changing source checkpoint before exporting.
    if sha256(checkpoint) != original_sha or (saved_path and sha256(saved_path) != saved_sha):
        raise RuntimeError("A checkpoint changed during verification. Run after training has stopped.")
    verified_checkpoint = None
    if raw_pass:
        (output / "models").mkdir()
        verified_checkpoint = output / "models/model_verified_slim.pkl"
        torch.save({key: value.detach().cpu().clone() for key, value in slim.state_dict().items()}, verified_checkpoint)
    report = {
        "original_checkpoint": str(checkpoint), "original_checkpoint_sha256": original_sha,
        "original_config": str(config_path), "original_config_sha256": sha256(config_path),
        "slim_source": str(saved_path) if saved_path else "original.eval().slim() from this exact checkpoint",
        "saved_slim_checkpoint_sha256": saved_sha, "saved_slim_weight_check": saved_weight_check,
        "verified_slim_checkpoint": str(verified_checkpoint) if verified_checkpoint else None,
        "verified_slim_checkpoint_sha256": sha256(verified_checkpoint) if verified_checkpoint else None,
        "split": args.split, "input_dir": str(input_dir), "gt_dir": str(gt_dir),
        "protocol": "FP32 native RGB; no resize/padding/TTA; clamp; x255 uint8 truncation; PNG save/reload; per-image mean",
        "params": counts, "torch": torch.__version__, "device": str(device),
        "metric_source": str(metric_source) if metric_source else None,
        "metric_source_sha256": sha256(metric_source) if metric_source else None,
        "model_source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in sorted((ROOT / "model").rglob("*.py"))},
        "summary": summary,
    }
    (output / "verification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("\n================ original / slim verification ================")
    print(f"Raw numerical tolerance : {'PASS' if raw_pass else 'FAIL'} (rtol={args.rtol:g}, atol={args.atol:g})")
    print(f"Raw maximum abs error   : {summary['raw_max_abs']:.10g}")
    print(f"Raw mean abs error      : {summary['raw_mean_abs']:.10g}")
    print(f"PNG identical images    : {summary['png_identical_images']}/{len(rows)}")
    print(f"PNG max difference      : {summary['png_max_difference_lsb']} / 255")
    print(f"PNG changed channels    : {summary['png_changed_channel_fraction']:.8%}")
    if metrics is not None:
        print(f"{'Metric':<10} {'original':>16} {'slim':>16} {'slim-original':>16} {'same rounding':>15}")
        for key in METRICS:
            print(f"{key.upper():<10} {averages['original'][key]:>16.10f} {averages['slim'][key]:>16.10f} "
                  f"{summary['metric_deltas_slim_minus_original'][key]:>+16.10f} "
                  f"{str(summary['metrics_equal_at_report_precision'][key]):>15}")
        print(f"same rounding compares dataset means at {args.report_digits} decimal places; it is not the raw numerical test.")
    else:
        print("PSNR/SSIM/LPIPS were NOT evaluated (--outputs-only).")
    print(f"Report: {output / 'verification_report.json'}")
    print(f"Per-image CSV: {output / 'per_image.csv'}")
    if verified_checkpoint:
        print(f"Numerically verified slim checkpoint: {verified_checkpoint}")
        if device.type == "cuda":
            command = [
                sys.executable, "-u", "/home/yyl/CV1/A2/benchmark.py",
                "--repo-root", str(ROOT), "--adapter", str(ROOT / "adapter_efficiency.py"),
                "--method", "FGDPA9B_slim", "--ckpt", str(verified_checkpoint),
                "--adapter-kwargs", json.dumps({"model_form": "slim"}),
                "--device", str(device), "--batch-size", "1", "--height", "256", "--width", "256",
                "--precision", "fp32", "--warmup", "50", "--iters", "200", "--repeats", "3",
                "--flops-convention", "macs", "--output-csv", "/home/yyl/CV1/A2/efficiency_results.csv",
                "--output-json", str(output / "efficiency_slim_256.json"),
            ]
            print("\nSeparate 256x256 efficiency benchmark command:\n" + shlex.join(command))
    else:
        print("No verified slim checkpoint was exported because the numerical check failed.")
    return 0 if raw_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
