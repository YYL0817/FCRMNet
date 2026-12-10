import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import argparse
from collections.abc import Mapping
from copy import deepcopy
import csv
from datetime import datetime
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import yaml
from tqdm import tqdm


ROOT = Path.cwd().resolve()
METRICS = ("psnr", "ssim", "lpips")


def load_evaluator():
    folder = ROOT / "FGDPA_multicheckpoint_eval"
    source = folder / "eval_fgdpa_multicheckpoint.py"

    manifest = json.loads(
        (folder / "manifest.json").read_text(encoding="utf-8")
    )
    raw = source.read_bytes()

    if hashlib.sha256(raw).hexdigest() != manifest[source.name]:
        raise RuntimeError("已有统一评测脚本校验失败")

    spec = importlib.util.spec_from_file_location(
        "fgdpa_existing_eval_for_diagnostic", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pair_outputs(net, image):
    """同一权重，临时关闭颜色头输出；不修改模型参数。"""
    captured = {}
    mode = {"enabled": True}

    def hook(module, arguments, output):
        if mode["enabled"]:
            captured["residual"] = output.detach().clone()
            return output
        return torch.zeros_like(output)

    handle = net.color_head.register_forward_hook(hook)

    try:
        on = net(image)
        mode["enabled"] = False
        off = net(image)
    finally:
        handle.remove()

    residual = captured["residual"]
    torch.testing.assert_close(
        on, off + residual, rtol=1e-6, atol=2e-7
    )
    return on, off, residual


def score_png(prediction, destination, gt, metrics, evaluator, device):
    # 与已有统一评测完全相同：clamp、uint8截断、保存并重读PNG。
    pixels = (
        prediction.clamp(0, 1)[0]
        .mul(255.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    Image.fromarray(pixels).save(destination)

    reloaded = evaluator.load_tensor(
        destination, device, resize=False
    )
    rows = list(metrics.batch(reloaded, gt))

    if len(rows) != 1 or not isinstance(rows[0], Mapping):
        raise RuntimeError("原指标类 batch 返回格式不符合预期")

    scores = {key: float(rows[0][key]) for key in METRICS}

    if not all(np.isfinite(value) for value in scores.values()):
        raise RuntimeError(f"发现非有限指标：{scores}")

    return scores


def residual_statistics(residual, on, off):
    value = residual.detach().float()
    signed = value.mean(dim=(0, 2, 3)).cpu().tolist()
    absolute = value.abs().mean(dim=(0, 2, 3)).cpu().tolist()

    result = {
        "residual_mean_abs": value.abs().mean().item(),
        "residual_rms": value.square().mean().sqrt().item(),
        "residual_max_abs": value.abs().max().item(),
        "clamped_change_mean_abs": (
            on.clamp(0, 1) - off.clamp(0, 1)
        ).abs().mean().item(),
        "on_out_of_range_fraction": (
            (on < 0) | (on > 1)
        ).float().mean().item(),
        "off_out_of_range_fraction": (
            (off < 0) | (off > 1)
        ).float().mean().item(),
    }

    for channel, value in zip("rgb", signed):
        result[f"residual_{channel}_signed_mean"] = float(value)

    for channel, value in zip("rgb", absolute):
        result[f"residual_{channel}_mean_abs"] = float(value)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", default=None)
    args = parser.parse_args()

    if args.selection:
        selection_path = Path(args.selection).expanduser().resolve()
    else:
        choices = sorted(
            (ROOT / "eval_results").glob(
                "*FGDPA9_UIEB_RGB_NCM_val_256png_*/"
                "validation_selection.json"
            )
        )
        if not choices:
            raise RuntimeError("没有找到FGDPA9的256PNG验证选择记录")
        selection_path = choices[-1].resolve()

    selection = json.loads(
        selection_path.read_text(encoding="utf-8")
    )

    if selection.get("split") != "val":
        raise RuntimeError("必须使用验证集选择记录")

    evaluator = load_evaluator()

    if selection["protocol"] != evaluator.PROTOCOL:
        raise RuntimeError("评测协议与原验证记录不一致")

    if (
        selection["implementation_sha256"]
        != evaluator.implementation_hash()
    ):
        raise RuntimeError("模型或指标代码已变化，请核对原验证记录")

    experiment = Path(selection["experiment"]).resolve()

    if experiment.parent != ROOT / "experiments":
        raise RuntimeError("选择记录不属于当前项目")

    config = yaml.safe_load(
        (experiment / "config.yaml").read_text(encoding="utf-8")
    )

    if config["model"].get("variant") != "uie_smfa_rela_ncm":
        raise RuntimeError("选择记录不是带颜色残差头的FGDPA9")

    weights = evaluator.checkpoint_paths(experiment)
    before_hashes = {
        key: evaluator.sha256(path)
        for key, path in weights.items()
    }

    if before_hashes != selection["checkpoint_sha256"]:
        raise RuntimeError("权重集合或文件内容已改变")

    primary = selection["primary_checkpoint_key"]
    expected = selection["results"][primary]
    weight = weights[primary]

    if weight.resolve() != Path(expected["checkpoint"]).resolve():
        raise RuntimeError("主权重路径不匹配")

    section = config["train"]
    inp_dir = Path(section["valid_inp"])
    gt_dir = Path(section["valid_gt"])

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted(
        path for path in inp_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )

    if not files or len({path.stem for path in files}) != len(files):
        raise RuntimeError("验证图片列表为空或存在同名图片")

    for path in files:
        if not (gt_dir / path.name).is_file():
            raise FileNotFoundError(f"缺少GT：{path.name}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用，请激活FGDPA环境")

    device = torch.device("cuda")
    seed = int(section.get("seed", 3407))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    classes = [
        cls
        for _, cls in inspect.getmembers(
            evaluator.metric_module, inspect.isclass
        )
        if cls.__module__ == evaluator.metric_module.__name__
        and callable(getattr(cls, "batch", None))
    ]

    if len(classes) != 1:
        raise RuntimeError("无法唯一确定原指标类")

    metrics = classes[0](device=device)

    model_config = deepcopy(config)
    model_config["model"].update(
        type="original",
        pretrained=False,
        need_slim=False,
    )

    net = evaluator.import_model(
        SimpleNamespace(
            config=model_config,
            device=device,
            model_task="uie",
        )
    )

    state, identity = evaluator.state_and_hash(weight)

    if identity != expected["state_sha256"]:
        raise RuntimeError("主权重张量校验不一致")

    net.load_state_dict(state, strict=True)
    del state
    net.eval()

    if not hasattr(net, "color_head"):
        raise RuntimeError("模型缺少color_head")

    output = ROOT / "eval_results" / (
        "FGDPA9_color_diagnostic_val_256png_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "color_on").mkdir()
    (output / "color_off").mkdir()

    print(f"选择记录：{selection_path}")
    print(f"实验：{experiment}")
    print(f"主权重：{primary}，epoch {expected.get('epoch')}")
    print(f"数据：val，{len(files)}张，256x256 PNG")
    print(f"输出：{output}", flush=True)

    per_image = []

    with torch.no_grad():
        for path in tqdm(files, desc="val:color_on/off", ncols=90):
            image = evaluator.load_tensor(path, device)
            gt = evaluator.load_tensor(gt_dir / path.name, device)

            on, off, residual = pair_outputs(net, image)
            row = {"image": path.name}

            for label, prediction in (("on", on), ("off", off)):
                scores = score_png(
                    prediction,
                    output / ("color_" + label) / (path.stem + ".png"),
                    gt,
                    metrics,
                    evaluator,
                    device,
                )
                row.update({
                    label + "_" + key: value
                    for key, value in scores.items()
                })

            row.update({
                "delta_" + key: row["on_" + key] - row["off_" + key]
                for key in METRICS
            })
            row.update(residual_statistics(residual, on, off))
            per_image.append(row)

    after_hashes = {
        key: evaluator.sha256(path)
        for key, path in weights.items()
    }
    if after_hashes != before_hashes:
        raise RuntimeError("诊断期间权重文件发生变化")

    means = {
        label: {
            key: float(np.mean([
                row[label + "_" + key] for row in per_image
            ]))
            for key in METRICS
        }
        for label in ("on", "off")
    }

    tolerances = {"psnr": 1e-4, "ssim": 2e-6, "lpips": 2e-6}
    differences = {
        key: means["on"][key] - float(expected["metrics"][key])
        for key in METRICS
    }
    reproduction = all(
        abs(differences[key]) <= tolerances[key]
        for key in METRICS
    )

    counts = {}
    for key in METRICS:
        sign = -1 if key == "lpips" else 1
        values = np.asarray([
            row["delta_" + key] * sign for row in per_image
        ])
        counts[key] = {
            "improved": int((values > 1e-6).sum()),
            "worse": int((values < -1e-6).sum()),
            "tie": int((np.abs(values) <= 1e-6).sum()),
        }

    delta_means = {
        key: means["on"][key] - means["off"][key]
        for key in METRICS
    }

    with (output / "per_image.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(per_image[0])
        )
        writer.writeheader()
        writer.writerows(per_image)

    report = {
        "experiment": str(experiment),
        "selection": str(selection_path),
        "split": "val",
        "checkpoint": str(weight),
        "epoch": expected.get("epoch"),
        "state_sha256": identity,
        "protocol": evaluator.PROTOCOL,
        "metrics": means,
        "delta_on_minus_off": delta_means,
        "on_matches_previous_validation": reproduction,
        "on_minus_previous": differences,
        "counts_on_vs_off": counts,
        "gamma_rgb": (
            net.color_head.gamma.detach().cpu().flatten().tolist()
        ),
        "residual_mean_abs": float(np.mean([
            row["residual_mean_abs"] for row in per_image
        ])),
        "residual_global_rms": float(np.sqrt(np.mean([
            row["residual_rms"] ** 2 for row in per_image
        ]))),
        "residual_max_abs": max(
            row["residual_max_abs"] for row in per_image
        ),
        "note": (
            "Same trained FGDPA9 with color branch disabled only "
            "at inference; not retrained ablation."
        ),
    }

    (output / "diagnostic_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== val：256x256 PNG，颜色残差依赖诊断 =====")
    print(f"{'Mode':<14} {'PSNR':>11} {'SSIM':>11} {'LPIPS':>11}")

    for label in ("on", "off"):
        values = means[label]
        print(
            f"{'color_' + label:<14} "
            f"{values['psnr']:>11.6f} "
            f"{values['ssim']:>11.6f} "
            f"{values['lpips']:>11.6f}"
        )

    print(
        f"{'on-off':<14} "
        f"{delta_means['psnr']:>+11.6f} "
        f"{delta_means['ssim']:>+11.6f} "
        f"{delta_means['lpips']:>+11.6f}"
    )

    print(
        "开启分支复现原验证结果："
        + ("PASS" if reproduction else "FAIL")
    )
    print(f"RGB gamma：{report['gamma_rgb']}")
    print(
        "修正幅度（归一化RGB）："
        f"mean_abs={report['residual_mean_abs']:.6f}，"
        f"RMS={report['residual_global_rms']:.6f}，"
        f"max_abs={report['residual_max_abs']:.6f}"
    )

    for key, values in counts.items():
        print(
            f"{key}: 开启后改善 {values['improved']} / "
            f"变差 {values['worse']} / 持平 {values['tie']}"
        )

    print("开启后PSNR变化最差的5张：")
    for row in sorted(
        per_image, key=lambda item: item["delta_psnr"]
    )[:5]:
        print(
            f"  {row['image']}: "
            f"dPSNR={row['delta_psnr']:+.6f}，"
            f"修正mean_abs={row['residual_mean_abs']:.6f}"
        )

    print(f"逐图记录：{output / 'per_image.csv'}")
    print(f"汇总：{output / 'diagnostic_summary.json'}")

    if not reproduction:
        raise RuntimeError(
            f"开启分支未复现原验证结果，差异：{differences}"
        )

    print("诊断完成，未训练、未修改或保存权重。")
    print("关闭分支结果不是独立训练消融，也不是FGDPA8B。")


if __name__ == "__main__":
    main()