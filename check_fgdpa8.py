"""Read-only FGDPA8 preflight; does not train or save any checkpoint."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import argparse
import gc
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from model import import_model
from model.uie_smfa import FGDPA1Net
from model.uie_rela import FGDPA8Net, FGDPA8NetS
from model.utils import FST, FSTS


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_original_fst(device):
    x = torch.linspace(-2, 2, 2 * 12 * 3 * 5, device=device)
    x = x.reshape(2, 12, 3, 5)
    for cls in (FST, FSTS):
        block = cls(nn.Identity(), 12).to(device)
        with torch.no_grad():
            block.weight1.fill_(0.7)
            block.weight2.fill_(-0.3)
            block.bias.fill_(0.2)
            expected = (block.weight1 * x) * (block.weight2 * x) + block.bias
            torch.testing.assert_close(block(x), expected, rtol=1e-6, atol=1e-7)
    print("FST / FSTS 原版平方公式：PASS", flush=True)


def check_reference(block, device):
    # Independent dense N x N reference, only for tiny synthetic inputs.
    raw = [torch.randn(2, 12, 3, 5, device=device, dtype=torch.float64)
           for _ in range(3)]
    fast_inputs = [x.clone().requires_grad_() for x in raw]
    reference_inputs = [x.clone().requires_grad_() for x in raw]
    fast = block.global_context(*fast_inputs)
    q, k, v = reference_inputs
    b, c, h, w = q.shape
    q = (F.elu(q) + 1).flatten(2).transpose(1, 2)
    k = (F.elu(k) + 1).flatten(2).transpose(1, 2)
    v = v.flatten(2).transpose(1, 2)
    score = torch.bmm(q, k.transpose(1, 2)) / (h * w)
    weights = score / score.sum(dim=-1, keepdim=True).clamp_min(block.eps)
    reference = torch.bmm(weights, v).transpose(1, 2).reshape(b, c, h, w)
    torch.testing.assert_close(fast, reference, rtol=1e-9, atol=1e-10)
    probe = torch.randn_like(fast)
    fast_grad = torch.autograd.grad((fast * probe).sum(), fast_inputs)
    reference_grad = torch.autograd.grad(
        (reference * probe).sum(), reference_inputs
    )
    for actual, expected in zip(fast_grad, reference_grad):
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)

    with torch.no_grad():
        tiled = block.global_context(*[x.repeat(1, 1, 2, 3) for x in raw])
        original = block.global_context(*raw).repeat(1, 1, 2, 3)
        torch.testing.assert_close(tiled, original, rtol=1e-9, atol=1e-10)
        gamma = block.gamma.detach().clone()
        try:
            block.gamma.zero_()
            feat = torch.randn(2, 12, 7, 9, device=device)
            assert torch.equal(block(feat), feat), "零 gamma 未恢复恒等映射"
        finally:
            block.gamma.copy_(gamma)
    print("RELA：独立稠密参考的数值与梯度检查 PASS", flush=True)
    print("全局均值聚合重复 token 检查、零残差恒等检查：PASS", flush=True)


def matching_input_path(config, override):
    if override:
        return Path(override).expanduser()
    values = []
    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get("valid_inp"), str):
                values.append(value["valid_inp"])
            for child in value.values():
                visit(child)
    visit(config)
    paths = sorted(set(values))
    if len(paths) != 1:
        raise RuntimeError("无法唯一确定 valid_inp，请传入 --valid-inp 路径")
    return Path(paths[0]).expanduser()


def largest_validation_image(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"验证输入目录不存在：{folder}")
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    largest = None
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        with Image.open(path) as image:
            width, height = image.size
        candidate = (width * height, width, height, path)
        if largest is None or candidate[0] > largest[0]:
            largest = candidate
    if largest is None:
        raise RuntimeError(f"验证目录内没有可用图片：{folder}")
    return largest


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/uieb_rela_metrics.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--valid-inp", default=None)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg = config["model"]
    if cfg.get("variant") != "uie_smfa_rela":
        raise ValueError("检查配置必须选择 variant: uie_smfa_rela")
    if cfg.get("type") != "original" or cfg.get("need_slim", False):
        raise ValueError("检查配置必须选择 original / need_slim: false")
    if cfg.get("pretrained", False):
        raise ValueError("首轮结构对照必须 pretrained: false")
    if int(cfg["channels"]) != 12:
        raise ValueError("本次对照固定 channels: 12")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；请确认已激活 FGDPA 环境")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    seed = int(config.get("train", {}).get("seed", 3407))
    seed_everything(seed)
    if device.type == "cuda":
        torch.empty(1, device=device)  # initialize device before RNG checks
    check_original_fst(device)

    common = {
        "channels": int(cfg["channels"]),
        "rep_scale": cfg["rep_scale"],
        "fft_size": cfg.get("fft_size", 32),
        "context_stride": cfg.get("context_stride", 8),
        "use_color_condition": cfg.get("use_color_condition", True),
        "use_detail_gate": cfg.get("use_detail_gate", True),
    }
    seed_everything(seed)
    baseline = FGDPA1Net(**common).to(device)
    baseline_rng = torch.get_rng_state().clone()
    seed_everything(seed)
    net = import_model(SimpleNamespace(config=config, device=device))
    assert isinstance(net, FGDPA8Net), type(net)
    expected_position = cfg.get("rela_position", "pre_attention")
    assert net.rela_position == expected_position
    print(f"RELA 位置：{net.rela_position}", flush=True)
    assert torch.equal(baseline_rng, torch.get_rng_state()), "初始化改变了采样 RNG"
    actual = net.state_dict()
    for name, expected in baseline.state_dict().items():
        assert name in actual and torch.equal(actual[name], expected), name
    added = count_parameters(net.rela)
    assert count_parameters(net) - count_parameters(baseline) == added
    assert added == 972, f"默认 C12 RELA 参数应为 972，实际 {added}"
    print("原主干 / UIESMFA 初始化一致、采样 RNG 保留：PASS", flush=True)
    print(f"模型：{type(net).__name__}；通道数：{cfg['channels']}", flush=True)
    print(f"训练参数：{count_parameters(net)}；新增模块参数：{added}", flush=True)
    del baseline, actual
    check_reference(net.rela, device)

    # Batch size TWO is required by the existing pooled 1x1 BatchNorm.
    # 64x96 avoids changing the baseline's FFT-resize backward behavior.
    net.train()
    execution_order = []
    hooks = [
        net.rela.register_forward_pre_hook(
            lambda module, args: execution_order.append("rela")
        ),
        net.fgdra_fca.register_forward_pre_hook(
            lambda module, args: execution_order.append("attention")
        ),
    ]
    expected_order = (
        ["rela", "attention"] if expected_position == "pre_attention"
        else ["attention", "rela"]
    )
    inp = torch.rand(2, 3, 64, 96, device=device)
    target = torch.rand_like(inp)
    outputs, gradients = [], []
    for _ in range(2):
        net.zero_grad(set_to_none=True)
        execution_order.clear()
        out = net(inp)
        assert execution_order == expected_order, execution_order
        assert out.shape == target.shape and torch.isfinite(out).all()
        loss = (out - target).square().mean()
        loss.backward()
        current = {}
        for name, parameter in net.rela.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"新增参数梯度缺失或非有限：{name}")
            current[name] = parameter.grad.detach().clone()
        outputs.append(out.detach().clone())
        gradients.append(current)
    assert torch.equal(outputs[0], outputs[1]), "两次前向结果不一致"
    for name in gradients[0]:
        assert torch.equal(gradients[0][name], gradients[1][name]), name
    net.zero_grad(set_to_none=True)
    del inp, target, out, loss, outputs, gradients, current
    print("确定性设置下 B=2 前向 / 反向、新增参数梯度：PASS", flush=True)

    for hook in hooks:
        hook.remove()
    print(f"实际执行顺序 {expected_order}：PASS", flush=True)
    net.eval()
    rng_before_slim = torch.get_rng_state().clone()
    slim = net.slim()
    assert isinstance(slim, FGDPA8NetS)
    assert slim.rela_position == net.rela_position == expected_position
    assert torch.equal(rng_before_slim, torch.get_rng_state())
    for name, expected in net.rela.state_dict().items():
        assert torch.equal(slim.rela.state_dict()[name], expected), name
    for height, width in ((128, 160), (256, 256), (135, 181)):
        image = torch.rand(1, 3, height, width, device=device)
        with torch.no_grad():
            original = net(image)
            converted = slim(image)
        torch.testing.assert_close(converted, original, rtol=3e-4, atol=3e-5)
        diff = (converted - original).abs()
        print(f"{width}x{height} slim 最大误差：{diff.max().item():.3e}", flush=True)
        del image, original, converted, diff
    print("slim 输出、RELA 全部权重复制、RNG 保留：PASS", flush=True)
    del net
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    folder = matching_input_path(config, args.valid_inp)
    _, width, height, image_path = largest_validation_image(folder)
    with Image.open(image_path) as image:
        array = np.asarray(image.convert("RGB")).copy()
    image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float() / 255
    image = image.to(device)
    del array
    print(f"最大验证图：{image_path.name}，{width}x{height}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.no_grad():
        prediction = slim(image)
    assert prediction.shape == image.shape and torch.isfinite(prediction).all()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 1024 ** 3
        print(f"模型推理峰值 allocated：{peak:.3f} GiB（不含 SSIM / LPIPS）", flush=True)
    print(f"单次检查耗时：{time.perf_counter() - start:.3f} 秒（非正式速度基准）", flush=True)
    print("全部检查通过。未启动正式训练，也未保存检查权重。", flush=True)
    print("下一步需核对 main.py / multi_metrics_train.py 的实际固定学习率与验证入口。", flush=True)


if __name__ == "__main__":
    main()
