"""Preflight only: no optimizer steps, test scoring or checkpoint writes."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from PIL import Image

from data import import_loader
from model import import_model
from model.uie_ncm import RGBResidualMapping


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path.cwd().resolve()
    if root.name != "FGDPA9B":
        raise RuntimeError("Run from FGDPA9B")
    record = json.loads((root / "fgdpa9b_ablations_control.json").read_text())
    for section in ("preserved_sha256", "installed_sha256"):
        for name, expected in record[section].items():
            if sha(root / name) != expected:
                raise RuntimeError("代码或配置已变化：" + name)
    reference_path = Path(record["reference_config"])
    if sha(reference_path) != record["reference_config_sha256"]:
        raise RuntimeError("参考UIEB实验配置已变化")
    reference = yaml.safe_load(reference_path.read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用，请激活FGDPA环境")
    device = torch.device("cuda")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    print("本轮代码、配置和参考UIEB快照：PASS", flush=True)

    for mode, name, expected_count, expected_slim in (
        ("no_smfa", "config/uieb_9b_no_smfa_metrics.yaml", 63619, 10260),
        ("no_rela", "config/uieb_9b_no_rela_metrics.yaml", 63767, 10408),
    ):
        cfg = yaml.safe_load((root / name).read_text())
        expected_model = deepcopy(reference["model"])
        expected_model.update(variant="fgdpa9b_ablation", ablation=mode)
        assert cfg["model"] == expected_model
        for key in set(reference) | set(cfg):
            if key not in ("model", "exp_name"):
                assert cfg.get(key) == reference.get(key), key

        def make(config):
            return import_model(SimpleNamespace(
                config=deepcopy(config), model_task="uie", device=device,
            ))

        seed = int(cfg["train"]["seed"])
        torch.manual_seed(seed)
        full = make(reference).eval()
        full_rng = torch.get_rng_state().clone()
        full_cuda_rng = torch.cuda.get_rng_state().clone()
        torch.manual_seed(seed)
        net = make(cfg).eval()
        assert torch.equal(torch.get_rng_state(), full_rng)
        assert torch.equal(torch.cuda.get_rng_state(), full_cuda_rng)
        source = full.state_dict()
        for key, value in net.state_dict().items():
            assert key in source and torch.equal(value, source[key]), key
        removed = "refine" if mode == "no_smfa" else "rela"
        assert not hasattr(net, removed)
        assert not any(k.startswith(removed + ".") for k in net.state_dict())
        count = sum(p.numel() for p in net.parameters() if p.requires_grad)
        assert count == expected_count, (mode, count)
        del source, full
        print(f"{mode}：保留权重及CPU/CUDA采样RNG一致；训练参数{count}：PASS", flush=True)

        opt = SimpleNamespace(
            task="train", model_task="uie", device="cpu",
            root=str(root), config=deepcopy(cfg),
        )
        train_loader, valid_loader = import_loader(opt)
        assert train_loader.dataset.patch == 256
        assert len(train_loader.dataset) == 712 and len(valid_loader.dataset) == 89
        assert train_loader.batch_size == 4 and valid_loader.batch_size == 1
        for index in (0, len(train_loader.dataset) - 1):
            inp, gt, _ = train_loader.dataset[index]
            assert tuple(inp.shape) == tuple(gt.shape) == (3, 256, 256)
        for index in (0, len(valid_loader.dataset) - 1):
            inp, gt, filename = valid_loader.dataset[index]
            with Image.open(Path(cfg["train"]["valid_inp"]) / filename) as image:
                width, height = image.size
            assert tuple(inp.shape) == tuple(gt.shape) == (3, height, width)
        del train_loader, valid_loader
        print(f"{mode}：256成对随机裁剪 / 原分辨率验证：PASS", flush=True)

        # Exercise backward with B=2 so pooled BatchNorm has sufficient samples.
        net.train()
        image = torch.rand(2, 3, 256, 256, device=device)
        output = net(image)
        assert output.shape == image.shape and torch.isfinite(output).all()
        (output - image).square().mean().backward()
        for name_p, parameter in net.named_parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all(), name_p
            if name_p.startswith(("color_head.", "rela.", "refine.")):
                assert parameter.grad is not None, name_p
        net.zero_grad(set_to_none=True)
        del image, output
        net.eval()
        print(f"{mode}：确定性B=2前向/反向与保留模块梯度：PASS", flush=True)

        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state().clone()
        slim = net.slim()
        assert torch.equal(torch.get_rng_state(), cpu_rng)
        assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
        assert sum(p.numel() for p in slim.parameters()) == expected_slim
        inference_cfg = deepcopy(cfg)
        inference_cfg["model"]["type"] = "re-parameterized"
        loaded = make(inference_cfg).eval()
        loaded.load_state_dict(slim.state_dict(), strict=True)
        with torch.no_grad():
            for height, width in ((128, 160), (256, 256), (135, 181)):
                image = torch.rand(1, 3, height, width, device=device)
                a, b, c = net(image), slim(image), loaded(image)
                torch.testing.assert_close(a, b, rtol=3e-4, atol=3e-5)
                torch.testing.assert_close(b, c, rtol=0, atol=0)
                print(f"{mode}：{width}x{height} slim最大误差={(a-b).abs().max().item():.3e}", flush=True)
        del net, slim, loaded, image, a, b, c
        torch.cuda.empty_cache()

    head = RGBResidualMapping(12, 8).to(device=device, dtype=torch.float64)
    with torch.no_grad():
        head.gamma.fill_(1)
        head.decoder.weight.zero_()
        head.decoder.bias.copy_(torch.tensor([100., -100., 100.], device=device))
        correction = head(
            torch.zeros(1, 12, 3, 5, device=device, dtype=torch.float64),
            torch.zeros(1, 3, 3, 5, device=device, dtype=torch.float64),
        )
        expected = torch.tensor([.05, -.05, .05], device=device, dtype=torch.float64)
        expected = expected.reshape(1, 3, 1, 1).expand_as(correction)
        torch.testing.assert_close(correction, expected, rtol=0, atol=1e-12)
    print("两组均保留最终RGB残差±0.05约束：PASS", flush=True)
    print("全部检查通过；未执行优化器更新，未保存权重。", flush=True)


if __name__ == "__main__":
    main()
