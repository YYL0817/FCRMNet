"""Install UIEB NoSMFA / NoRELA ablations into the existing FGDPA9B project.

This file is self-contained after build: it embeds every new Python file.
It does not train, load checkpoints, or edit dataset images.
"""
import ast
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import yaml

PAYLOADS = {
    'model/uie_ncm_ablation.py': r'''"""Controlled removals from the bounded FGDPA9B model.

Initialize the full parent first, then remove exactly one module. This keeps
all retained initial weights and the post-initialization sampling RNG intact.
"""
import torch

from .uie_ncm import FGDPA9Net, FGDPA9NetS
from .utils import MBRConv1, MBRConv3, MBRConv5


def _configure(net, ablation):
    if ablation not in ("no_smfa", "no_rela"):
        raise ValueError("ablation must be no_smfa or no_rela")
    net.ablation = ablation
    delattr(net, "refine" if ablation == "no_smfa" else "rela")


def _forward(net, image):
    feat = net.body(net.head(image))
    feat = net._fgdra_attention(feat) * feat
    if net.ablation != "no_rela":
        feat = net.rela(feat)
    if net.ablation != "no_smfa":
        feat = net.refine(feat, image)
    return net.tail(feat) + net.color_head(feat, image)


class FGDPA9BAblationNet(FGDPA9Net):
    def __init__(self, *args, ablation, **kwargs):
        if ablation not in ("no_smfa", "no_rela"):
            raise ValueError("Unknown ablation")
        super().__init__(*args, **kwargs)
        _configure(self, ablation)

    def forward(self, image):
        return _forward(self, image)

    @torch.no_grad()
    def slim(self):
        if self.training:
            raise RuntimeError("Call net.eval() before net.slim()")
        parameter = next(self.parameters())
        devices = []
        if parameter.device.type == "cuda":
            devices = [parameter.device.index
                       if parameter.device.index is not None
                       else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            slim = FGDPA9BAblationNetS(
                channels=self.channels,
                fft_size=self.fft_size,
                ablation=self.ablation,
                **self.refine_options,
                **self.rela_options,
                **self.color_options,
            ).to(device=parameter.device, dtype=parameter.dtype)
            source, target = self.state_dict(), slim.state_dict()
            filled = set()
            for key in target:
                if key in source and source[key].shape == target[key].shape:
                    target[key] = source[key].detach().clone()
                    filled.add(key)
            for name, module in self.named_modules():
                if isinstance(module, (MBRConv1, MBRConv3, MBRConv5)):
                    weight_key, bias_key = name + ".weight", name + ".bias"
                    if weight_key in target:
                        weight, bias = module.slim()
                        target[weight_key] = weight.detach().clone()
                        target[bias_key] = (
                            bias.detach().clone() if bias is not None
                            else torch.zeros_like(target[bias_key])
                        )
                        filled.update((weight_key, bias_key))
            missing = set(target) - filled
            if missing:
                raise RuntimeError(f"Unconverted inference weights: {sorted(missing)}")
            slim.load_state_dict(target, strict=True)
        return slim.eval()


class FGDPA9BAblationNetS(FGDPA9NetS):
    def __init__(self, *args, ablation, **kwargs):
        if ablation not in ("no_smfa", "no_rela"):
            raise ValueError("Unknown ablation")
        super().__init__(*args, **kwargs)
        _configure(self, ablation)

    def forward(self, image):
        return _forward(self, image)
''',
    'check_fgdpa9b_ablations.py': r'''"""Preflight only: no optimizer steps, test scoring or checkpoint writes."""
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
''',
    'run_fgdpa9b_ablation_queue.py': r'''"""Run preflight, then NoSMFA and NoRELA sequentially on the selected GPU."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import fcntl
import hashlib
import json
from datetime import datetime
from pathlib import Path
import re
import subprocess
import sys

import yaml


def verify_code(root, record):
    for section in ("preserved_sha256", "installed_sha256"):
        for name, expected in record[section].items():
            actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError("本轮代码或配置已改变：" + name)


def experiments(root, config):
    result = []
    for path in (root / "experiments").glob("*/config.yaml"):
        saved = yaml.safe_load(path.read_text()) or {}
        if saved.get("exp_name") in (config["exp_name"], "train_" + config["exp_name"]):
            normalized = dict(saved)
            normalized["exp_name"] = config["exp_name"]
            if normalized != config:
                raise RuntimeError("同名实验配置不同：" + str(path))
            result.append(path.parent)
    return result


def completed(directory, config):
    path = directory / "logger.log"
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    epochs = [int(v) for v in re.findall(r"\bepoch:\s*(\d+)\s*,\s*training loss:", text)]
    if "training done" not in text or not epochs or max(epochs) != int(config["train"]["epoch"]):
        return False
    for key in ("psnr", "ssim", "lpips", "balanced"):
        if not (directory / "models" / f"model_best_{key}.pkl").is_file():
            return False
        if config["train"].get("save_slim", False):
            if not (directory / "models" / f"model_best_{key}_slim.pkl").is_file():
                return False
    return True


def main():
    root = Path.cwd().resolve()
    if root.name != "FGDPA9B":
        raise RuntimeError("请在FGDPA9B中启动队列")
    logs = root / "train_logs"
    logs.mkdir(exist_ok=True)
    lock = (logs / "fgdpa9b_ablation_queue.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("已经有一条消融队列运行，未重复启动")

    record = json.loads((root / "fgdpa9b_ablations_control.json").read_text())
    verify_code(root, record)
    print("先检查两组；检查通过后依次训练NoSMFA、NoRELA。", flush=True)
    subprocess.run([sys.executable, "-u", "check_fgdpa9b_ablations.py"], cwd=root, check=True)

    status = {"started_at": datetime.now().isoformat(), "stages": []}
    status_path = logs / (
        "fgdpa9b_ablation_status_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"
    )
    print("队列状态记录：", status_path, flush=True)
    for index, filename in enumerate((
        "config/uieb_9b_no_smfa_metrics.yaml",
        "config/uieb_9b_no_rela_metrics.yaml",
    ), 1):
        verify_code(root, record)
        config = yaml.safe_load((root / filename).read_text())
        existing = experiments(root, config)
        if len(existing) > 1:
            raise RuntimeError("同名实验不唯一，停止队列：" + repr(existing))
        if existing:
            directory = existing[0]
            if not completed(directory, config):
                raise RuntimeError("发现未完成实验；停止以避免重复从头训练：" + str(directory))
            print(f"[{index}/2] 已完成，沿用：{directory}", flush=True)
        else:
            print(f"\n[{index}/2] 开始从头训练：{config['exp_name']}，{datetime.now().isoformat()}", flush=True)
            command = [sys.executable, "-u", "main.py", "-task", "train",
                       "-model_task", "uie", "-device", "cuda", "-config", filename]
            result = subprocess.run(command, cwd=root)
            if result.returncode != 0:
                raise RuntimeError(f"第{index}组退出码{result.returncode}，后续训练未启动")
            saved = experiments(root, config)
            if len(saved) != 1 or not completed(saved[0], config):
                raise RuntimeError("训练未满足完整轮次、完成日志和四类权重检查；队列停止")
            directory = saved[0]
            print(f"[{index}/2] 完整训练完成：{directory}", flush=True)
        status["stages"].append({"config": filename, "experiment": str(directory),
                                 "completed_at": datetime.now().isoformat()})
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n两组均已完成。后续使用原分辨率PNG验证和测试。", flush=True)


if __name__ == "__main__":
    main()
''',
}


BRANCH = '''    elif variant == "fgdpa9b_ablation":
        cls = FGDPA9BAblationNet if model_type == "original" else FGDPA9BAblationNetS
        kwargs.update({
            "context_stride": cfg.get("context_stride", 8),
            "use_color_condition": cfg.get("use_color_condition", True),
            "use_detail_gate": cfg.get("use_detail_gate", True),
            "rela_kernel_size": cfg.get("rela_kernel_size", 5),
            "rela_init_scale": cfg.get("rela_init_scale", 1e-3),
            "rela_eps": cfg.get("rela_eps", 1e-6),
            "rela_position": cfg.get("rela_position", "post_attention"),
            "ncm_embed_dim": cfg.get("ncm_embed_dim", 8),
            "ncm_init_scale": cfg.get("ncm_init_scale", 1e-3),
            "ablation": cfg["ablation"],
        })
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, data):
    fd, name = tempfile.mkstemp(prefix="ablation_write_", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    root = Path.cwd().resolve()
    if root.name != "FGDPA9B":
        raise SystemExit("请先 cd /home/yyl/CV1/A/FGDPA9B")
    control_path = root / "fgdpa9b_ablations_control.json"
    if control_path.exists():
        installed = json.loads(control_path.read_text())
        for section in ("preserved_sha256", "installed_sha256"):
            for name, expected in installed[section].items():
                if sha(root / name) != expected:
                    raise RuntimeError("此前安装文件已变化，未覆盖：" + name)
        print("本轮消融已经安装且校验一致，可直接启动队列。")
        return

    parent_record = json.loads((root / "fgdpa9b_control.json").read_text())
    parent_hashes = {**parent_record["preserved_code_sha256"],
                     **parent_record["installed_sha256"]}
    for name, expected in parent_hashes.items():
        if name.startswith("model/") or name in (
            "main.py", "multi_metrics_train.py", "option.py", "loss.py"
        ) or name.startswith("loss/"):
            if sha(root / name) != expected:
                raise RuntimeError("FGDPA9B模型或训练代码已改变，未安装：" + name)
    color_source = (root / "model/uie_ncm.py").read_text()
    if "return limit * torch.tanh(delta / limit)" not in color_source:
        raise RuntimeError("当前颜色头不是FGDPA9B有界版本")

    references = []
    for path in (root / "experiments").glob("*/config.yaml"):
        cfg = yaml.safe_load(path.read_text()) or {}
        if cfg.get("exp_name") not in (
            "FGDPA9B_UIEB_RGB_NCM_BOUND005", "train_FGDPA9B_UIEB_RGB_NCM_BOUND005"
        ):
            continue
        if any((path.parent / "models" / name).is_file()
               for name in ("model_best_psnr.pkl", "model_best.pkl")):
            references.append((path, cfg))
    if len(references) != 1:
        raise RuntimeError("已训练的FGDPA9B UIEB参考实验不唯一：" + repr([str(p) for p, _ in references]))
    reference_path, reference = references[0]
    model, train = reference["model"], reference["train"]
    assert model["variant"] == "uie_smfa_rela_ncm" and model["type"] == "original"
    assert model["channels"] == 12 and model["rela_position"] == "post_attention"
    assert model.get("rela_use_global", True) is True
    assert not model.get("pretrained", False) and not model.get("need_slim", False)
    assert not train.get("warmup", False) and train.get("save_slim") is True
    for key, expected in (("epoch", 1000), ("batch_size", 4), ("seed", 3407), ("num_workers", 0)):
        assert int(train[key]) == expected, key
    assert float(train["lr"]) == .001
    data = reference.get("data") or {}
    assert data.get("resize") is None and not data.get("full_image", False)
    dataset = Path("/home/yyl/CV1/AWWE/WWE-UIE-main/datasets/UIEB")
    for section, key, relative in (
        ("train", "train_inp", "train/input"), ("train", "train_gt", "train/GT"),
        ("train", "valid_inp", "val/input"), ("train", "valid_gt", "val/GT"),
        ("test", "test_inp", "test/input"), ("test", "test_gt", "test/GT"),
    ):
        assert Path(reference[section][key]).resolve() == (dataset / relative).resolve(), key

    factory_path = root / "model/__init__.py"
    if factory_path.is_symlink():
        raise RuntimeError("模型入口为符号链接，未修改")
    old_factory = factory_path.read_bytes()
    factory = old_factory.decode("utf-8")
    import_anchor = "from .uie_ncm import FGDPA9Net, FGDPA9NetS"
    branch_anchor = '    elif variant == "uie_smfa_rela_ncm":'
    if factory.count(import_anchor) != 1 or factory.count(branch_anchor) != 1:
        raise RuntimeError("模型入口格式与参考版本不同，未修改")
    factory = factory.replace(import_anchor, import_anchor +
        "\nfrom .uie_ncm_ablation import FGDPA9BAblationNet, FGDPA9BAblationNetS", 1)
    factory = factory.replace(branch_anchor, BRANCH + branch_anchor, 1)
    ast.parse(factory)
    updates = {name: text.encode("utf-8") for name, text in PAYLOADS.items()}
    updates["model/__init__.py"] = factory.encode("utf-8")
    for mode, title, filename in (
        ("no_smfa", "FGDPA9B_UIEB_NoSMFA", "config/uieb_9b_no_smfa_metrics.yaml"),
        ("no_rela", "FGDPA9B_UIEB_NoRELA", "config/uieb_9b_no_rela_metrics.yaml"),
    ):
        cfg = deepcopy(reference)
        cfg["exp_name"] = title
        cfg["model"].update(variant="fgdpa9b_ablation", ablation=mode)
        updates[filename] = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False).encode("utf-8")
    for name, content in updates.items():
        if name.endswith(".py"):
            ast.parse(content.decode("utf-8"), filename=name)
        if name != "model/__init__.py" and ((root / name).exists() or (root / name).is_symlink()):
            raise RuntimeError("目标文件已存在，未覆盖：" + name)

    paths = set()
    for folder in ("model", "data", "loss"):
        paths.update(p.relative_to(root) for p in (root / folder).rglob("*.py"))
    paths.update(Path(name) for name in ("main.py", "multi_metrics_train.py", "option.py", "loss.py", "logger.py")
                 if (root / name).is_file())
    paths.discard(Path("model/__init__.py"))
    preserved = {str(p): sha(root / p) for p in sorted(paths)}
    backup = root / "fgdpa9b_backups" / ("ablations_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    backup.mkdir(parents=True)
    (backup / "model_init_before.py").write_bytes(old_factory)
    shutil.copy2(reference_path, backup / "reference_UIEB_config.yaml")
    written = []
    try:
        for name, content in updates.items():
            atomic_write(root / name, content)
            written.append(name)
        for name, expected in preserved.items():
            if sha(root / name) != expected:
                raise RuntimeError("保留文件发生变化：" + name)
        record = {
            "created_at": datetime.now().isoformat(), "root": str(root), "backup": str(backup),
            "reference_config": str(reference_path.resolve()), "reference_config_sha256": sha(reference_path),
            "preserved_sha256": preserved,
            "installed_sha256": {name: sha(root / name) for name in updates},
            "stages": ["no_smfa", "no_rela"],
            "training_protocol": "UIEB crop256; native validation; fixed Adam lr=.001; B4; seed3407; 1000 epochs",
        }
        atomic_write(control_path, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    except BaseException:
        if "model/__init__.py" in written:
            atomic_write(factory_path, old_factory)
        for name in written:
            if name != "model/__init__.py":
                (root / name).unlink(missing_ok=True)
        control_path.unlink(missing_ok=True)
        raise
    print("两组消融已安装在现有FGDPA9B中。")
    print("参考：", reference_path.parent)
    print("第1组：NoSMFA，训练参数63619；第2组：NoRELA，训练参数63767。")
    print("继承完整父模型初始化后仅删除对应模块；两组均保留±0.05颜色残差。")
    print("原主干、颜色头、训练循环、损失和数据文件校验一致。")
    print("模型入口备份：", backup)
    print("未读取权重、未开始训练。本轮检查入口：check_fgdpa9b_ablations.py")
    print("队列：python -u run_fgdpa9b_ablation_queue.py")


if __name__ == "__main__":
    main()
