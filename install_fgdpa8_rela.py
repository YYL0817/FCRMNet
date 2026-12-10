
import ast
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from datetime import datetime
import yaml

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=path.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temp = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def main():
    root = Path.cwd().resolve()
    if root.name != "FGDPA8":
        raise SystemExit("请先 cd /home/yyl/CV1/A/FGDPA8，再运行安装脚本。")
    factory_path = root / "model/__init__.py"
    config_source = root / "config/uieb_smfa_metrics.yaml"
    preserved = [root / p for p in (
        "model/uie.py", "model/uie_smfa.py", "model/utils.py",
    )]
    for path in [factory_path, config_source, *preserved]:
        if not path.is_file():
            raise SystemExit(f"缺少源文件，尚未修改项目：{path}")
    previous_factory = factory_path.read_text(encoding="utf-8")
    if "uie_smfa_rela" in previous_factory or "from .uie_rela import" in previous_factory:
        raise SystemExit("RELA 入口已经存在，未重复覆盖。请直接运行 check_fgdpa8.py。")

    import_anchor = "from .uie_smfa import FGDPA1Net, FGDPA1NetS"
    export_anchor = '    "FGDPA1Net", "FGDPA1NetS", "import_model",'
    branch_anchor = '    elif variant == "uie_smfa":'
    for anchor in (import_anchor, export_anchor, branch_anchor):
        if previous_factory.count(anchor) != 1:
            raise SystemExit(f"模型入口与提供的版本不符，尚未修改项目：{anchor}")
    factory = previous_factory.replace(
        import_anchor,
        import_anchor + "\nfrom .uie_rela import FGDPA8Net, FGDPA8NetS",
        1,
    ).replace(
        export_anchor,
        '    "FGDPA1Net", "FGDPA1NetS",\n'
        '    "FGDPA8Net", "FGDPA8NetS", "import_model",',
        1,
    ).replace(branch_anchor, NEW_BRANCH + branch_anchor, 1)

    config = yaml.safe_load(config_source.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise SystemExit("源配置结构不正确，尚未修改项目。")
    model = config["model"]
    if model.get("variant") != "uie_smfa" or int(model.get("channels", 0)) != 12:
        raise SystemExit("源配置必须是 C12 的 uie_smfa，尚未修改项目。")
    if model.get("type") != "original":
        raise SystemExit("源配置必须使用 original 模型，尚未修改项目。")
    config["exp_name"] = "FGDPA8_UIEB_RELA"
    model.update({
        "variant": "uie_smfa_rela",
        "pretrained": False,
        "need_slim": False,
        "rela_kernel_size": 5,
        "rela_init_scale": 1e-3,
        "rela_eps": 1e-6,
    })
    config_text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    outputs = [
        (root / "model/uie_rela.py", MODEL_SOURCE),
        (root / "check_fgdpa8.py", CHECK_SOURCE),
        (root / "config/uieb_rela_metrics.yaml", config_text),
    ]
    for path, _ in outputs:
        if path.exists():
            raise SystemExit(f"目标文件已存在，未覆盖：{path}")
    ast.parse(MODEL_SOURCE)
    ast.parse(CHECK_SOURCE)
    ast.parse(factory)
    before_hashes = {str(p.relative_to(root)): digest(p) for p in preserved}
    backup = root / "fgdpa8_backups" / datetime.now().strftime("rela_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True)
    shutil.copy2(factory_path, backup / "model_init_before_rela.py")
    shutil.copy2(config_source, backup / config_source.name)
    created = []
    try:
        for path, source in outputs:
            atomic_write(path, source)
            created.append(path)
        atomic_write(factory_path, factory)
        after_hashes = {str(p.relative_to(root)): digest(p) for p in preserved}
        if after_hashes != before_hashes:
            raise RuntimeError("原模型文件校验失败")
    except BaseException:
        atomic_write(factory_path, previous_factory)
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    (backup / "manifest.json").write_text(json.dumps({
        "preserved_sha256": before_hashes,
        "source_config": str(config_source.relative_to(root)),
        "new_config": "config/uieb_rela_metrics.yaml",
        "new_variant": "uie_smfa_rela",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RELA 已接入 FGDPA8；原 FGDPA1 模型入口仍可使用。")
    print("原 uie.py / uie_smfa.py / utils.py 校验一致。")
    print(f"备份：{backup}")
    print("新配置：config/uieb_rela_metrics.yaml")
    print("源 train 配置完整沿用，未修改训练脚本；正式训练前需核对实际训练入口。")
    print("本次仅安装，未启动训练、未读取或保存模型权重。")
    print("下一条检查命令：")
    print("CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:16:8 python -u check_fgdpa8.py")


if __name__ == "__main__":
    main()
