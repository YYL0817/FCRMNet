"""Run preflight, then NoSMFA and NoRELA sequentially on the selected GPU."""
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
