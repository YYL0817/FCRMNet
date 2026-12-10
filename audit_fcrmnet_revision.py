#!/usr/bin/env python3
"""Inventory FCRMNet revision inputs without loading models or changing experiments.

Python 3.8+; standard library only. Writes a new report directory and ZIP.
It copies small source/configuration files and log tails, never images or weights.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
WEIGHT_EXTENSIONS = {".pth", ".pt", ".pkl", ".ckpt", ".safetensors"}
CONFIG_EXTENSIONS = {".yaml", ".yml", ".json", ".ini", ".cfg", ".toml"}
SKIP_DIRS = {
    ".git", ".venv", "venv", "env", "envs", "node_modules", "__pycache__",
    "site-packages", "data", "dataset", "datasets", "analysis", "results",
    "outputs", "images", "comparison_outputs", "revision_audit", "noref_metrics",
    ".idea", ".vscode",
}
EXPECTED = {"UIEB": [712, 89, 89], "UFO120": [1200, 300, 120],
            "LSUI": [3423, 428, 428]}
SPLITS = {"train": ["train", "training"], "val": ["val", "valid", "validation"],
          "test": ["test", "testing"]}
INPUT_NAMES = ["input", "inputs", "low", "lq", "raw", "degraded"]
GT_NAMES = ["GT", "gt", "target", "targets", "normal", "reference", "references", "high", "hq"]
METHOD_ALIASES = {
    "DNnet": ["dnnet"], "PUIE-Net": ["puie"], "FA+Net": ["fiveaplus", "faplus"],
    "LiteEnhanceNet": ["liteenhance"], "RUE-Net": ["ruenet"],
    "SFGNet": ["sfgnet"], "HRMamba": ["hrmamba"],
}


def files_below(root, prune=True):
    if not root.is_dir():
        return
    def failed(exc):
        SCAN_ERRORS.append(str(exc))
    for parent, directories, names in os.walk(str(root), followlinks=False, onerror=failed):
        directories[:] = sorted(d for d in directories
                                if not d.startswith(".")
                                and (not prune or d.lower() not in SKIP_DIRS)
                                and not (Path(parent) / d).is_symlink())
        for name in sorted(names):
            path = Path(parent) / name
            if not name.startswith(".") and not path.is_symlink():
                yield path


def child(parent, aliases):
    if not parent.is_dir():
        return None
    try:
        options = {p.name.lower(): p for p in parent.iterdir() if p.is_dir()}
    except OSError as exc:
        SCAN_ERRORS.append(str(exc))
        return None
    for name in aliases:
        if name.lower() in options:
            return options[name.lower()]
    return None


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def image_list(root):
    if root is None:
        return []
    return [p.relative_to(root).as_posix() for p in files_below(root, prune=False)
            if p.suffix.lower() in IMAGE_EXTENSIONS]


def audit_dataset(root, name, out):
    result = {"root": str(root), "exists": root.is_dir(), "splits": {},
              "same_input_stems_between_splits": {}}
    names_by_split = {}
    for split, aliases in SPLITS.items():
        folder = child(root, aliases)
        lq_root = child(folder, INPUT_NAMES) if folder else None
        gt_root = child(folder, GT_NAMES) if folder else None
        lq, gt = image_list(lq_root), image_list(gt_root)
        lq_counts = Counter(Path(p).stem for p in lq)
        gt_counts = Counter(Path(p).stem for p in gt)
        names_by_split[split] = set(lq_counts)
        result["splits"][split] = {
            "input_root": str(lq_root) if lq_root else None,
            "gt_root": str(gt_root) if gt_root else None,
            "input_count": len(lq), "gt_count": len(gt),
            "matched_unique_stems": len(set(lq_counts) & set(gt_counts)),
            "input_without_gt": sorted(set(lq_counts) - set(gt_counts)),
            "gt_without_input": sorted(set(gt_counts) - set(lq_counts)),
            "duplicate_input_stems": {k: v for k, v in lq_counts.items() if v > 1},
            "duplicate_gt_stems": {k: v for k, v in gt_counts.items() if v > 1},
            "input_filelist_sha256": hashlib.sha256("\n".join(lq).encode()).hexdigest(),
        }
        for kind, values in [("input", lq), ("gt", gt)]:
            target = out / "split_filelists" / name / (split + "_" + kind + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        result["same_input_stems_between_splits"][a + "__" + b] = sorted(
            names_by_split[a] & names_by_split[b])
    return result


class Collector:
    def __init__(self, out):
        self.out, self.total_bytes = out, 0
        self.records, self.skipped = [], Counter()

    def add(self, source, relative, tail=False):
        try:
            size = source.stat().st_size
            if not tail and size > 1024 * 1024:
                self.skipped["file_larger_than_1_MiB"] += 1
                return
            if len(self.records) >= 600 or self.total_bytes + min(size, 65536 if tail else size) > 25 * 1024 * 1024:
                self.skipped["bundle_size_or_file_limit"] += 1
                return
            target = self.out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if tail:
                with source.open("rb") as handle:
                    handle.seek(max(0, size - 65536))
                    text = handle.read().decode("utf-8", errors="replace")
                target.write_text(text, encoding="utf-8")
            else:
                shutil.copyfile(str(source), str(target))
            actual = target.stat().st_size
            self.total_bytes += actual
            self.records.append({"source": str(source), "archive_path": relative.as_posix(),
                                 "bytes": actual, "log_tail_only": tail})
        except OSError as exc:
            SCAN_ERRORS.append(str(exc))


def audit_project(label, root, collector, include_source):
    result = {"label": label, "root": str(root), "exists": root.is_dir(), "checkpoints": []}
    logs = []
    for p in files_below(root):
        suffix = p.suffix.lower()
        try:
            info = p.stat()
        except OSError as exc:
            SCAN_ERRORS.append(str(exc))
            continue
        if suffix in WEIGHT_EXTENSIONS:
            result["checkpoints"].append({"project": label, "path": str(p),
                "size_bytes": info.st_size,
                "modified_local": datetime.fromtimestamp(info.st_mtime).isoformat(timespec="seconds")})
        if suffix == ".log" or (suffix == ".txt" and re.search(r"train|log", p.name, re.I)):
            logs.append((info.st_mtime, p))
        allowed = suffix in CONFIG_EXTENSIONS or (include_source and suffix in {".py", ".sh"})
        if allowed and not re.search(r"credential|secret|password|token", p.name, re.I):
            collector.add(p, Path("projects") / label / p.relative_to(root))
    for _, p in sorted(logs, key=lambda x: x[0], reverse=True)[:12]:
        collector.add(p, Path("log_tails") / label / (p.relative_to(root).as_posix() + ".txt"), tail=True)
    return result


def discover_methods(roots):
    found = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir())
        except OSError as exc:
            SCAN_ERRORS.append(str(exc))
            continue
        for p in children:
            if not p.is_dir() or p.is_symlink():
                continue
            normalized = re.sub(r"[^a-z0-9]", "", p.name.lower())
            for name, tokens in METHOD_ALIASES.items():
                if any(token in normalized for token in tokens):
                    if not any(previous == p for _, previous in found):
                        found.append((name, p))
    return found


SCAN_ERRORS = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("/home/yyl/CV1/A/FGDPA9B"))
    parser.add_argument("--baseline-root", type=Path, default=Path("/home/yyl/CV1/A/FGDPA-main"))
    parser.add_argument("--datasets-root", type=Path, default=Path("/home/yyl/CV1/AWWE/WWE-UIE-main/datasets"))
    parser.add_argument("--comparison-root", type=Path, default=Path("/home/yyl/CV1/A/comparison"))
    parser.add_argument("--flat-outputs-root", type=Path, default=Path("/home/yyl/CV1/A/comparison_outputs"))
    parser.add_argument("--method-search-root", type=Path, action="append", default=None)
    parser.add_argument("--efficiency-csv", type=Path, default=Path("/home/yyl/CV1/A2/efficiency_results.csv"))
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    if not args.project_root.is_dir():
        parser.error("FCRMNet project not found: {}. Set --project-root to the actual path.".format(args.project_root))
    output_root = args.output_root or args.comparison_root / "revision_audit"
    output_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="fcrmnet_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S_") , dir=str(output_root)))
    collector = Collector(out)
    print("[1/4] Checking dataset file lists ...", flush=True)
    datasets = {}
    for name in EXPECTED:
        datasets[name] = audit_dataset(args.datasets_root / name, name, out)
    print("[2/4] Collecting source/configuration and checkpoint metadata ...", flush=True)
    projects = [audit_project("FCRMNet", args.project_root, collector, True),
                audit_project("Baseline", args.baseline_root, collector, True)]
    search_roots = args.method_search_root or [Path("/home/yyl/CV1/A/duibi"), Path("/home/yyl/CV1/A2"), Path("/home/yyl/CV1/A")]
    for i, (name, root) in enumerate(discover_methods(search_roots), 1):
        label = re.sub(r"[^A-Za-z0-9_-]", "", name) + "_" + str(i)
        projects.append(audit_project(label, root, collector, False))
    checkpoints = [item for p in projects for item in p["checkpoints"]]
    write_csv(out / "checkpoint_inventory.csv", checkpoints,
              ["project", "path", "size_bytes", "modified_local"])
    print("[3/4] Finding existing no-reference metrics and output images ...", flush=True)
    metrics_root = args.comparison_root / "noref_metrics"
    for p in files_below(metrics_root, prune=False):
        if p.suffix.lower() in {".json", ".csv", ".txt"}:
            collector.add(p, Path("existing_noref_metrics") / p.relative_to(metrics_root))
    if args.efficiency_csv.is_file():
        collector.add(args.efficiency_csv, Path("existing_efficiency") / args.efficiency_csv.name)
    output_counts = []
    output_roots = [args.comparison_root / "comparison_outputs", args.flat_outputs_root]
    for root in output_roots:
        for name in ["UIEB", "UFO120", "LSUI", "CH60", "U45"]:
            parent = root / name
            if parent.is_dir():
                for method in sorted(parent.iterdir()):
                    if method.is_dir() and not method.name.startswith(".") and not method.is_symlink():
                        output_counts.append({"dataset": name, "method": method.name,
                                              "root": str(method), "image_count": len(image_list(method))})
    write_csv(out / "output_image_counts.csv", output_counts, ["dataset", "method", "root", "image_count"])
    write_json(out / "dataset_audit.json", datasets)
    write_json(out / "inventory.json", {"created_local": datetime.now().isoformat(),
        "arguments": {k: [str(x) for x in v] if isinstance(v, list) else str(v) if v is not None else None
                      for k, v in vars(args).items()}, "projects": projects,
        "copied_files": collector.records, "skipped": dict(collector.skipped),
        "scan_errors": SCAN_ERRORS})
    report = ["# FCRMNet 返修实验盘点", "", "本报告只记录文件事实，不据此推断实验已公平训练或结果有效。", "",
              "## 数据划分", "", "| 数据集 | 训练匹配数 | 验证匹配数 | 测试匹配数 | 投稿稿件数量 |",
              "|---|---:|---:|---:|---|" ]
    for name, expected in EXPECTED.items():
        ds = datasets[name]
        counts = [str(ds["splits"][s]["matched_unique_stems"]) if ds["splits"][s]["input_root"] and ds["splits"][s]["gt_root"] else "路径未找到"
                  for s in SPLITS]
        report.append("| {} | {} | {} | {} | {} |".format(name, *counts, "/".join(map(str, expected))))
    report += ["", "配对依据为区分大小写的文件主名；重复主名、缺失配对和跨划分同名项详见 dataset_audit.json。",
               "文件名检查不能替代图像内容去重；脚本不会修改划分，也不检查图像是否能解码。", "",
               "## 代码与训练记录", "",
               "- 候选权重文件数：{}（只记录路径、大小、修改时间，未加载权重）。".format(len(checkpoints)),
               "- 收集的小型代码、配置、指标与日志尾部：{} 个文件。".format(len(collector.records)),
               "- FCRMNet 与基础模型收集代码；其他识别到的方法收集配置和日志尾部。",
               "- 日志只收集每个项目最近 12 个文件的末尾 64 KiB，不能据此认定没有其他实验。",
               "- 候选权重名称、目录名称和随机种子字符串不能单独证明已完成独立训练。", "",
               "## 已有结果", "",
               "- 无参考指标查找位置：{}".format(metrics_root),
               "- 增强图片的数量见 output_image_counts.csv；图片和权重不进入 ZIP。",
               "- 原始效率表存在：{}。".format(args.efficiency_csv.is_file()), "",
               "## 下一步核对", "",
               "1. 根据配置与代码确认数据清单、验证选模、实际训练命令及随机种子。",
               "2. 找回 U45 和 CH60 的指标，核对权重和指标版本后复用。",
               "3. 核查 UFO120 的 DNnet 与 PUIE-Net 测试设置。",
               "4. 再生成多种子、等容量、相近模块对照及 τ 敏感性的补训代码。", "",
               "## 收集限制", "", json.dumps(dict(collector.skipped), ensure_ascii=False), "",
               "扫描错误数：{}；详情见 inventory.json。".format(len(SCAN_ERRORS)), ""]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("[4/4] Writing review ZIP ...", flush=True)
    archive = out.with_suffix(".zip")
    with ZipFile(str(archive), "w", compression=ZIP_DEFLATED) as zipped:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zipped.write(str(p), p.relative_to(out).as_posix())
    print("\nREPORT: {}".format(out / "report.md"))
    print("RETURN_THIS_ZIP: {}".format(archive))
    print("No model inference or training was run. Existing experiment files were not modified.")


if __name__ == "__main__":
    main()
