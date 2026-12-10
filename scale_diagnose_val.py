import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from types import SimpleNamespace

BASE = Path('/home/yyl/CV1/A')
INPUT = Path('/home/yyl/CV1/AWWE/WWE-UIE-main/datasets/UIEB/val/input')
GT = INPUT.parent / 'GT'
METRICS = BASE / 'FGDPA1/multi_metrics_train.py'

CONDITIONS = [
    'native_float', 'native_png', '256_float', '256_png'
]

# FGDPA2/3 自动寻找唯一的训练实验。
# 若存在多个候选，将 None 改为指定实验目录的完整路径字符串。
EXPERIMENTS = [
    (
        'Baseline', 'FGDPA-main',
        BASE / 'FGDPA-main/experiments/2026-10-12 11-25-28 train_FGDPA_UIEB'
    ),
    (
        'FGDPA1', 'FGDPA1',
        BASE / 'FGDPA1/experiments/2026-10-13 20-58-21 train_FGDPA1_UIEB_UIESMFA'
    ),
    ('FGDPA2', 'FGDPA2', None),
    ('FGDPA3', 'FGDPA3', None),
]


def checkpoint(exp):
    for name in [
        'model_best_psnr.pkl', 'best_psnr.pkl', 'model_best.pkl'
    ]:
        path = exp / 'models' / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f'找不到原结构的 PSNR 最优权重：{exp}/models'
    )


def worker(label, project, exp, weight, destination):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    sys.path.insert(0, project)

    import numpy as np
    import torch
    import yaml
    from PIL import Image
    from tqdm import tqdm
    from model import import_model

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    cfg = yaml.safe_load(
        (Path(exp) / 'config.yaml').read_text()
    )
    cfg['model'].update(
        type='original', pretrained=False, need_slim=False
    )
    opt = SimpleNamespace(
        config=cfg,
        model_task='uie',
        task='test',
        device='cuda',
        root=project,
    )

    # 严格加载原结构权重，再转换为对应推理结构。
    net = import_model(opt)
    net.load_state_dict(
        torch.load(weight, map_location='cpu'), strict=True
    )
    net.eval()
    with torch.no_grad():
        slim = net.slim().to(opt.device).eval()
    del net
    slim.requires_grad_(False)
    torch.cuda.empty_cache()

    # 四个模型复用同一个文件中的指标实现。
    spec = importlib.util.spec_from_file_location(
        '_shared_scale_metrics', METRICS
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    metrics = module.PairedMetrics(opt.device)

    resample = getattr(Image, 'Resampling', Image).BILINEAR

    def tensor(image):
        array = np.array(image, dtype=np.float32) / 255.0
        return torch.from_numpy(
            array.transpose(2, 0, 1).copy()
        ).unsqueeze(0).cuda()

    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    files = sorted(
        p for p in INPUT.iterdir()
        if p.suffix.lower() in extensions
    )
    assert len(files) == 89, (
        f'预期 89 张 UIEB val，实际 {len(files)} 张'
    )

    rows = []
    with torch.no_grad():
        for path in tqdm(files, desc=label, ncols=90):
            with Image.open(path) as image:
                inp = image.convert('RGB')
            with Image.open(GT / path.name) as image:
                gt = image.convert('RGB')

            assert inp.size == gt.size, (
                f'原图尺寸不匹配：{path.name}'
            )

            pairs = [
                ('native', inp, gt),
                (
                    '256',
                    inp.resize((256, 256), resample),
                    gt.resize((256, 256), resample),
                ),
            ]

            for prefix, a, b in pairs:
                x, target = tensor(a), tensor(b)
                pred = slim(x).float()

                assert pred.shape == target.shape, (
                    path.name, pred.shape, target.shape
                )
                assert torch.isfinite(pred).all(), (
                    f'预测含 NaN/Inf：{path.name}'
                )
                pred = pred.clamp(0, 1)

                # 对应截断为 uint8 后保存、读取无损 PNG。
                quantized = (
                    (pred * 255).to(torch.uint8).float() / 255.0
                )

                for suffix, output in [
                    ('float', pred), ('png', quantized)
                ]:
                    result = metrics.batch(output, target)[0]
                    rows.append(dict(
                        model=label,
                        image=path.name,
                        condition=f'{prefix}_{suffix}',
                        psnr=float(result['psnr']),
                        ssim=float(result['ssim']),
                        lpips=float(result['lpips']),
                    ))

                del x, target, pred, quantized

    fields = [
        'model', 'image', 'condition', 'psnr', 'ssim', 'lpips'
    ]
    path = Path(destination) / f'{label}_per_image.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert METRICS.is_file(), (
        f'找不到共享指标代码：{METRICS}'
    )

    # 先确认全部模型的实验路径，再开始评测。
    jobs = []
    for label, folder, exp in EXPERIMENTS:
        project = BASE / folder

        if exp is None:
            candidates = []
            for config in (
                project / 'experiments'
            ).glob('*/config.yaml'):
                try:
                    checkpoint(config.parent)
                    candidates.append(config.parent)
                except FileNotFoundError:
                    pass

            if len(candidates) != 1:
                listing = '\n'.join(
                    str(p) for p in sorted(candidates)
                )
                raise RuntimeError(
                    f'{label} 找到 {len(candidates)} 个候选实验：\n'
                    f'{listing}\n'
                    '请在 EXPERIMENTS 中明确填写实验目录。'
                )
            exp = candidates[0]

        exp = Path(exp)
        assert (exp / 'config.yaml').is_file(), (
            f'缺少配置：{exp}'
        )
        weight = checkpoint(exp)

        jobs.append(dict(
            model=label,
            project=str(project),
            experiment=str(exp),
            weight=str(weight),
        ))
        print(f'{label}: {weight}', flush=True)

    out = (
        BASE / 'FGDPA1/scale_diagnosis'
        / datetime.now().strftime('%Y%m%d_%H%M%S')
    )
    out.mkdir(parents=True, exist_ok=False)

    (out / 'manifest.json').write_text(json.dumps(
        dict(
            input=str(INPUT),
            gt=str(GT),
            metrics=str(METRICS),
            models=jobs,
            resize='PIL BILINEAR',
            quantization='floor(clamp(pred)*255)/255',
        ),
        indent=2,
    ))
    print(f'结果目录：{out}', flush=True)

    # 每个模型单独一个进程，避免同名 model 模块串用。
    for job in jobs:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                '--worker',
                job['model'],
                job['project'],
                job['experiment'],
                job['weight'],
                str(out),
            ],
            cwd=job['project'],
            check=True,
        )

    summary = []
    for job in jobs:
        path = out / f"{job['model']}_per_image.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))

        for condition in CONDITIONS:
            selected = [
                r for r in rows if r['condition'] == condition
            ]
            assert len(selected) == 89

            summary.append(dict(
                model=job['model'],
                condition=condition,
                count=89,
                **{
                    k: sum(float(r[k]) for r in selected) / 89
                    for k in ['psnr', 'ssim', 'lpips']
                },
            ))

    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'model', 'condition', 'count',
                'psnr', 'ssim', 'lpips'
            ],
        )
        writer.writeheader()
        writer.writerows(summary)

    for condition in CONDITIONS:
        print(f'\n===== {condition} =====')
        print(
            f"{'Model':<12} {'PSNR':>11} {'SSIM':>11} "
            f"{'LPIPS':>11} {'dPSNR/FG1':>12}"
        )
        values = [
            r for r in summary if r['condition'] == condition
        ]
        reference = next(
            r['psnr'] for r in values
            if r['model'] == 'FGDPA1'
        )
        for r in values:
            print(
                f"{r['model']:<12} "
                f"{r['psnr']:11.6f} "
                f"{r['ssim']:11.6f} "
                f"{r['lpips']:11.6f} "
                f"{r['psnr']-reference:+12.6f}"
            )

    print(f'\n已保存：{out}/summary.csv')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker(*sys.argv[2:])
    else:
        main()
