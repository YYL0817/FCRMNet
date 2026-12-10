"""Compute paired metrics from saved predictions and reference images."""

import argparse
import csv
import json
import math
from pathlib import Path
import torch
from data import index_images, read_rgb, to_tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction', required=True)
    p.add_argument('--target', required=True)
    p.add_argument('--metrics', nargs='+', choices=['psnr', 'ssim', 'lpips'],
                   default=['psnr', 'ssim', 'lpips'])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resize-target', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'))
    p.add_argument('--csv')
    args = p.parse_args()
    args.metrics = list(dict.fromkeys(args.metrics))
    predictions, targets = index_images(args.prediction), index_images(args.target)
    missing = sorted(set(predictions) - set(targets))
    if missing:
        raise ValueError(f'Missing targets: {missing[:10]}')
    if 'ssim' in args.metrics:
        from skimage.metrics import structural_similarity
    perceptual = None
    if 'lpips' in args.metrics:
        import lpips
        perceptual = lpips.LPIPS(net='alex', version='0.1').to(args.device).eval()
        perceptual.requires_grad_(False)
    rows = []
    with torch.inference_mode():
        for key in sorted(predictions):
            image = to_tensor(read_rgb(predictions[key])).unsqueeze(0)
            resize = tuple(args.resize_target) if args.resize_target else None
            target = to_tensor(read_rgb(targets[key], resize)).unsqueeze(0)
            if image.shape != target.shape:
                raise ValueError(f'Prediction/target sizes differ: {key}')
            row = {'image': predictions[key].name}
            if 'psnr' in args.metrics:
                mse = (image - target).square().mean().clamp_min(1e-12)
                row['psnr'] = float((10 * torch.log10(1.0 / mse)).item())
            if 'ssim' in args.metrics:
                if min(image.shape[-2:]) < 11:
                    raise ValueError('SSIM requires images at least 11 pixels in each dimension')
                row['ssim'] = float(structural_similarity(
                    target[0].permute(1, 2, 0).numpy(),
                    image[0].permute(1, 2, 0).numpy(),
                    data_range=1.0, channel_axis=2, gaussian_weights=True,
                    sigma=1.5, use_sample_covariance=False, win_size=11))
            if perceptual is not None:
                row['lpips'] = float(perceptual(
                    image.to(args.device) * 2 - 1,
                    target.to(args.device) * 2 - 1).item())
            if not all(math.isfinite(row[k]) for k in args.metrics):
                raise ValueError(f'Non-finite metric: {key}')
            rows.append(row)
    summary = {k: sum(row[k] for row in rows) / len(rows) for k in args.metrics}
    print(json.dumps(dict(images=len(rows), **summary), indent=2))
    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['image'] + args.metrics)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
