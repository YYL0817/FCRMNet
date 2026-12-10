import csv
import json
import math
import os
import random
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


@contextmanager
def preserve_rng(device):
    device = torch.device(device)
    devices = []
    if device.type == 'cuda':
        devices = [
            device.index if device.index is not None
            else torch.cuda.current_device()
        ]
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


class PairedMetrics:
    def __init__(self, device):
        import lpips
        from skimage.metrics import structural_similarity

        self.ssim = structural_similarity
        with preserve_rng(device):
            self.lpips = lpips.LPIPS(
                net='alex', version='0.1'
            ).to(device).eval()
        self.lpips.requires_grad_(False)

    @torch.no_grad()
    def batch(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError(
                f'Prediction/GT size mismatch: '
                f'{prediction.shape} / {target.shape}'
            )

        prediction = prediction.float().clamp(0, 1)
        target = target.float().clamp(0, 1)

        if (
            not torch.isfinite(prediction).all()
            or not torch.isfinite(target).all()
        ):
            raise ValueError('Prediction/GT contains NaN or Inf')

        # Per-image RGB PSNR; matches the old calculation at batch size 1.
        mse = (prediction - target).square().flatten(1).mean(1)
        psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-12))

        distance = self.lpips(
            prediction * 2 - 1, target * 2 - 1
        ).flatten()

        p = prediction.permute(0, 2, 3, 1).cpu().numpy()
        t = target.permute(0, 2, 3, 1).cpu().numpy()

        rows = []
        for i in range(len(p)):
            ssim = self.ssim(
                t[i], p[i],
                data_range=1.0,
                channel_axis=2,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                win_size=11,
            )
            row = {
                'psnr': float(psnr[i].item()),
                'ssim': float(ssim),
                'lpips': float(distance[i].item()),
            }
            if not all(math.isfinite(v) for v in row.values()):
                raise ValueError(f'Invalid metric values: {row}')
            rows.append(row)
        return rows


@torch.no_grad()
def validate(net, loader, metrics):
    net.eval()
    sums = dict(psnr=0.0, ssim=0.0, lpips=0.0)
    count = 0

    for inp, gt, _ in tqdm(
        loader, ncols=80, desc='Validation'
    ):
        if gt is None:
            raise ValueError('Paired validation requires GT')
        for row in metrics.batch(net(inp), gt):
            for key in sums:
                sums[key] += row[key]
            count += 1

    if count == 0:
        raise ValueError('Validation set is empty')
    return {key: value / count for key, value in sums.items()}


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(
        json.dumps(
            data, indent=2, ensure_ascii=False, allow_nan=False
        ),
        encoding='utf-8',
    )
    os.replace(temporary, path)


class BestModels:
    keys = ('psnr', 'ssim', 'lpips', 'balanced')
    protocol = {
        'input': (
            'clamped RGB float32 tensors; no PNG quantization; '
            'loader resolution'
        ),
        'aggregation': (
            'per-image metrics, arithmetic mean over validation set'
        ),
        'psnr': 'RGB MSE; data_range=1; zero-MSE floor=1e-12',
        'ssim': (
            'skimage RGB; gaussian_weights=True; sigma=1.5; '
            'win_size=11; use_sample_covariance=False; data_range=1'
        ),
        'lpips': 'AlexNet; version=0.1; RGB scaled to [-1,1]',
        'selection_model': (
            'original training architecture in eval mode'
        ),
    }

    def __init__(
        self, directory, save_slim=True, psnr_scale=40.0
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.save_slim = bool(save_slim)
        self.psnr_scale = float(psnr_scale)

        if (
            not math.isfinite(self.psnr_scale)
            or self.psnr_scale <= 0
        ):
            raise ValueError(
                'balance_psnr_scale must be finite and > 0'
            )
        self.best = {}

    def update(self, net, epoch, metrics, logger):
        current = dict(metrics)
        current['balanced'] = (
            current['psnr'] / self.psnr_scale
            + current['ssim'] + 1 - current['lpips']
        ) / 3

        if not all(math.isfinite(v) for v in current.values()):
            raise ValueError(
                f'Invalid selection metrics: {current}'
            )

        changed = []
        for key in self.keys:
            previous = self.best.get(key)
            improved = previous is None
            if previous is not None:
                improved = (
                    current[key] < previous[key]
                    if key == 'lpips'
                    else current[key] > previous[key]
                )
            if improved:
                changed.append(key)

        if not changed:
            return current

        state = {
            key: value.detach().cpu().clone()
            for key, value in net.state_dict().items()
        }
        slim_state = None

        # Convert once even if several selections improve together.
        if self.save_slim:
            if net.training:
                raise RuntimeError(
                    'BestModels.update requires net.eval()'
                )
            with preserve_rng(next(net.parameters()).device):
                slim = net.slim().eval()
                slim_state = {
                    key: value.detach().cpu().clone()
                    for key, value in slim.state_dict().items()
                }
            del slim

        for key in changed:
            weight_name = f'model_best_{key}.pkl'
            slim_name = (
                f'model_best_{key}_slim.pkl'
                if self.save_slim else None
            )
            torch.save(state, self.directory / weight_name)
            if slim_name:
                torch.save(
                    slim_state, self.directory / slim_name
                )

            record = dict(
                epoch=int(epoch),
                **current,
                weights=weight_name,
                slim_weights=slim_name,
            )
            self.best[key] = record
            write_json(
                self.directory
                / f'model_best_{key}_metrics.json',
                record,
            )

        # Compatibility with the original PSNR-best filenames.
        if 'psnr' in changed:
            shutil.copy2(
                self.directory / 'model_best_psnr.pkl',
                self.directory / 'model_best.pkl',
            )
            if self.save_slim:
                shutil.copy2(
                    self.directory / 'model_best_psnr_slim.pkl',
                    self.directory / 'model_best_slim.pkl',
                )

        write_json(self.directory / 'best_metrics.json', {
            'protocol': self.protocol,
            'balance_formula': (
                '(PSNR / scale + SSIM + 1 - LPIPS) / 3'
            ),
            'balance_psnr_scale': self.psnr_scale,
            'best_models': self.best,
        })
        logger.info(
            f'Updated best models at epoch {epoch}: '
            f'{", ".join(changed)}'
        )
        return current

    def finish(self, logger):
        header = (
            'Selection        Epoch       PSNR       SSIM'
            '      LPIPS    Balance'
        )
        lines = [header]
        rows = []

        for key in self.keys:
            record = self.best[key]
            lines.append(
                f'Best {key:<10} {record["epoch"]:>6d} '
                f'{record["psnr"]:>10.4f} '
                f'{record["ssim"]:>10.6f} '
                f'{record["lpips"]:>10.6f} '
                f'{record["balanced"]:>10.6f}'
            )
            rows.append(dict(selection=key, **record))

        (
            self.directory / 'best_models_summary.txt'
        ).write_text('\n'.join(lines) + '\n', encoding='utf-8')

        with (
            self.directory / 'best_models_summary.csv'
        ).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

        for line in lines:
            logger.info(line)


def train_multimetric(opt, logger):
    from data import import_loader
    from loss import import_loss
    from model import import_model

    logger.info(
        f'task: {opt.task}, model task: {opt.model_task}'
    )
    cfg = opt.config['train']
    train_loader, valid_loader = import_loader(opt)

    if len(train_loader) == 0 or len(valid_loader) == 0:
        raise ValueError(
            'Training/validation loader is empty'
        )

    loss_warmup = import_loss('warmup')
    loss_training = import_loss(opt.model_task)
    net = import_model(opt)
    logger.info(
        'Total number of parameters: '
        + str(sum(
            p.numel() for p in net.parameters()
            if p.requires_grad
        ))
    )

    metrics = PairedMetrics(opt.device)
    monitor = BestModels(
        opt.save_model_dir,
        cfg.get('save_slim', True),
        opt.config.get('validation', {}).get(
            'balance_psnr_scale', 40.0
        ),
    )
    logger.info(
        'Metrics protocol: '
        + json.dumps(monitor.protocol, ensure_ascii=False)
    )
    logger.info(
        f'Balance = (PSNR/{monitor.psnr_scale}'
        ' + SSIM + 1 - LPIPS)/3'
    )

    if cfg['warmup']:
        net.train()
        optim_warm = torch.optim.Adam(
            net.parameters(),
            float(cfg['lr_warmup']),
            weight_decay=0,
        )
        for epo in range(int(cfg['warmup_epoch'])):
            losses = []
            for inp, gt, _ in tqdm(
                train_loader, ncols=80
            ):
                optim_warm.zero_grad()
                first, second = net.forward_warm(inp)
                loss = loss_warmup(
                    inp, gt, first, second
                )
                loss.backward()
                optim_warm.step()
                losses.append(loss.item())

            logger.info(
                f'Warmup epoch: {epo+1}, '
                f'loss: {sum(losses)/len(losses)}'
            )
            torch.save(
                net.state_dict(),
                Path(opt.save_model_dir) / 'model_pre.pkl',
            )

    epochs = int(cfg['epoch'])
    if epochs <= 0:
        raise ValueError('train.epoch must be > 0')

    # Preserve the original fixed learning rate.
    lr_set = 0.001
    optim = torch.optim.Adam(
        net.parameters(), lr=lr_set, weight_decay=0
    )
    logger.info(f'Fixed learning rate: {lr_set}')
    logger.info('start training')

    history_path = (
        Path(opt.save_model_dir) / 'validation_history.csv'
    )
    fields = [
        'epoch', 'training_loss',
        'psnr', 'ssim', 'lpips', 'balanced',
    ]
    with history_path.open(
        'w', newline='', encoding='utf-8'
    ) as f:
        csv.DictWriter(
            f, fieldnames=fields
        ).writeheader()

    for epo in range(epochs):
        net.train()
        losses = []

        for inp, gt, _ in tqdm(
            train_loader, ncols=80, desc='Training'
        ):
            out = net(inp)
            loss = loss_training(out, gt)
            if not torch.isfinite(loss).item():
                raise ValueError(
                    f'Non-finite training loss '
                    f'at epoch {epo+1}'
                )
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(loss.item())

        epoch = epo + 1
        values = validate(net, valid_loader, metrics)
        values = monitor.update(
            net, epoch, values, logger
        )
        mean_loss = sum(losses) / len(losses)

        save_every = int(cfg['save_every'])
        if save_every > 0 and epoch % save_every == 0:
            torch.save(
                net.state_dict(),
                Path(opt.save_model_dir)
                / f'model_{epoch}.pkl',
            )

        logger.info(
            f'epoch: {epoch}, '
            f'training loss: {mean_loss:.8f}, '
            f'validation psnr: {values["psnr"]:.6f}, '
            f'ssim: {values["ssim"]:.6f}, '
            f'lpips: {values["lpips"]:.6f}, '
            f'balanced: {values["balanced"]:.6f}'
        )
        logger.info(
            'Best so far: ' + ', '.join(
                f'{k}={monitor.best[k][k]:.6f}'
                f'@epoch{monitor.best[k]["epoch"]}'
                for k in monitor.keys
            )
        )
        with history_path.open(
            'a', newline='', encoding='utf-8'
        ) as f:
            csv.DictWriter(
                f, fieldnames=fields
            ).writerow(dict(
                epoch=epoch,
                training_loss=mean_loss,
                **values,
            ))

    logger.info(
        'training done; '
        'final best-model validation metrics:'
    )
    monitor.finish(logger)
