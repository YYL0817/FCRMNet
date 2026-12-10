"""Train the full FCRMNet and select checkpoints by validation PSNR."""

import argparse
import csv
import json
import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data import PairedImageDataset
from losses import FCRMNetLoss
from models import FCRMNet
from utils import cpu_state, parameter_count, seed_everything, seed_worker, to_deploy


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for image, target, _ in loader:
        image, target = image.to(device), target.to(device)
        prediction = model(image).float().clamp(0, 1)
        if not torch.isfinite(prediction).all():
            raise ValueError('Non-finite validation prediction')
        mse = (prediction - target.float().clamp(0, 1)).square().flatten(1).mean(1)
        scores = 10 * torch.log10(1.0 / mse.clamp_min(1e-12))
        total += scores.sum().item()
        count += scores.numel()
    if not count:
        raise ValueError('Empty validation loader')
    return total / count


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('train-input', 'train-target', 'val-input', 'val-target'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--dataset', choices=['uieb', 'lsui', 'ufo120'], default='uieb')
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--channels', type=int, default=12)
    p.add_argument('--rep-scale', type=int, default=4)
    p.add_argument('--patch-size', type=int, default=256)
    p.add_argument('--threads', type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError('Invalid epoch, batch-size, or worker count')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError('learning-rate must be finite and positive')
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'best_psnr.pth').exists():
        raise FileExistsError('Use a new output directory to avoid overwriting checkpoints')
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    resize = (320, 240) if args.dataset == 'ufo120' else None
    patch = None if args.dataset == 'ufo120' else args.patch_size
    training = PairedImageDataset(args.train_input, args.train_target, patch, resize)
    validation = PairedImageDataset(args.val_input, args.val_target, resize=resize)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True,
                              worker_init_fn=seed_worker,
                              pin_memory=device.type == 'cuda')
    val_loader = DataLoader(validation, batch_size=1, shuffle=False,
                            num_workers=args.workers,
                            worker_init_fn=seed_worker,
                            pin_memory=device.type == 'cuda')
    if not len(train_loader):
        raise ValueError('Training set is smaller than batch-size')
    model = FCRMNet(channels=args.channels, rep_scale=args.rep_scale).to(device)
    criterion = FCRMNetLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0)
    (output / 'arguments.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    print(f'Training parameters: {parameter_count(model):,}', flush=True)
    best = -math.inf
    with (output / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'loss', 'validation_psnr'])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            for image, target, _ in train_loader:
                image, target = image.to(device), target.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(image), target)
                if not torch.isfinite(loss):
                    raise ValueError(f'Non-finite training loss at epoch {epoch}')
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            score = validate(model, val_loader, device)
            mean_loss = total_loss / len(train_loader)
            writer.writerow(dict(epoch=epoch, loss=mean_loss, validation_psnr=score))
            f.flush()
            if score > best:
                best = score
                torch.save(cpu_state(model), output / 'best_psnr.pth')
                deployment = to_deploy(model)
                torch.save(cpu_state(deployment), output / 'best_psnr_deploy.pth')
                (output / 'best_metrics.json').write_text(json.dumps(
                    dict(epoch=epoch, validation_psnr=score,
                         deployment_parameters=parameter_count(deployment)), indent=2),
                    encoding='utf-8')
            print(f'Epoch {epoch}/{args.epochs}: loss={mean_loss:.8f}, '
                  f'validation PSNR={score:.6f}, best={best:.6f}', flush=True)


if __name__ == '__main__':
    main()
