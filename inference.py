"""Enhance RGB images using a strictly loaded FCRMNet checkpoint."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from data import image_files, read_rgb, to_tensor
from utils import load_model, parameter_count, to_deploy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--model-form', choices=['auto', 'train', 'deploy'], default='auto')
    p.add_argument('--deploy', action='store_true', help='Fuse a training-form checkpoint')
    p.add_argument('--resize', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'))
    p.add_argument('--fft-size', type=int, default=32)
    p.add_argument('--context-stride', type=int, default=8)
    args = p.parse_args()
    output = Path(args.output).expanduser()
    if output.resolve() == Path(args.input).expanduser().resolve():
        raise ValueError('Input and output directories must differ')
    files = image_files(args.input)
    if len({x.stem for x in files}) != len(files):
        raise ValueError('Input image stems must be unique for PNG output')
    output.mkdir(parents=True, exist_ok=True)
    for path in files:
        if (output / (path.stem + '.png')).exists():
            raise FileExistsError(f'Output image already exists: {path.stem}.png')
    model = load_model(args.checkpoint, args.device, args.model_form,
                       args.fft_size, args.context_stride)
    if args.deploy:
        model = to_deploy(model)
    print(f'{type(model).__name__}: {parameter_count(model):,} parameters')
    resize = tuple(args.resize) if args.resize else None
    with torch.inference_mode():
        for path in files:
            image = to_tensor(read_rgb(path, resize)).unsqueeze(0).to(args.device)
            prediction = model(image)
            if not torch.isfinite(prediction).all():
                raise ValueError(f'Non-finite prediction: {path.name}')
            # Preserve the supplied evaluator's clamp/uint8-truncation protocol.
            pixels = prediction.clamp(0, 1)[0].mul(255).permute(1, 2, 0)
            pixels = pixels.cpu().numpy().astype(np.uint8)
            Image.fromarray(pixels).save(output / (path.stem + '.png'))
            print(path.name, flush=True)


if __name__ == '__main__':
    main()
