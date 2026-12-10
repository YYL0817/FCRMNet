"""Convert a FCRMNet state dictionary to the deployment architecture."""

import argparse
from pathlib import Path
from utils import cpu_state, load_model, parameter_count, to_deploy
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--fft-size', type=int, default=32)
    p.add_argument('--context-stride', type=int, default=8)
    args = p.parse_args()
    output = Path(args.output).expanduser()
    if output.exists():
        raise FileExistsError(output)
    model = load_model(args.checkpoint, fft_size=args.fft_size,
                       context_stride=args.context_stride)
    deployment = to_deploy(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cpu_state(deployment), output)
    print(f'Saved {parameter_count(deployment):,}-parameter deployment model to {output}')


if __name__ == '__main__':
    main()
