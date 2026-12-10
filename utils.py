"""Reproducibility, deployment conversion, and strict checkpoint loading."""

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
import os
import random
import numpy as np
import torch
from models import FCRMNet, FCRMNetDeploy


def seed_everything(seed, deterministic=True):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def cpu_state(model):
    return {key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()}


@torch.no_grad()
def to_deploy(model):
    if isinstance(model, FCRMNetDeploy):
        return deepcopy(model).eval()
    if not isinstance(model, FCRMNet):
        raise TypeError('Expected FCRMNet or FCRMNetDeploy')
    # Conversion constructs modules; preserve the caller's RNG state.
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        return deepcopy(model).eval().slim().eval()


def normalize_state_dict(state):
    if not isinstance(state, Mapping) or not state:
        raise TypeError('Expected a nonempty tensor state dictionary')
    prefixes = {
        'fgdra_fca.': 'channel_gate.',
        'fgdra_fgsa.': 'spatial_gate.',
        'rela.': 'glca.',
        'refine.': 'ccfr.',
        'color_head.': 'bacc.',
    }
    result = OrderedDict()
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise TypeError('Checkpoint must contain named tensors')
        if key.startswith('module.'):
            key = key[len('module.'):]
        for old, new in prefixes.items():
            if key.startswith(old):
                key = new + key[len(old):]
                break
        if key in result:
            raise ValueError(f'Duplicate normalized checkpoint key: {key}')
        result[key] = value
    return result


def load_model(checkpoint, device='cpu', model_form='auto',
               fft_size=32, context_stride=8):
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, Mapping):
        for key in ('state_dict', 'model_state_dict', 'model'):
            if isinstance(state.get(key), Mapping):
                state = state[key]
                break
    state = normalize_state_dict(state)
    train_anchor = 'head.block1.0.conv.weight'
    deploy_anchor = 'head.block1.0.weight'
    if train_anchor in state:
        actual_form = 'train'
    elif deploy_anchor in state:
        actual_form = 'deploy'
    else:
        raise ValueError('Checkpoint does not match the full FCRMNet architecture')
    if model_form != 'auto' and model_form != actual_form:
        raise ValueError(f'Checkpoint form is {actual_form}, not {model_form}')
    channels = state['ccfr.project.weight'].shape[1]
    options = dict(channels=channels, fft_size=fft_size,
                   context_stride=context_stride,
                   glca_kernel_size=state['glca.dwc.weight'].shape[-1],
                   bacc_embed_dim=state['bacc.encoder.weight'].shape[0])
    if actual_form == 'train':
        if state[train_anchor].shape[0] % channels:
            raise ValueError('Invalid reparameterization width')
        options['rep_scale'] = state[train_anchor].shape[0] // channels
        model = FCRMNet(**options)
    else:
        model = FCRMNetDeploy(**options)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
