"""FGDPA9 preflight: no optimizer steps, checkpoint reads or checkpoint writes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')

import argparse
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from model import import_model
from model.uie_rela import FGDPA8Net
from model.uie_ncm import FGDPA9Net, FGDPA9NetS, RGBResidualMapping
from model.utils import FST, FSTS


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_control(root, config):
    record = json.loads((root / 'fgdpa9b_control.json').read_text(encoding='utf-8'))
    for name, expected in {**record['preserved_code_sha256'], **record['installed_sha256']}.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        assert actual == expected, f'安装后代码或配置发生变化：{name}'
    path = Path(record['reference_experiment_config'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record['reference_config_sha256']
    original = yaml.safe_load(path.read_text(encoding='utf-8'))
    expected = deepcopy(original)
    expected['exp_name'] = 'FGDPA9B_UIEB_RGB_NCM_BOUND005'
    expected['model'].update(variant='uie_smfa_rela_ncm', ncm_embed_dim=8, ncm_init_scale=.001)
    assert config == expected, '配置存在新增颜色头以外的变化'
    print('底座/RELA/UIESMFA/数据/损失/训练代码及配置控制：PASS', flush=True)


def check_fst(device):
    x = torch.linspace(-2, 2, 2 * 12 * 3 * 5, device=device).reshape(2, 12, 3, 5)
    for cls in (FST, FSTS):
        block = cls(nn.Identity(), 12).to(device)
        with torch.no_grad():
            block.weight1.fill_(.7)
            block.weight2.fill_(-.3)
            block.bias.fill_(.2)
            expected = (block.weight1*x) * (block.weight2*x) + block.bias
            torch.testing.assert_close(block(x), expected, rtol=1e-6, atol=1e-7)
    print('FST / FSTS 原版平方公式：PASS', flush=True)


def check_color_reference(device):
    head = RGBResidualMapping(12, 8, .001).to(device=device, dtype=torch.float64)
    feature = torch.randn(2, 12, 3, 5, device=device, dtype=torch.float64)
    image = torch.rand(2, 3, 3, 5, device=device, dtype=torch.float64)
    a_feat, a_image = feature.clone().requires_grad_(), image.clone().requires_grad_()
    b_feat, b_image = feature.clone().requires_grad_(), image.clone().requires_grad_()
    actual = head(a_feat, a_image)

    # Independent per-pixel linear reference, separate from Conv2d + BCHW bmm.
    rows = b_feat.flatten(2).transpose(1, 2)
    descriptor = torch.stack([sample.sum(dim=0) / sample.shape[0] for sample in rows])
    first, last = head.matrix_predictor[0], head.matrix_predictor[2]
    predicted = F.linear(F.relu(F.linear(descriptor, first.weight, first.bias)), last.weight, last.bias)
    matrices = predicted.reshape(2, 8, 8)
    pixels = b_image.flatten(2).transpose(1, 2)
    encoded = torch.tanh(F.linear(pixels, head.encoder.weight.reshape(8, 3), head.encoder.bias))
    mapped = torch.stack([encoded[i] @ matrices[i].transpose(0, 1) for i in range(2)])
    rgb = F.linear(torch.tanh(mapped), head.decoder.weight.reshape(3, 8), head.decoder.bias)
    delta_reference = head.gamma * rgb.transpose(1, 2).reshape_as(b_image)
    expected = 0.05 * torch.tanh(delta_reference / 0.05)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    probe = torch.randn_like(actual)
    parameters = list(head.parameters())
    actual_grad = torch.autograd.grad((actual*probe).sum(), [a_feat, a_image, *parameters])
    expected_grad = torch.autograd.grad((expected*probe).sum(), [b_feat, b_image, *parameters])
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)
        assert torch.isfinite(a).all()
    assert torch.count_nonzero(actual_grad[0]).item() > 0, '特征条件分支未接通'
    assert torch.count_nonzero(actual_grad[1]).item() > 0, 'RGB映射输入梯度未接通'
    print('颜色头：独立逐像素数值/梯度参考，特征与RGB梯度：PASS', flush=True)
    with torch.no_grad():
        tiled = head(feature.repeat(1,1,2,3), image.repeat(1,1,2,3))
        expected_tiled = head(feature, image).repeat(1,1,2,3)
        torch.testing.assert_close(tiled, expected_tiled, rtol=1e-9, atol=1e-10)
        separate = head(feature[:1], image[:1])
        torch.testing.assert_close(head(feature,image)[:1], separate, rtol=1e-9, atol=1e-10)
        head.decoder.weight.zero_()
        head.decoder.bias.copy_(torch.tensor([.2,-.3,.1],device=device,dtype=torch.float64))
        signed = head(feature,image)
        assert (signed[:,0]>0).all() and (signed[:,1]<0).all()
    print('空间均值尺度检查、样本独立性、正负RGB修正能力：PASS', flush=True)
    with torch.no_grad():
        head.gamma.fill_(1.0)
        head.decoder.weight.zero_()
        head.decoder.bias.copy_(torch.tensor(
            [100.0, -100.0, 100.0], device=device, dtype=torch.float64))
        bounded = head(feature, image)
        expected_bound = torch.tensor(
            [0.05, -0.05, 0.05], device=device, dtype=torch.float64
        ).reshape(1, 3, 1, 1).expand_as(bounded)
        torch.testing.assert_close(
            bounded, expected_bound, rtol=0, atol=1e-12)
    print('最终RGB残差正负幅度上限0.05：PASS', flush=True)


def largest_image(folder):
    candidates = []
    extensions = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            with Image.open(path) as image:
                width,height = image.size
            candidates.append((width*height,width,height,path))
    if not candidates:
        raise RuntimeError(f'验证目录没有可用图片：{folder}')
    return max(candidates,key=lambda x:x[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/uieb_ncm_bound005_metrics.yaml')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    check_control(Path.cwd().resolve(), config)
    cfg = config['model']
    assert cfg['variant']=='uie_smfa_rela_ncm' and cfg['type']=='original'
    assert not cfg.get('pretrained',False) and not cfg.get('need_slim',False)
    assert cfg['rela_position']=='post_attention' and int(cfg['channels'])==12
    assert int(cfg['ncm_embed_dim'])==8 and float(cfg['ncm_init_scale'])==.001
    device = torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA不可用，请激活FGDPA环境')
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    seed = int(config['train']['seed'])
    seed_all(seed)
    if device.type=='cuda':
        torch.empty(1,device=device)
    check_fst(device)
    common = dict(channels=int(cfg['channels']), rep_scale=cfg['rep_scale'],
                  fft_size=cfg.get('fft_size',32), context_stride=cfg.get('context_stride',8),
                  use_color_condition=cfg.get('use_color_condition',True),
                  use_detail_gate=cfg.get('use_detail_gate',True),
                  rela_kernel_size=cfg.get('rela_kernel_size',5),
                  rela_init_scale=cfg.get('rela_init_scale',.001),
                  rela_eps=cfg.get('rela_eps',1e-6), rela_position='post_attention')
    seed_all(seed)
    baseline = FGDPA8Net(**common).to(device)
    reference_rng = torch.get_rng_state().clone()
    reference_cuda = torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None
    seed_all(seed)
    net = import_model(SimpleNamespace(config=config,device=device,model_task='uie'))
    assert isinstance(net,FGDPA9Net)
    assert torch.equal(reference_rng,torch.get_rng_state()), '新增模块改变了采样RNG'
    if device.type=='cuda':
        assert torch.equal(reference_cuda,torch.cuda.get_rng_state(device)), '新增模块改变了CUDA RNG'
    actual = net.state_dict()
    for name,value in baseline.state_dict().items():
        assert torch.equal(actual[name],value), f'底座初始化不同：{name}'
    assert count(baseline)==59685 and count(net.color_head)==5054 and count(net)==64739
    print('完整8B底座初始化一致；CPU/CUDA RNG保留：PASS', flush=True)
    print(f'模型：{type(net).__name__}；通道12；颜色嵌入8', flush=True)
    print(f'训练参数：{count(net)}；新增颜色头参数：{count(net.color_head)}', flush=True)
    baseline.eval()
    net.eval()
    with torch.no_grad():
        gamma = net.color_head.gamma.clone()
        try:
            net.color_head.gamma.zero_()
            for height,width in ((64,96),(135,181)):
                image = torch.rand(1,3,height,width,device=device)
                torch.testing.assert_close(net(image),baseline(image),rtol=1e-6,atol=1e-7)
        finally:
            net.color_head.gamma.copy_(gamma)
    print('颜色残差归零后恢复完整8B输出：PASS', flush=True)
    del baseline,actual,image
    check_color_reference(device)

    order = []
    hooks = [
        net.fgdra_fca.register_forward_pre_hook(lambda m,a:order.append('attention')),
        net.rela.register_forward_pre_hook(lambda m,a:order.append('RELA')),
        net.refine.register_forward_pre_hook(lambda m,a:order.append('UIESMFA')),
        net.tail.register_forward_pre_hook(lambda m,a:order.append('tail')),
        net.color_head.register_forward_pre_hook(lambda m,a:order.append('RGB_residual')),
    ]
    net.train()
    image = torch.rand(2,3,64,96,device=device)
    target = torch.rand_like(image)
    outputs,gradients = [],[]
    for _ in range(2):
        net.zero_grad(set_to_none=True)
        order.clear()
        out = net(image)
        assert order==['attention','RELA','UIESMFA','tail','RGB_residual'], order
        assert out.shape==target.shape and torch.isfinite(out).all()
        loss = (out-target).square().mean()
        loss.backward()
        current = {}
        for name,parameter in net.color_head.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad).item()>0, f'整组参数梯度为零：{name}'
            current[name] = parameter.grad.detach().clone()
        outputs.append(out.detach().clone())
        gradients.append(current)
    assert torch.equal(outputs[0],outputs[1]), '两次前向不一致'
    for name in gradients[0]:
        assert torch.equal(gradients[0][name],gradients[1][name]), name
    net.zero_grad(set_to_none=True)
    for hook in hooks:
        hook.remove()
    del image,target,out,loss,outputs,gradients,current
    print('B=2确定性前向/反向，颜色头全部参数有效梯度：PASS', flush=True)
    print('实际顺序：原注意力 -> RELA -> UIESMFA -> Tail + RGB残差：PASS', flush=True)

    net.eval()
    before = torch.get_rng_state().clone()
    before_cuda = torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None
    slim = net.slim()
    assert isinstance(slim,FGDPA9NetS) and slim.rela_position=='post_attention'
    assert slim.color_options==net.color_options
    assert torch.equal(before,torch.get_rng_state()), 'slim改变CPU RNG'
    if device.type=='cuda':
        assert torch.equal(before_cuda,torch.cuda.get_rng_state(device)), 'slim改变CUDA RNG'
    for prefix,module in (('color_head',net.color_head),('rela',net.rela)):
        for name,value in module.state_dict().items():
            assert torch.equal(slim.state_dict()[prefix+'.'+name],value), prefix+'.'+name
    for height,width in ((128,160),(256,256),(135,181)):
        image = torch.rand(1,3,height,width,device=device)
        with torch.no_grad():
            original,converted = net(image),slim(image)
        torch.testing.assert_close(converted,original,rtol=3e-4,atol=3e-5)
        print(f'{width}x{height} slim最大误差：{(converted-original).abs().max().item():.3e}', flush=True)
        del image,original,converted
    config_slim = deepcopy(config)
    config_slim['model'].update(type='re-parameterized',pretrained=False,need_slim=False)
    reloaded = import_model(SimpleNamespace(config=config_slim,device=device,model_task='uie'))
    assert isinstance(reloaded,FGDPA9NetS)
    reloaded.load_state_dict(slim.state_dict(),strict=True)
    reloaded.eval()
    with torch.no_grad():
        image = torch.rand(1,3,79,101,device=device)
        torch.testing.assert_close(reloaded(image),slim(image),rtol=1e-6,atol=1e-7)
    print('slim转换、颜色/RELA权重复制、RNG保留、推理入口严格加载：PASS', flush=True)
    print(f'slim参数：{count(slim)}', flush=True)
    del net,reloaded,image
    gc.collect()
    if device.type=='cuda':
        torch.cuda.empty_cache()
    _,width,height,path = largest_image(Path(config['train']['valid_inp']))
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('RGB')).copy()
    image = torch.from_numpy(pixels).permute(2,0,1).unsqueeze(0).float().to(device)/255
    del pixels
    if device.type=='cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.no_grad():
        prediction = slim(image)
    assert prediction.shape==image.shape and torch.isfinite(prediction).all()
    print(f'最大验证图：{path.name}，{width}x{height}', flush=True)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
        print(f'模型推理峰值allocated：{torch.cuda.max_memory_allocated(device)/1024**3:.3f} GiB（不含指标）', flush=True)
    print(f'单次检查耗时：{time.perf_counter()-start:.3f}秒（非正式速度基准）', flush=True)
    print('全部检查通过。未启动训练，未读取或保存模型权重。', flush=True)
    print('正式训练使用 config/uieb_ncm_bound005_metrics.yaml。', flush=True)


if __name__ == '__main__':
    main()
