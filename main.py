import os

import torch
import numpy as np
import cv2
from tqdm import tqdm
from logger import Logger
from option import get_option
from data import import_loader
from loss import import_loss
from model import import_model
import multiprocessing as mp
import random


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def setup_repro(opt):

    train_cfg = opt.config.get('train', {}) if hasattr(opt, 'config') else {}
    env_cfg = opt.config.get('env', {}) if hasattr(opt, 'config') else {}

    cuda_vis = env_cfg.get('cuda_visible_devices', None)
    if cuda_vis is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda_vis)


    seed = int(train_cfg.get('seed', env_cfg.get('seed', 3407)))
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)



    tf32_on = bool(env_cfg.get('tf32', True))
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32_on
        torch.backends.cudnn.allow_tf32 = tf32_on
    except Exception:

        pass


    deterministic_on = bool(env_cfg.get('deterministic', True))
    if deterministic_on:

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        torch.use_deterministic_algorithms(True)

        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', str(env_cfg.get('cublas_workspace', ':16:8')))
    else:

        torch.backends.cudnn.benchmark = True


    torch.set_num_threads(int(env_cfg.get('threads', 1)))


def train(opt, logger):
    from multi_metrics_train import train_multimetric
    return train_multimetric(opt, logger)


def test(opt, logger):
    test_loader = import_loader(opt)
    net = import_model(opt)
    net.eval()
    psnr_list = []
    logger.info('start testing')
    for (img_inp, img_gt, img_name) in test_loader:

        with torch.no_grad():
            out = net(img_inp)

            out = out.clamp(0, 1)
            img_gt = img_gt.clamp(0, 1)

            mse = ((out - img_gt) ** 2).mean()
            psnr = 10 * torch.log10(1.0 / mse)

        if opt.config['test']['save']:
            out_img = (out.clip(0, 1)[0] * 255).permute([1, 2, 0]).cpu().numpy().astype(np.uint8)[..., ::-1]
            cv2.imwrite(r'{}/{}.png'.format(opt.save_image_dir, img_name[0]), out_img)

        psnr_list.append(psnr.item())
        logger.info('image name: {}, test psnr: {}'.format(img_name[0], psnr))

    logger.info('testing done, overall psnr: {}'.format(sum(psnr_list) / len(psnr_list)))


def demo(opt, logger):
    demo_loader = import_loader(opt)
    net = import_model(opt)
    net.eval()
    logger.info('start demonstration')
    for img_inp, img_name in demo_loader:

        with torch.no_grad():
            out = net(img_inp)
        out_img = (out.clip(0, 1)[0] * 255).permute([1, 2, 0]).cpu().numpy().astype(np.uint8)[..., ::-1]
        cv2.imwrite(r'{}/{}.png'.format(opt.save_image_dir, img_name[0]), out_img)
        logger.info('image name: {} output generated'.format(img_name[0]))
    logger.info('demonstration done')


if __name__ == "__main__":
    mp.set_start_method('spawn')

    opt = get_option()


    setup_repro(opt)

    logger = Logger(opt)

    if opt.task == 'train':
        train(opt, logger)
    elif opt.task == 'test':
        test(opt, logger)
    elif opt.task == 'demo':
        demo(opt, logger)
    else:
        raise ValueError('unknown task, please choose from [train, test, demo].')
