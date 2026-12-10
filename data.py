"""RGB image loading and paired training data, without device-specific paths."""

from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
BILINEAR = Image.Resampling.BILINEAR


def image_files(directory):
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f'Image directory not found: {directory}')
    files = sorted(p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError(f'No images found: {directory}')
    return files


def index_images(directory):
    result = {}
    for path in image_files(directory):
        if path.stem in result:
            raise ValueError(f'Duplicate image stem: {path.stem}')
        result[path.stem] = path
    return result


def read_rgb(path, resize=None):
    with Image.open(path) as image:
        image = image.convert('RGB')
    return image.resize(resize, BILINEAR) if resize else image


def to_tensor(image):
    array = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class PairedImageDataset(Dataset):
    def __init__(self, input_dir, target_dir, patch_size=None, resize=None):
        inputs = index_images(input_dir)
        targets = index_images(target_dir)
        missing = sorted(set(inputs) - set(targets))
        if missing:
            raise ValueError(f'Missing paired targets: {missing[:10]}')
        if patch_size is not None and patch_size < 1:
            raise ValueError('patch_size must be positive or None')
        self.pairs = [(inputs[k], targets[k]) for k in sorted(inputs)]
        self.patch_size = patch_size
        self.resize = tuple(resize) if resize else None

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        input_path, target_path = self.pairs[index]
        image = read_rgb(input_path, self.resize)
        target = read_rgb(target_path, self.resize)
        if image.size != target.size:
            raise ValueError(f'Paired sizes differ: {input_path.name}')
        if self.patch_size is not None:
            p = self.patch_size
            if image.width < p or image.height < p:
                size = (max(image.width, p), max(image.height, p))
                image = image.resize(size, BILINEAR)
                target = target.resize(size, BILINEAR)
            y = np.random.randint(0, image.height - p + 1)
            x = np.random.randint(0, image.width - p + 1)
            box = (x, y, x + p, y + p)
            image, target = image.crop(box), target.crop(box)
        return to_tensor(image), to_tensor(target), input_path.name
