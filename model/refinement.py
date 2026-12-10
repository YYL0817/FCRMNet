"""Color-conditioned feature refinement (CCFR).

The supplied implementation credits the SMFA feature-refinement
mechanism in SMFANet (ECCV 2024):
https://github.com/Zheng-MJ/SMFANet
This module is an adaptation for RGB-conditioned underwater restoration.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import FeatureBackbone, DeploymentBackbone
from .layers import MBRConv1, MBRConv3, MBRConv5


class CCFR(nn.Module):
    def __init__(
        self,
        channels,
        context_stride=8,
        use_color_condition=True,
        use_detail_gate=True,
    ):
        super().__init__()
        if context_stride < 1:
            raise ValueError("context_stride must be >= 1")

        self.context_stride = int(context_stride)
        self.use_color_condition = bool(use_color_condition)
        self.use_detail_gate = bool(use_detail_gate)

        self.project = nn.Conv2d(channels, 2 * channels, 1)

        # Coarse context branch.
        self.context_dw = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels
        )
        self.context_out = nn.Conv2d(channels, channels, 1)

        # RGB means and standard deviations: six image descriptors.
        self.color_condition = (
            nn.Conv2d(6, channels, 1)
            if self.use_color_condition else None
        )

        # Local feature differences.
        self.detail_dw = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels
        )
        self.detail_out = nn.Conv2d(channels, channels, 1)

        # Brightness, channel spread, and local brightness contrast.
        self.detail_gate = (
            nn.Conv2d(3, 1, 1)
            if self.use_detail_gate else None
        )

        self.fuse = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(
            torch.full((1, channels, 1, 1), 1e-3)
        )

    @staticmethod
    def local_mean(x):
        return F.avg_pool2d(
            x, kernel_size=3, stride=1, padding=1,
            count_include_pad=False,
        )

    def forward(self, feat, image):
        if feat.shape[0] != image.shape[0]:
            raise ValueError("Feature/image batch sizes differ")
        if feat.shape[-2:] != image.shape[-2:]:
            raise ValueError("Feature/image spatial sizes differ")

        h, w = feat.shape[-2:]
        normalized = F.normalize(feat, p=2, dim=1, eps=1e-6)
        context, detail = self.project(normalized).chunk(2, dim=1)

        stride = min(self.context_stride, h, w)
        coarse = F.avg_pool2d(
            context, kernel_size=stride, stride=stride,
            ceil_mode=True, count_include_pad=False,
        )
        context_logits = self.context_out(
            F.gelu(self.context_dw(coarse))
        )

        if self.color_condition is not None:
            mean = image.mean(dim=(-2, -1), keepdim=True)
            var = (image - mean).square().mean(
                dim=(-2, -1), keepdim=True
            )
            std = torch.sqrt(var + 1e-6)
            descriptors = torch.cat([mean, std], dim=1)
            context_logits = (
                context_logits + self.color_condition(descriptors)
            )

        # Signed bounded modulation supports positive/negative corrections.
        modulation = 2.0 * torch.sigmoid(context_logits) - 1.0
        modulation = F.interpolate(
            modulation, size=(h, w), mode="nearest"
        )
        context_delta = context * modulation

        detail_difference = detail - self.local_mean(detail)
        detail_delta = self.detail_out(
            F.gelu(self.detail_dw(detail_difference))
        )

        if self.detail_gate is not None:
            brightness = image.mean(dim=1, keepdim=True)
            spread = (
                image.amax(dim=1, keepdim=True)
                - image.amin(dim=1, keepdim=True)
            )
            contrast = (
                brightness - self.local_mean(brightness)
            ).abs()
            guidance = torch.cat(
                [brightness, spread, contrast], dim=1
            )
            gate = torch.sigmoid(self.detail_gate(guidance))
            detail_delta = detail_delta * gate

        delta = self.fuse(context_delta + detail_delta)
        return feat + self.gamma * delta


class RefinementNetwork(FeatureBackbone):
    def __init__(
        self, channels, rep_scale=4, fft_size=32,
        context_stride=8,
        use_color_condition=True,
        use_detail_gate=True,
    ):
        super().__init__(
            channels=channels,
            rep_scale=rep_scale,
            fft_size=fft_size,
        )
        self.ccfr_options = {
            "context_stride": int(context_stride),
            "use_color_condition": bool(use_color_condition),
            "use_detail_gate": bool(use_detail_gate),
        }
        self.ccfr = CCFR(channels, **self.ccfr_options)

    def forward(self, x):
        feat = self.body(self.head(x))
        feat = self._feature_attention(feat) * feat
        feat = self.ccfr(feat, x)
        return self.tail(feat)

    def slim(self):
        # BatchNorm-based reparameterization uses evaluation statistics.
        if self.training:
            raise RuntimeError("Call net.eval() before net.slim()")

        parameter = next(self.parameters())
        net_slim = DeploymentRefinementNetwork(
            channels=self.channels,
            fft_size=self.fft_size,
            **self.ccfr_options,
        ).to(device=parameter.device, dtype=parameter.dtype)

        source = self.state_dict()
        target = net_slim.state_dict()
        filled = set()

        # Copy all shared weights: FST/FSTS, PReLU, attention gates,
        # and every parameter of the new refinement module.
        for key in target:
            if key in source and source[key].shape == target[key].shape:
                target[key] = source[key].detach().clone()
                filled.add(key)

        # Fuse only the original reparameterizable convolutions.
        for name, module in self.named_modules():
            if isinstance(module, (MBRConv1, MBRConv3, MBRConv5)):
                weight_key = f"{name}.weight"
                bias_key = f"{name}.bias"
                if weight_key in target:
                    weight, bias = module.slim()
                    target[weight_key] = weight.detach()
                    target[bias_key] = (
                        bias.detach() if bias is not None
                        else torch.zeros_like(target[bias_key])
                    )
                    filled.update([weight_key, bias_key])

        missing = set(target) - filled
        if missing:
            raise RuntimeError(
                f"Unconverted inference weights: {sorted(missing)}"
            )

        net_slim.load_state_dict(target, strict=True)
        return net_slim.eval()


class DeploymentRefinementNetwork(DeploymentBackbone):
    def __init__(
        self, channels, fft_size=32,
        context_stride=8,
        use_color_condition=True,
        use_detail_gate=True,
    ):
        super().__init__(channels=channels, fft_size=fft_size)
        self.ccfr = CCFR(
            channels=channels,
            context_stride=context_stride,
            use_color_condition=use_color_condition,
            use_detail_gate=use_detail_gate,
        )

    def forward(self, x):
        feat = self.body(self.head(x))
        feat = self._feature_attention(feat) * feat
        feat = self.ccfr(feat, x)
        return self.tail(feat)
