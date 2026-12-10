"""Global--local context aggregation (GLCA).

The supplied implementation credits the linear-attention mechanism
in LAformer (ECCV 2026, Apache-2.0):
https://github.com/shallowdream204/LAformer
The attention is adapted to one full-resolution feature head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .refinement import RefinementNetwork, DeploymentRefinementNetwork


class GLCA(nn.Module):
    """Pre-normalized residual, normalized global attention + local values."""

    def __init__(self, channels, kernel_size=5, init_scale=1e-3, eps=1e-6):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be a positive odd integer")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.eps = float(eps)
        self.norm = nn.LayerNorm(channels, eps=1e-5)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=True)
        self.dwc = nn.Conv2d(
            channels, channels, kernel_size,
            padding=kernel_size // 2, groups=channels, bias=True,
        )
        self.project_out = nn.Conv2d(channels, channels, 1, bias=True)
        self.gamma = nn.Parameter(
            torch.full((1, channels, 1, 1), float(init_scale))
        )

    def global_context(self, q, k, v):
        """Input/output BCHW; never construct a spatial N x N matrix.

        Both numerator and denominator use spatial means. The denominator
        floor is part of this implementation's definition. Autocast is
        disabled here; half inputs accumulate in float32, float64 stays
        float64 for an independent output/gradient reference check.
        """
        b, c, h, w = q.shape
        n = h * w
        output_dtype = v.dtype
        accumulation_dtype = (
            torch.float64 if q.dtype == torch.float64 else torch.float32
        )
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = F.elu(q.to(accumulation_dtype)) + 1.0
            k = F.elu(k.to(accumulation_dtype)) + 1.0
            v = v.to(accumulation_dtype)
            q = q.flatten(2).transpose(1, 2)  # B, N, C: one head
            k = k.flatten(2).transpose(1, 2)
            v = v.flatten(2).transpose(1, 2)

            # Scaling both operands before matmul follows the author code.
            scale = n ** -0.5
            kv = torch.bmm(k.transpose(1, 2) * scale, v * scale)
            denominator = torch.bmm(
                q, k.mean(dim=1, keepdim=True).transpose(1, 2)
            ).clamp_min(self.eps)
            out = torch.bmm(q, kv) / denominator
            out = out.transpose(1, 2).reshape(b, c, h, w)
        return out.to(output_dtype)

    def forward(self, feat):
        # Only the correction branch is normalized; the residual keeps feat.
        normalized = self.norm(
            feat.permute(0, 2, 3, 1)
        ).permute(0, 3, 1, 2)
        q, k, v = self.qkv(normalized).chunk(3, dim=1)
        context = self.global_context(q, k, v)
        delta = self.project_out(context + self.dwc(v))
        return feat + self.gamma * delta


def _make_glca(channels, kernel_size, init_scale, eps):
    # Preserve the CPU RNG state consumed by baseline initialization and
    # subsequently used for loader sampling. Module parameters are created
    # on CPU, before import_model moves the complete model to its device.
    with torch.random.fork_rng(devices=[]):
        return GLCA(channels, kernel_size, init_scale, eps)


def _forward_with_glca(net, x):
    feat = net.body(net.head(x))
    if net.glca_position == "pre_attention":
        feat = net.glca(feat)
    feat = net._feature_attention(feat) * feat
    if net.glca_position == "post_attention":
        feat = net.glca(feat)
    feat = net.ccfr(feat, x)
    return net.tail(feat)


class ContextNetwork(RefinementNetwork):
    def __init__(
        self, channels, rep_scale=4, fft_size=32,
        context_stride=8, use_color_condition=True, use_detail_gate=True,
        glca_kernel_size=5, glca_init_scale=1e-3, glca_eps=1e-6,
        glca_position="pre_attention",
    ):
        super().__init__(
            channels=channels, rep_scale=rep_scale, fft_size=fft_size,
            context_stride=context_stride,
            use_color_condition=use_color_condition,
            use_detail_gate=use_detail_gate,
        )
        self.glca_options = {
            "glca_kernel_size": int(glca_kernel_size),
            "glca_init_scale": float(glca_init_scale),
            "glca_eps": float(glca_eps),
            "glca_position": str(glca_position),
        }
        self.glca_position = str(glca_position)
        if self.glca_position not in ("pre_attention", "post_attention"):
            raise ValueError("glca_position must be pre_attention or post_attention")
        self.glca = _make_glca(
            channels, int(glca_kernel_size), float(glca_init_scale),
            float(glca_eps),
        )

    def forward(self, x):
        return _forward_with_glca(self, x)

    def slim(self):
        if self.training:
            raise RuntimeError("Call net.eval() before net.slim()")
        parameter = next(self.parameters())
        # Reuse the supplied FCRMNet converter for ALL existing model weights.
        # Its target is DeploymentRefinementNetwork; then explicitly append the RELA state and
        # load strictly into DeploymentContextNetwork. The attention itself remains dynamic.
        with torch.random.fork_rng(devices=[]):
            base_slim = super().slim()
            net_slim = DeploymentContextNetwork(
                channels=self.channels, fft_size=self.fft_size,
                **self.ccfr_options, **self.glca_options,
            ).to(device=parameter.device, dtype=parameter.dtype)
        state = base_slim.state_dict()
        state.update({
            "glca." + key: value.detach().clone()
            for key, value in self.glca.state_dict().items()
        })
        net_slim.load_state_dict(state, strict=True)
        return net_slim.eval()


class DeploymentContextNetwork(DeploymentRefinementNetwork):
    def __init__(
        self, channels, fft_size=32,
        context_stride=8, use_color_condition=True, use_detail_gate=True,
        glca_kernel_size=5, glca_init_scale=1e-3, glca_eps=1e-6,
        glca_position="pre_attention",
    ):
        super().__init__(
            channels=channels, fft_size=fft_size,
            context_stride=context_stride,
            use_color_condition=use_color_condition,
            use_detail_gate=use_detail_gate,
        )
        self.glca_position = str(glca_position)
        if self.glca_position not in ("pre_attention", "post_attention"):
            raise ValueError("glca_position must be pre_attention or post_attention")
        self.glca = _make_glca(
            channels, int(glca_kernel_size), float(glca_init_scale),
            float(glca_eps),
        )

    def forward(self, x):
        return _forward_with_glca(self, x)
