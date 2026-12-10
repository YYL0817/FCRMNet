"""FCRMNet and bounded adaptive color correction (BACC).

The supplied color-mapping implementation credits the mechanism
reference PyUIE (IEEE Transactions on Multimedia, 2026):
https://doi.org/10.1109/TMM.2026.3651111
https://github.com/ttttllt/PyUIE
This is an adapted residual color head, not the complete PyUIE network.
"""
import torch
import torch.nn as nn

from .context import ContextNetwork, DeploymentContextNetwork


class BACC(nn.Module):
    """Return a signed RGB residual bounded to [-0.05, 0.05].

    Each image has one d x d matrix, shared across its pixels. This is an
    image-adaptive color transform, not a per-region transform or a physical
    transmission estimator. The feature descriptor remains differentiable.
    """

    def __init__(self, channels, embed_dim=8, init_scale=1e-3):
        super().__init__()
        if channels < 1 or embed_dim < 1:
            raise ValueError('channels and embed_dim must be positive')
        self.channels = int(channels)
        self.embed_dim = int(embed_dim)
        self.encoder = nn.Conv2d(3, self.embed_dim, 1, bias=True)
        self.matrix_predictor = nn.Sequential(
            nn.Linear(self.channels, self.embed_dim ** 2, bias=True),
            nn.ReLU(),
            nn.Linear(self.embed_dim ** 2, self.embed_dim ** 2, bias=True),
        )
        self.decoder = nn.Conv2d(self.embed_dim, 3, 1, bias=True)
        self.gamma = nn.Parameter(torch.full((1, 3, 1, 1), float(init_scale)))

    def forward(self, feat, image):
        if feat.ndim != 4 or image.ndim != 4:
            raise ValueError('feat and image must be BCHW tensors')
        if feat.shape[1] != self.channels or image.shape[1] != 3:
            raise ValueError('Unexpected feature or RGB channel count')
        if feat.shape[0] != image.shape[0] or feat.shape[-2:] != image.shape[-2:]:
            raise ValueError('Feature/image batch or spatial sizes differ')
        b, _, h, w = image.shape
        descriptor = feat.mean(dim=(2, 3))
        matrix = self.matrix_predictor(descriptor).reshape(
            b, self.embed_dim, self.embed_dim
        )
        embedded = torch.tanh(self.encoder(image)).flatten(2)
        mapped = torch.bmm(matrix, embedded).reshape(b, self.embed_dim, h, w)
        residual = self.decoder(torch.tanh(mapped))
        delta = self.gamma * residual
        limit = 0.05
        return limit * torch.tanh(delta / limit)


def _make_bacc(channels, embed_dim, init_scale):
    # CPU initialization is isolated to preserve existing model parameters
    # and the RNG state subsequently used by the training data sampler.
    with torch.random.fork_rng(devices=[]):
        return BACC(channels, embed_dim, init_scale)


def _forward_with_bacc(net, image):
    # Apply GLCA, CCFR, reconstruction, and the shared BACC head.
    feat = net.body(net.head(image))
    feat = net._feature_attention(feat) * feat
    feat = net.glca(feat)
    feat = net.ccfr(feat, image)
    original = net.tail(feat)
    return original + net.bacc(feat, image)


class FCRMNet(ContextNetwork):
    def __init__(
        self, channels=12, rep_scale=4, fft_size=32,
        context_stride=8, use_color_condition=True, use_detail_gate=True,
        glca_kernel_size=5, glca_init_scale=1e-3, glca_eps=1e-6,
        glca_position='post_attention', bacc_embed_dim=8, bacc_init_scale=1e-3,
    ):
        if glca_position != 'post_attention':
            raise ValueError('FCRMNet requires post_attention GLCA')
        super().__init__(
            channels=channels, rep_scale=rep_scale, fft_size=fft_size,
            context_stride=context_stride,
            use_color_condition=use_color_condition,
            use_detail_gate=use_detail_gate,
            glca_kernel_size=glca_kernel_size,
            glca_init_scale=glca_init_scale, glca_eps=glca_eps,
            glca_position=glca_position,
        )
        self.bacc_options = {
            'bacc_embed_dim': int(bacc_embed_dim),
            'bacc_init_scale': float(bacc_init_scale),
        }
        self.bacc = _make_bacc(
            channels, int(bacc_embed_dim), float(bacc_init_scale)
        )

    def forward(self, image):
        return _forward_with_bacc(self, image)

    def slim(self):
        if self.training:
            raise RuntimeError('Call net.eval() before net.slim()')
        parameter = next(self.parameters())
        with torch.random.fork_rng(devices=[]):
            base_slim = super().slim()
            net_slim = FCRMNetDeploy(
                channels=self.channels, fft_size=self.fft_size,
                **self.ccfr_options, **self.glca_options, **self.bacc_options,
            ).to(device=parameter.device, dtype=parameter.dtype)
        state = base_slim.state_dict()
        state.update({'bacc.' + name: value.detach().clone()
                      for name, value in self.bacc.state_dict().items()})
        net_slim.load_state_dict(state, strict=True)
        return net_slim.eval()


class FCRMNetDeploy(DeploymentContextNetwork):
    def __init__(
        self, channels=12, fft_size=32,
        context_stride=8, use_color_condition=True, use_detail_gate=True,
        glca_kernel_size=5, glca_init_scale=1e-3, glca_eps=1e-6,
        glca_position='post_attention', bacc_embed_dim=8, bacc_init_scale=1e-3,
    ):
        if glca_position != 'post_attention':
            raise ValueError('FCRMNet requires post_attention GLCA')
        super().__init__(
            channels=channels, fft_size=fft_size,
            context_stride=context_stride,
            use_color_condition=use_color_condition,
            use_detail_gate=use_detail_gate,
            glca_kernel_size=glca_kernel_size,
            glca_init_scale=glca_init_scale, glca_eps=glca_eps,
            glca_position=glca_position,
        )
        self.bacc_options = {
            'bacc_embed_dim': int(bacc_embed_dim),
            'bacc_init_scale': float(bacc_init_scale),
        }
        self.bacc = _make_bacc(
            channels, int(bacc_embed_dim), float(bacc_init_scale)
        )

    def forward(self, image):
        return _forward_with_bacc(self, image)
